import matplotlib.cm as cm
import torch
import requests
from PIL import Image
import math
import numpy as np
import visdom
import sys
import os
import time  # <--- 引入 time 模块用于防拥堵延时

# 将项目根目录添加到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# --- AdaLLaVA/LLaVA 项目的特定导入 ---
try:
    from src.adallava.model.builder import load_pretrained_model
    from llava.mm_utils import process_images, tokenizer_image_token, get_model_name_from_path
    from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
    # [修复1] 导入对话模板，防止模型复读
    from llava.conversation import conv_templates 
except ImportError as e:
    print(f"导入错误: {e}")
    exit(1)

# --- 1. 初始化 Visdom ---
try:
    vis = visdom.Visdom()
    vis.check_connection()
    print("Visdom 连接成功。")
except ConnectionError:
    print("Visdom 连接失败。请确保服务器已通过 'python -m visdom.server' 启动。")
    exit(1)

# --- 2. 设置模型和输入 ---
model_path = "zhuoyanxu/ada-llava-L-v1.5-7b"
prompt_text = "What is the title of this movie?"
image_file_local = "/home/fanjiawei/AdaLLaVA/showtoken/test-image.jpg"

# [建议] 设置为 1.0 以确保所有 Token 都参与计算，避免因剪枝导致的热力图偏差
latency_constraint = 0.85 

# --- 3. 加载模型 ---
print(f"正在加载模型: {model_path}...")
model_name = get_model_name_from_path(model_path)

# [修复2] 强制指定 cuda:0，防止模型被切分导致只返回 24 层
tokenizer, model, image_processor, context_len = load_pretrained_model(
    model_path=model_path,
    load_8bit=False,   
    load_4bit=False,
    device_map='cuda'  # <--- 强制单卡
)
model.eval()
print("模型加载完毕。")

# --- 4. 准备图像和文本输入 ---
# 加载图像
try:
    if os.path.exists(image_file_local):
        raw_image = Image.open(image_file_local).convert('RGB')
    else:
        print(f"本地图片不存在，尝试下载...")
        image_file_url = "https://llava-vl.github.io/static/images/view.jpg"
        raw_image = Image.open(requests.get(image_file_url, stream=True).raw).convert('RGB')

    # 显示原始图像 (您的原有代码逻辑)
    vis.image(
        np.array(raw_image).transpose(2, 0, 1),
        opts=dict(title='原始输入图像', caption=image_file_local),
        win='input_image'
    )
except Exception as e:
    print(f"加载图像失败: {e}")
    exit(1)

# 处理图像
image_tensor = process_images([raw_image], image_processor, model.config).to(model.device, dtype=torch.float16)

# [修复3] 准备文本 Prompt (应用对话模板)
# 必须使用模板，否则模型会复读 "Hinweis"
conv_mode = "llava_v1"
conv = conv_templates[conv_mode].copy()
conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + prompt_text)
conv.append_message(conv.roles[1], None)
prompt = conv.get_prompt()

input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).to(model.device)

# --- 5. 运行模型推理 ---
print("正在执行模型推理...")
with torch.inference_mode():
    outputs = model.generate(
        input_ids,
        images=image_tensor,
        latency=latency_constraint,
        do_sample=False,
        temperature=0,
        max_new_tokens=512,
        use_cache=True,
        output_attentions=True, # 获取 Attention
        return_dict_in_generate=True
    )

# --- 6. 解码输出 ---
decoded_output = tokenizer.decode(outputs.sequences[0], skip_special_tokens=True).strip()
print("="*30 + " 模型输出 " + "="*30)
print(decoded_output)
vis.text(decoded_output.replace('\n', '<br>'), opts=dict(title='模型输出'), win='model_output')

# --- 7. 提取并可视化注意力图 (新功能：保留单层展示 + 新增网格总览) ---
print("正在处理注意力图并叠加到原图...")
try:
    # 1. 动态定位 Visual Token 的起始位置 (防止 Y 轴相反的关键)
    prompt_parts = prompt.split(DEFAULT_IMAGE_TOKEN)
    prefix_text = prompt_parts[0]
    prefix_ids = tokenizer(prefix_text, add_special_tokens=True).input_ids
    image_token_start_index = len(prefix_ids)
    print(f"检测到图片 Token 起始索引: {image_token_start_index}")

    NUM_VISUAL_TOKENS = 576
    PATCH_GRID_SIZE = int(math.sqrt(NUM_VISUAL_TOKENS))
    
    # 使用正确的切片
    visual_token_slice = slice(image_token_start_index, image_token_start_index + NUM_VISUAL_TOKENS)
    
    prefill_seq_len = outputs.prompt_len
    latency_token_index = prefill_seq_len - 2

    prefill_attentions_per_layer = outputs.attentions[0]
    total_layers = len(prefill_attentions_per_layer)
    
    colormap = cm.get_cmap('jet')

    # [新增] 1. 创建一个列表，用来“收集”每一张生成好的叠加图
    all_blended_images_list = []

    # --- 循环处理每一层 ---
    for layer_idx, layer_attentions in enumerate(prefill_attentions_per_layer):
        
        # --- A. 计算热力图 (保持不变) ---
        attn_from_latency = layer_attentions[0, :, latency_token_index, visual_token_slice]
        
        # 安全检查
        if attn_from_latency.shape[-1] != NUM_VISUAL_TOKENS:
            continue

        avg_attn_weights = attn_from_latency.mean(dim=0).cpu().numpy()
        normalized_weights = (avg_attn_weights - avg_attn_weights.min()) / \
                             (avg_attn_weights.max() - avg_attn_weights.min() + 1e-6)
        
        heatmap_2d = normalized_weights.reshape(PATCH_GRID_SIZE, PATCH_GRID_SIZE)
        
        # --- B. 生成叠加图 (保持不变) ---
        heatmap_rgb = colormap(heatmap_2d)[:, :, :3]
        heatmap_pil = Image.fromarray((heatmap_rgb * 255).astype(np.uint8))
        heatmap_resized = heatmap_pil.resize(raw_image.size, Image.BICUBIC)
        blended_image = Image.blend(raw_image.convert('RGB'), heatmap_resized, alpha=0.4)
        
        # 转换为 Visdom 需要的 numpy 格式 (C, H, W)
        image_np = np.array(blended_image).transpose(2, 0, 1)

        # [新增] 2. 将这张图存入列表
        all_blended_images_list.append(image_np)

        # --- C. 原有的单张展示 (保留) ---
        vis.image(
            image_np,
            opts=dict(title=f"Layer_{layer_idx + 1}_latency_{latency_constraint}", caption="Overlay"),
            win=f'blended_heatmap_layer_{layer_idx + 1}' 
        )
        
        # (可选) 原始热力图
        vis.heatmap(
            X=heatmap_2d,
            opts=dict(title=f"Layer {layer_idx + 1} Heatmap", colormap='Viridis'),
            win=f'original_heatmap_layer_{layer_idx + 1}'
        )

        print(f"已发送第 {layer_idx + 1} / {total_layers} 层...")
        time.sleep(0.1) # 这里的延时对下面的网格图没影响，但对上面的单张图很重要

    # --- [新增] D. 循环结束后，展示网格总览图 ---
    print("正在生成网格总览图...")
    if all_blended_images_list:
        # 堆叠成一个 Batch Tensor: (32, 3, H, W)
        batch_images = np.stack(all_blended_images_list)
        
        vis.images(
            batch_images,
            nrow=8,  # 每行显示 8 张，32层正好铺满 4 行
            padding=5,
            opts=dict(
                title=f'Latency_{latency_constraint} All Layers Grid View ({total_layers} Layers)',
                caption='Attention Evolution',
                width=1600, 
                height=800
            ),
            win='all_layers_grid_view' # 这是一个新的独立窗口 ID
        )
        print("网格图已发送！请查看窗口 'All Layers Grid View'。")

    print("所有可视化完成。")

except Exception as e:
    print(f"可视化出错: {e}")
    import traceback
    traceback.print_exc()