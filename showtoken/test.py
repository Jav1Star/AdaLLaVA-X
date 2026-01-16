import matplotlib.cm as cm
import torch
import requests
from PIL import Image
import math
import numpy as np
import visdom
import sys
import os
import time  # <--- 1. 导入 time 模块
# 将项目根目录添加到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# --- AdaLLaVA/LLaVA 项目的特定导入 ---
# (请确保您的 Python 路径能找到这些模块)
try:
    from src.adallava.model.builder import load_pretrained_model
    from llava.mm_utils import process_images, tokenizer_image_token, get_model_name_from_path
    from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
    from llava.conversation import conv_templates
except ImportError as e:
    print(f"导入错误: {e}")
    print("请确保您在 AdaLLaVA 项目的根目录中运行此脚本，")
    print("或者已经正确安装了 adallava 包 (例如: pip install -e .)。")
    exit(1)

# --- 1. 初始化 Visdom ---
try:
    vis = visdom.Visdom()
    vis.check_connection()
    print("Visdom 连接成功。请在浏览器打开 http://localhost:8097")
except ConnectionError:
    print("Visdom 连接失败。请确保服务器已通过 'python -m visdom.server' 启动。")
    vis = None
    exit(1)

# --- 2. 设置模型和输入 (基于 README.md) ---
model_path = "zhuoyanxu/ada-llava-L-v1.5-7b"
prompt_text = "What is the title of this movie?"
image_file_url = "https://llava-vl.github.io/static/images/view.jpg"
latency_constraint = 0.6  # 设置延迟约束

# --- 3. 加载模型、Tokenizer 和图像处理器 ---
print(f"正在加载模型: {model_path}...")
model_name = get_model_name_from_path(model_path)
tokenizer, model, image_processor, context_len = load_pretrained_model(
    model_path=model_path,
    load_8bit=False,
    load_4bit=False,
    device_map='cuda'
)
model.eval() # 确保处于评估模式
print("模型加载完毕。")

""" # --- 4. 准备图像和文本输入 ---
# 加载图像
try:
    raw_image = Image.open(requests.get(image_file_url, stream=True).raw).convert('RGB')
    # 使用 visdom 显示原始图像
    vis.image(
        np.array(raw_image).transpose(2, 0, 1),
        opts=dict(title='原始输入图像', caption=f"Image: {image_file_url}"),
        win='input_image'
    )
except requests.exceptions.RequestException as e:
    print(f"下载图像失败: {e}")
    exit(1) """
# --- 4. 准备图像和文本输入 ---
# 加载图像
image_file_local = "/home/fanjiawei/AdaLLaVA/showtoken/test-image.jpg"  # <-- 指定本地文件名
try:
    raw_image = Image.open(image_file_local).convert('RGB')
    # 使用 visdom 显示原始图像
    vis.image(
        np.array(raw_image).transpose(2, 0, 1),
        opts=dict(title='原始输入图像', caption=f"Image: {image_file_local}"),
        win='input_image'
    )
except FileNotFoundError:
    print(f"加载本地图像失败: 找不到文件 '{image_file_local}'")
    print("请确保图片和 test.py 在同一个文件夹中。")
    exit(1)
except Exception as e:
    print(f"加载本地图像时出错: {e}")
    exit(1)

# 处理图像
image_tensor = process_images([raw_image], image_processor, model.config).to(model.device, dtype=torch.float16)

# 准备文本 prompt
prompt_with_image_token = DEFAULT_IMAGE_TOKEN + '\n' + prompt_text
input_ids = tokenizer_image_token(
    prompt_with_image_token, 
    tokenizer, 
    IMAGE_TOKEN_INDEX, 
    return_tensors='pt'
).unsqueeze(0).to(model.device)

""" # [修复3] 准备文本 Prompt (应用对话模板)
# 必须使用模板，否则模型会复读 "Hinweis"
conv_mode = "llava_v1"
conv = conv_templates[conv_mode].copy()
conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + prompt_text)
conv.append_message(conv.roles[1], None)
prompt = conv.get_prompt()

input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).to(model.device) """


# --- 5. 运行模型 'generate' 并请求注意力图 ---
print("正在执行模型推理 (generate)...")
with torch.inference_mode():
    # 关键：传入 output_attentions=True 和 return_dict_in_generate=True
    outputs = model.generate(
        input_ids,
        images=image_tensor,
        latency=latency_constraint,
        do_sample=False, # 使用
        temperature=0,
        max_new_tokens=512,
        use_cache=True,
        output_attentions=True,
        return_dict_in_generate=True  # 必须为 True 才能获取 attentions 和 prompt_len
    )

print("推理完成。")

# --- 6. 解码输出 ---
decoded_output = tokenizer.decode(outputs.sequences[0], skip_special_tokens=True).strip()
print("="*30 + " 模型输出 " + "="*30)
print(decoded_output)
vis.text(decoded_output.replace('\n', '<br>'), opts=dict(title='模型输出'), win='model_output')


# --- 7. 提取、处理和可视化注意力图 ---
print("正在处理注意力图并叠加到原图...")
try:
    # LLaVA-1.5 使用 576 个视觉 token (24x24 网格)
    # 它们位于 BOS token (索引 0) 之后
    NUM_VISUAL_TOKENS = 576
    PATCH_GRID_SIZE = int(math.sqrt(NUM_VISUAL_TOKENS))
    visual_token_slice = slice(1, NUM_VISUAL_TOKENS + 1)
    
    # 从 `generate` 的输出中获取预填充阶段的序列长度
    prefill_seq_len = outputs.prompt_len
    
    # 延迟 token 是在 `insert_latency_token` 中添加的
    latency_token_index = prefill_seq_len - 2

    # 'outputs.attentions[0]' 包含了预填充阶段所有层的注意力图
    prefill_attentions_per_layer = outputs.attentions[0]
    
    # --- 新增：获取一个 colormap (例如 'jet' 或 'viridis') ---
    # 'jet' (从蓝到红) 在视觉上通常更醒目
    colormap = cm.get_cmap('jet')

    # <--- 2. 关键调试：先打印一下模型实际返回了多少层 --->
    total_layers = len(prefill_attentions_per_layer)
    print(f"检测到注意力数据包含 {total_layers} 层。")

    # 遍历所有层并可视化
    for layer_idx, layer_attentions in enumerate(prefill_attentions_per_layer):
        
        # [查询: 延迟令牌, 键: 视觉令牌]
        attn_from_latency = layer_attentions[0, :, latency_token_index, visual_token_slice]
        
        # 在所有注意力头 (head) 上取平均
        avg_attn_weights = attn_from_latency.mean(dim=0).cpu().numpy()
        
        # 归一化到 [0, 1]
        normalized_weights = (avg_attn_weights - avg_attn_weights.min()) / \
                             (avg_attn_weights.max() - avg_attn_weights.min() + 1e-6)
        
        # 重塑为 2D 热力图
        heatmap_2d = normalized_weights.reshape(PATCH_GRID_SIZE, PATCH_GRID_SIZE)
        
        # --- 1. 将 2D 灰度热力图 (24x24) 转换为 3D RGB 彩色图 (24x24x3) ---
        # 我们只取 colormap 的 RGB
        heatmap_rgb = colormap(heatmap_2d)[:, :, :3] # 形状 (24, 24, 3)

        # --- 2. 转换为 PIL 图像并放大 ---
        # 将 [0, 1] float 转换为 [0, 255] uint8
        heatmap_pil = Image.fromarray((heatmap_rgb * 255).astype(np.uint8))
        
        # 使用高质量插值 (BICUBIC) 调整大小以匹配原图
        # `raw_image` 是在步骤 4 中加载的原始 PIL 图像
        heatmap_resized = heatmap_pil.resize(raw_image.size, Image.BICUBIC)
        
        # --- 3. 将热力图与原图混合 ---
        # Image.blend(img1, img2, alpha) = img1 * (1.0 - alpha) + img2 * alpha
        # 我们让原图占 60% (更清晰), 热力图占 40% (alpha=0.4)
        blended_image = Image.blend(raw_image.convert('RGB'), heatmap_resized, alpha=0.4)
        
        # --- 4. 发送叠加后的图像到 Visdom ---
        vis.image(
            np.array(blended_image).transpose(2, 0, 1), # 转换为 (C, H, W)
            opts=dict(
                title=f"叠加图: (第 {layer_idx + 1} 层)",
                caption="原图 (60%) + 热力图 (40%)"
            ),
            win=f'blended_heatmap_layer_{layer_idx + 1}' # 新窗口
        )
        
        # --- (可选) 仍然发送原始热力图以供对比 ---
        vis.heatmap(
            X=heatmap_2d,
            opts=dict(
                title=f"原始热力图 (第 {layer_idx + 1} 层)",
                colormap='Viridis'
            ),
            win=f'original_heatmap_layer_{layer_idx + 1}'
        )
        # <--- 3. 核心修复：打印进度并暂停 --->
        print(f"已发送第 {layer_idx + 1} / {total_layers} 层到 Visdom...")
        time.sleep(0.2) # 暂停 0.2 秒，给 Visdom 服务器缓冲时间

    print(f"成功将 {len(prefill_attentions_per_layer)} 个叠加图发送到 Visdom。")

except Exception as e:
    print(f"\n[错误] 无法生成或可视化注意力热力图:")
    print(f"  > 错误信息: {e}")
    print("  > 请确保：")
    print("      1. 您已按要求修改了 'modeling_ada_llama.py'。")
    print("      2. 模型的 'generate' 方法正确返回了 'prompt_len' 属性。")
    print("      3. 视觉 token 的数量 (NUM_VISUAL_TOKENS) (576) 与模型匹配。")