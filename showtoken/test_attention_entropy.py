import matplotlib.cm as cm
import torch
import requests
from PIL import Image
import math
import numpy as np
import visdom
import sys
import os
import json
from datetime import datetime

# 将项目根目录添加到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# --- AdaLLaVA/LLaVA 项目的特定导入 ---
try:
    from src.adallava.model.builder import load_pretrained_model
    from llava.mm_utils import process_images, tokenizer_image_token, get_model_name_from_path
    from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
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
prompt = "What is the title of this movie?"
image_file_local = "/home/fanjiawei/AdaLLaVA/showtoken/test-image.jpg"  # 本地图像路径
latency_constraint = 1.0  # 设置延迟约束

# --- 3. 加载模型、Tokenizer 和图像处理器 ---
print(f"正在加载模型: {model_path}...")
model_name = get_model_name_from_path(model_path)
tokenizer, model, image_processor, context_len = load_pretrained_model(
    model_path=model_path,
    load_8bit=False,
    load_4bit=False,
    device_map='cuda'
)
model.eval()  # 确保处于评估模式
print("模型加载完毕。")

# --- 4. 准备图像和文本输入 ---
# 加载本地图像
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
prompt_with_image_token = DEFAULT_IMAGE_TOKEN + '\n' + prompt
input_ids = tokenizer_image_token(
    prompt_with_image_token, 
    tokenizer, 
    IMAGE_TOKEN_INDEX, 
    return_tensors='pt'
).unsqueeze(0).to(model.device)

# --- 5. 运行模型 'generate' 并请求注意力图 ---
print("正在执行模型推理 (generate)...")
with torch.inference_mode():
    outputs = model.generate(
        input_ids,
        images=image_tensor,
        latency=latency_constraint,
        do_sample=False,
        temperature=0,
        max_new_tokens=512,
        use_cache=True,
        output_attentions=True,
        return_dict_in_generate=True
    )

print("推理完成。")

# --- 6. 解码输出 ---
decoded_output = tokenizer.decode(outputs.sequences[0], skip_special_tokens=True).strip()
print("="*30 + " 模型输出 " + "="*30)
print(decoded_output)
vis.text(decoded_output.replace('\n', '<br>'), opts=dict(title='模型输出'), win='model_output')

# --- 7. 计算注意力分布熵的函数 ---
def compute_attention_entropy(attention_weights, epsilon=1e-12):
    """
    计算注意力分布的熵
    
    参数:
    attention_weights: numpy数组，注意力权重
    
    返回:
    entropy: 原始熵值
    """
    # 复制注意力权重
    # probs 是指归一化的注意力权重，即转换为概率分布后的注意力值。
    probs = attention_weights.copy()
    
    # 归一化为概率分布
    probs_sum = probs.sum()
    if probs_sum <= 0:
        probs = np.ones_like(probs) / len(probs)
    else:
        probs = probs / probs_sum
    
    # 避免log(0)
    probs = np.clip(probs, epsilon, 1.0)
    
    # 计算熵（使用自然对数）
    entropy = -np.sum(probs * np.log(probs))
    
    return float(entropy)

# --- 8. 提取、处理注意力图，并计算注意力熵 ---
print("正在处理注意力图并计算注意力熵...")

# 存储各层注意力图的量化结果
attention_quantification_results = {
    "model": model_path,
    "prompt": prompt,
    "image": image_file_local,
    "latency_constraint": latency_constraint,
    "output": decoded_output,
    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "layers": []
}

try:
    # LLaVA-1.5 使用 576 个视觉 token (24x24 网格)
    NUM_VISUAL_TOKENS = 576
    PATCH_GRID_SIZE = int(math.sqrt(NUM_VISUAL_TOKENS))
    visual_token_slice = slice(1, NUM_VISUAL_TOKENS + 1)
    
    # 从 `generate` 的输出中获取预填充阶段的序列长度
    prefill_seq_len = outputs.prompt_len
    
    # 延迟 token 是在 `insert_latency_token` 中添加的
    latency_token_index = prefill_seq_len - 2

    # 'outputs.attentions[0]' 包含了预填充阶段所有层的注意力图
    prefill_attentions_per_layer = outputs.attentions[0]
    
    # 获取 colormap
    colormap = cm.get_cmap('jet')
    
    # 用于存储每层的熵值
    layer_entropies = []

    # 遍历所有层
    for layer_idx, layer_attentions in enumerate(prefill_attentions_per_layer):
        print(f"处理第 {layer_idx + 1}/{len(prefill_attentions_per_layer)} 层...")
        
        # [查询: 延迟令牌, 键: 视觉令牌]
        attn_from_latency = layer_attentions[0, :, latency_token_index, visual_token_slice]
        
        # 在所有注意力头 (head) 上取平均
        avg_attn_weights = attn_from_latency.mean(dim=0).cpu().numpy()
        
        # --- 计算注意力分布熵 ---
        entropy = compute_attention_entropy(avg_attn_weights)
        layer_entropies.append(entropy)
        
        # 存储结果
        layer_result = {
            "layer_index": layer_idx + 1,
            "entropy": entropy
        }
        attention_quantification_results["layers"].append(layer_result)
        
        print(f"  层 {layer_idx + 1}: 熵={entropy:.4f}")
        
        # --- 可视化部分 ---
        # 归一化到 [0, 1] 用于可视化
        normalized_weights = (avg_attn_weights - avg_attn_weights.min()) / \
                             (avg_attn_weights.max() - avg_attn_weights.min() + 1e-6)
        
        # 重塑为 2D 热力图
        heatmap_2d = normalized_weights.reshape(PATCH_GRID_SIZE, PATCH_GRID_SIZE)
        
        # 将 2D 灰度热力图转换为 3D RGB 彩色图
        heatmap_rgb = colormap(heatmap_2d)[:, :, :3]
        
        # 转换为 PIL 图像并放大
        heatmap_pil = Image.fromarray((heatmap_rgb * 255).astype(np.uint8))
        heatmap_resized = heatmap_pil.resize(raw_image.size, Image.BICUBIC)
        
        # 将热力图与原图混合
        blended_image = Image.blend(raw_image.convert('RGB'), heatmap_resized, alpha=0.4)
        
        # 发送叠加后的图像到 Visdom
        vis.image(
            np.array(blended_image).transpose(2, 0, 1),
            opts=dict(
                title=f"叠加图: (第 {layer_idx + 1} 层) - 熵: {entropy:.3f}"
            ),
            win=f'blended_heatmap_layer_{layer_idx + 1}'
        )
        
        # 发送原始热力图以供对比
        vis.heatmap(
            X=heatmap_2d,
            opts=dict(
                title=f"原始热力图 (第 {layer_idx + 1} 层) - 熵: {entropy:.3f}",
                colormap='Viridis'
            ),
            win=f'original_heatmap_layer_{layer_idx + 1}'
        )

    print(f"成功处理 {len(prefill_attentions_per_layer)} 个注意力层。")
    
    # --- 9. 将量化结果保存为JSON文件 ---
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_filename = f"attention_entropy_{timestamp}.json"
    
    with open(json_filename, 'w') as f:
        json.dump(attention_quantification_results, f, indent=2, ensure_ascii=False)
    
    print(f"注意力熵结果已保存到: {json_filename}")
    
    # --- 10. 输出汇总统计信息 ---
    print("\n" + "="*60)
    print("注意力熵结果汇总:")
    print("="*60)
    
    print(f"总层数: {len(layer_entropies)}")
    print(f"平均熵: {np.mean(layer_entropies):.4f}")
    print(f"熵最小值: {np.min(layer_entropies):.4f}")
    print(f"熵最大值: {np.max(layer_entropies):.4f}")
    print(f"熵标准差: {np.std(layer_entropies):.4f}")
    
    # --- 11. 在Visdom中展示熵随层数的变化 ---
    layer_indices = np.arange(1, len(layer_entropies) + 1)
    
    # 绘制熵随层数的变化曲线
    vis.line(
        Y=np.array(layer_entropies),
        X=layer_indices,
        opts=dict(
            title='注意力熵随层数的变化',
            xlabel='层数',
            ylabel='熵值',
            markers=True,
            markersize=5
        ),
        win='entropy_by_layer'
    )
    
    # 显示汇总信息
    summary_text = f"""
    <h3>注意力熵结果汇总</h3>
    <p>总层数: {len(layer_entropies)}</p>
    <p>平均熵: {np.mean(layer_entropies):.4f}</p>
    <p>熵最小值: {np.min(layer_entropies):.4f}</p>
    <p>熵最大值: {np.max(layer_entropies):.4f}</p>
    <p>熵标准差: {np.std(layer_entropies):.4f}</p>
    <p>结果已保存到: {json_filename}</p>
    """
    vis.text(summary_text, opts=dict(title='注意力熵汇总'), win='entropy_summary')

except Exception as e:
    print(f"\n[错误] 无法处理注意力图:")
    print(f"  > 错误信息: {e}")
    import traceback
    traceback.print_exc()
    print("  > 请确保：")
    print("      1. 您已按要求修改了 'modeling_ada_llama.py'。")
    print("      2. 模型的 'generate' 方法正确返回了 'prompt_len' 属性。")
    print("      3. 视觉 token 的数量 (NUM_VISUAL_TOKENS) (576) 与模型匹配。")