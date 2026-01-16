import matplotlib.cm as cm
import torch
import requests
from PIL import Image
import math
import numpy as np
import visdom
import sys
import os
import json  # 添加json模块
from datetime import datetime  # 用于时间戳

# 将项目根目录添加到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# --- AdaLLaVA/LLaVA 项目的特定导入 ---
try:
    from src.adallava.model.builder import load_pretrained_model
    from llava.mm_utils import process_images, tokenizer_image_token, get_model_name_from_path
    from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
except ImportError as e:
    print(f"AdaLLaVA导入错误: {e}")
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
    print("请确保图片和脚本在同一个文件夹中。")
    exit(1)
except Exception as e:
    print(f"加载本地图像时出错: {e}")
    exit(1)

# 处理图像，将原始 PIL 图片预处理成模型能用的张量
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

# --- 7. 提取、处理和可视化注意力图，并计算加权空间方差 ---
print("正在处理注意力图并计算加权空间方差...")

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
    
    # 创建用于空间位置计算的网格坐标
    # 生成每个 patch 的位置坐标 (x, y)
    positions = np.zeros((NUM_VISUAL_TOKENS, 2))
    for i in range(NUM_VISUAL_TOKENS):
        # 计算每个token在24x24网格中的位置
        positions[i, 0] = i % PATCH_GRID_SIZE  # x坐标 (列索引)
        positions[i, 1] = i // PATCH_GRID_SIZE  # y坐标 (行索引)
    
    # 获取 colormap
    colormap = cm.get_cmap('jet')

    # 遍历所有层
    for layer_idx, layer_attentions in enumerate(prefill_attentions_per_layer):
        print(f"处理第 {layer_idx + 1}/{len(prefill_attentions_per_layer)} 层...")
        
        # [查询: 延迟令牌, 键: 视觉令牌]
        # 第一个参数“0”表示第一个样本，“:”表示所有注意力头，第二个参数是查询token索引，第三个参数是键token索引
        attn_from_latency = layer_attentions[0, :, latency_token_index, visual_token_slice]
        
        # 在所有注意力头 (head) 上取平均
        avg_attn_weights = attn_from_latency.mean(dim=0).cpu().numpy()
        
        # 归一化到 [0, 1] (仅用于可视化)
        normalized_weights = (avg_attn_weights - avg_attn_weights.min()) / \
                             (avg_attn_weights.max() - avg_attn_weights.min() + 1e-6)
        
        # 重塑为 2D 热力图
        heatmap_2d = normalized_weights.reshape(PATCH_GRID_SIZE, PATCH_GRID_SIZE)
        
        # --- 计算加权空间方差 ---
        # 使用原始注意力权重（归一化到概率分布）
        # 将注意力权重转换为概率分布（总和为1）
        attention_probs = avg_attn_weights.copy()
        attention_probs_sum = attention_probs.sum()
        if attention_probs_sum > 0:
            attention_probs = attention_probs / attention_probs_sum
        
        # 1. 计算注意力的重心
        weighted_x = np.sum(attention_probs * positions[:, 0])
        weighted_y = np.sum(attention_probs * positions[:, 1])
        
        # 2. 计算加权空间方差
        # 计算每个点到重心的距离平方
        distances_squared = (positions[:, 0] - weighted_x)**2 + (positions[:, 1] - weighted_y)**2
        
        # 计算加权方差
        spatial_variance = np.sum(attention_probs * distances_squared)
        
        # 存储结果
        layer_result = {
            "layer_index": layer_idx + 1,
            "center_of_mass": {
                "x": float(weighted_x),
                "y": float(weighted_y)
            },
            "spatial_variance": float(spatial_variance),
            "attention_sum": float(attention_probs_sum),
            "attention_min": float(avg_attn_weights.min()),
            "attention_max": float(avg_attn_weights.max())
        }
        attention_quantification_results["layers"].append(layer_result)
        
        print(f"  层 {layer_idx + 1}: 重心 ({weighted_x:.2f}, {weighted_y:.2f}), 方差: {spatial_variance:.6f}")
        
        # --- 可视化部分（保持不变）---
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
                title=f"叠加图: (第 {layer_idx + 1} 层) - 方差: {spatial_variance:.4f}",
                caption=f"重心: ({weighted_x:.1f}, {weighted_y:.1f})"
            ),
            win=f'blended_heatmap_layer_{layer_idx + 1}'
        )
        
        # 发送原始热力图以供对比
        vis.heatmap(
            X=heatmap_2d,
            opts=dict(
                title=f"原始热力图 (第 {layer_idx + 1} 层) - 方差: {spatial_variance:.4f}",
                colormap='Viridis'
            ),
            win=f'original_heatmap_layer_{layer_idx + 1}'
        )

    print(f"成功将 {len(prefill_attentions_per_layer)} 个叠加图发送到 Visdom。")
    
    # --- 8. 将量化结果保存为JSON文件 ---
    # 生成JSON文件名（包含时间戳）
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_filename = f"attention_quantification_{timestamp}.json"
    
    # 写入JSON文件
    with open(json_filename, 'w') as f:
        json.dump(attention_quantification_results, f, indent=2, ensure_ascii=False)
    
    print(f"注意力量化结果已保存到: {json_filename}")
    
    # --- 9. 输出汇总统计信息 ---
    print("\n" + "="*50)
    print("注意力量化结果汇总:")
    print("="*50)
    
    # 提取所有层的方差值
    variances = [layer["spatial_variance"] for layer in attention_quantification_results["layers"]]
    min_var_layer = min(range(len(variances)), key=variances.__getitem__)
    max_var_layer = max(range(len(variances)), key=variances.__getitem__)
    
    print(f"总层数: {len(variances)}")
    print(f"平均方差: {np.mean(variances):.6f}")
    print(f"方差最小值: {np.min(variances):.6f} (第 {min_var_layer + 1} 层)")
    print(f"方差最大值: {np.max(variances):.6f} (第 {max_var_layer + 1} 层)")
    print(f"方差标准差: {np.std(variances):.6f}")
    
    # 在Visdom中显示汇总统计
    summary_text = f"""
    <h3>注意力量化结果汇总</h3>
    <p>总层数: {len(variances)}</p>
    <p>平均方差: {np.mean(variances):.6f}</p>
    <p>方差最小值: {np.min(variances):.6f} (第 {min_var_layer + 1} 层)</p>
    <p>方差最大值: {np.max(variances):.6f} (第 {max_var_layer + 1} 层)</p>
    <p>方差标准差: {np.std(variances):.6f}</p>
    <p>结果已保存到: {json_filename}</p>
    """
    vis.text(summary_text, opts=dict(title='注意力量化汇总'), win='quantification_summary')
    
    # 绘制方差随层数的变化曲线
    vis.line(
        Y=np.array(variances),
        X=np.arange(1, len(variances) + 1),
        opts=dict(
            title='空间方差随层数的变化',
            xlabel='层数',
            ylabel='加权空间方差',
            markers=True,
            markersize=5
        ),
        win='variance_by_layer'
    )

except Exception as e:
    print(f"\n[错误] 无法生成或可视化注意力热力图:")
    print(f"  > 错误信息: {e}")