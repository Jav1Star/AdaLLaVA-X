import torch
import requests
from PIL import Image
import math
import numpy as np
import sys
import os
import json
import io  # 引入 io 模块用于处理内存流
from tqdm import tqdm

# 将项目根目录添加到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# --- 配置区域 ---
# 1. 你的 TextVQA 日志文件路径
LOG_FILE_PATH = "/home/fanjiawei/AdaLLaVA/logs_1.00/zhuoyanxu__ada-llava-L-v1.5-7b/20251207_164742_samples_textvqa_val.jsonl"

# 2. 输出结果保存路径 (只保存 JSON 数据，不保存图片)
OUTPUT_JSON_PATH = "./textvqa_atten_quantization_results.json"

# 3. 模型路径
MODEL_PATH = "zhuoyanxu/ada-llava-L-v1.5-7b"

# 设置延迟约束
LATENCY_CONSTRAINT = 1.0  

# 4. 样本数量限制 (None 为跑全量)
MAX_SAMPLES = None
# ----------------

# --- AdaLLaVA 导入 ---
try:
    from src.adallava.model.builder import load_pretrained_model
    from llava.mm_utils import process_images, tokenizer_image_token
    from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
except ImportError as e:
    print(f"导入错误: {e}\n请确保在 AdaLLaVA 根目录下运行此脚本。")
    exit(1)

# ==========================================
#   核心函数：计算熵
# ==========================================
def calculate_entropy(attention_probs, epsilon=1e-10):
    """
    计算注意力分布的熵
    
    参数:
    attention_weights: numpy数组，注意力权重
    
    返回:
    entropy: 原始熵值
    """
    probs = np.array(attention_probs)
    probs_sum = np.sum(probs)
    if probs_sum > 0:
        probs = probs / probs_sum
    else:
        return 0.0
    entropy = -np.sum(probs * np.log(probs + epsilon))
    return float(entropy)

# ==========================================
#   工具函数 2：计算基尼系数 (Gini)
# ==========================================
def calculate_gini(attention_weights):
    """
    计算基尼系数 (Gini Coefficient)。
    基尼系数越高 (->1.0) -> 注意力越不平等（极度集中在少数点）
    基尼系数越低 (->0.0) -> 注意力越平等（均匀分布）
    """
    # 确保操作的是副本且为 Numpy 数组
    a = np.array(attention_weights).copy()
    
    # 预处理：移除负值（Attention 通常非负，但以防万一）
    a = a[a >= 0]
    
    # 边界情况处理
    if len(a) == 0:
        return 0.0
    
    total = a.sum()
    if total <= 0:
        # 如果全为0，则视为绝对均匀
        return 0.0
    else:
        # 归一化
        a = a / total
    
    # 核心计算：使用排序公式
    # G = (2 * sum(i * x_i)) / (n * sum(x_i)) - (n + 1) / n
    a_sorted = np.sort(a)
    n = len(a_sorted)
    index = np.arange(1, n + 1)
    
    gini = ((2 * np.sum(index * a_sorted)) / (n * np.sum(a_sorted))) - (n + 1) / n
    
    # 截断到 [0, 1] 区间
    return float(np.clip(gini, 0.0, 1.0))

# ==========================================
#   工具函数 3：计算加权空间方差 (Spatial Variance)
# ==========================================
def calculate_spatial_variance(attention_weights, grid_size=24):
    """
    计算注意力的空间离散程度。
    方差越小 -> 注意力在物理空间上越聚集（例如只看一个点）
    方差越大 -> 注意力在物理空间上越分散（例如同时看图像的四个角）
    
    Args:
        attention_weights: 形状为 (576,) 的数组
        grid_size: 图像被切分的网格边长 (LLaVA-1.5 默认为 24)
    """
    # 1. 准备概率分布
    probs = np.array(attention_weights).copy()
    probs_sum = probs.sum()
    if probs_sum > 0:
        probs = probs / probs_sum
    else:
        return 0.0, (0.0, 0.0) # 返回方差0和原点重心

    num_tokens = len(probs)
    if num_tokens != grid_size * grid_size:
        # 简单的容错处理，防止 shape 不匹配
        grid_size = int(math.sqrt(num_tokens))

    # 2. 生成网格坐标 (x, y)
    # 这一步其实可以缓存，但在 Python 中计算开销很小
    # x坐标: [0, 1, ..., 23, 0, 1, ...]
    # y坐标: [0, 0, ..., 0, 1, 1, ...]
    x_coords = np.tile(np.arange(grid_size), grid_size)
    y_coords = np.repeat(np.arange(grid_size), grid_size)
    
    # 3. 计算重心 (Weighted Center of Mass)
    center_x = np.sum(probs * x_coords)
    center_y = np.sum(probs * y_coords)
    
    # 4. 计算每个点到重心的欧氏距离的平方
    # dist^2 = (x - cx)^2 + (y - cy)^2
    dist_sq = (x_coords - center_x)**2 + (y_coords - center_y)**2
    
    # 5. 计算加权方差 (Weighted Variance)
    # Variance = E[dist^2]
    variance = np.sum(probs * dist_sq)
    
    return float(variance)

# ==========================================
#   主程序
# ==========================================
def main():
    # 1. 加载模型
    print(f"正在加载模型: {MODEL_PATH}...")
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path=MODEL_PATH,
        load_8bit=False,
        load_4bit=False,
        device_map='cuda'
    )
    model.eval()
    print("模型加载完毕。")

    # 2. 读取日志文件
    samples = []
    print(f"正在读取日志: {LOG_FILE_PATH}")
    try:
        with open(LOG_FILE_PATH, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    samples.append(json.loads(line))
    except FileNotFoundError:
        print(f"错误: 找不到日志文件 {LOG_FILE_PATH}")
        exit(1)
    
    # =======================================================
    # [关键修正] 如果设置了 MAX_SAMPLES，就只取前 N 个样本
    # =======================================================
    if MAX_SAMPLES is not None:
        print(f"注意: 检测到 MAX_SAMPLES = {MAX_SAMPLES}，将仅运行前 {MAX_SAMPLES} 个样本。")
        samples = samples[:MAX_SAMPLES]
    
    # 3. 循环处理
    results_data = []
    
    # --- 定义 Post Prompt (来自 YAML 配置) ---
    POST_PROMPT = "\nAnswer the question using a single word or phrase."
    
    print(f"开始处理 {len(samples)} 个样本 (在线加载模式)...")
    
    # 设置 requests 的 header，有时不加 header 会被 flickr 拒绝
    HEADERS = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    }

    for i, sample in tqdm(enumerate(samples), total=len(samples)):
        try:
            # --- A. 提取基础信息 ---
            score = sample.get('exact_match', 0.0)
            doc = sample.get('doc', {})
            
            # 直接使用原始 URL
            image_url = doc.get('flickr_original_url', '')
            question_id = doc.get('question_id', i)
            question = doc.get('question', '')
            
            # 如果没有 URL，跳过
            if not image_url:
                continue

            # --- B. 在线获取图片 (关键修改部分) ---
            # 使用 requests.get 获取二进制数据，然后用 io.BytesIO 转为内存流
            # 这样不需要保存任何文件到硬盘
            try:
                response = requests.get(image_url, headers=HEADERS, timeout=15) # 设置超时防止卡死
                response.raise_for_status() # 检查 404 等错误
                
                # io.BytesIO 将 response.content (bytes) 包装成 file-like object
                image_bytes = io.BytesIO(response.content)
                raw_image = Image.open(image_bytes).convert('RGB')
                
            except Exception as e:
                # 网络错误是常见的，打印后跳过当前样本，不中断程序
                # print(f"加载图片失败 QID {question_id}: {e}") 
                continue

            # --- C. 构造输入 Prompt (Lite 模式) ---
            text_prompt = f"{DEFAULT_IMAGE_TOKEN}\n{question}{POST_PROMPT}"

            # --- D. 模型推理 (获取 Attention) ---
            image_tensor = process_images([raw_image], image_processor, model.config).to(model.device, dtype=torch.float16)

            input_ids = tokenizer_image_token(
                text_prompt, 
                tokenizer, 
                IMAGE_TOKEN_INDEX, 
                return_tensors='pt'
            ).unsqueeze(0).to(model.device)

            with torch.inference_mode():
                outputs = model.generate(
                    input_ids,
                    images=image_tensor,
                    latency=LATENCY_CONSTRAINT, 
                    do_sample=False,
                    temperature=0,
                    max_new_tokens=20,
                    use_cache=True,
                    output_attentions=True, 
                    return_dict_in_generate=True
                )

            # --- E. 计算三大指标 ---
            prefill_seq_len = outputs.prompt_len
            latency_token_index = prefill_seq_len - 2
            
            NUM_VISUAL_TOKENS = 576
            visual_token_slice = slice(1, NUM_VISUAL_TOKENS + 1)
            prefill_attentions = outputs.attentions[0]
            
            # 存储每一层的结果
            layer_entropies = []
            layer_ginis = []
            layer_variances = []
            
            for layer_attn in prefill_attentions:
                # 提取 Attention Map [Heads, Visual_Tokens]
                attn_map = layer_attn[0, :, latency_token_index, visual_token_slice]
                
                # 对多头取平均 -> [Visual_Tokens]
                avg_attn = attn_map.mean(dim=0).float().cpu().numpy()
                
                # 1. 计算熵
                ent = calculate_entropy(avg_attn)
                layer_entropies.append(ent)
                
                # 2. 计算基尼系数
                gini = calculate_gini(avg_attn)
                layer_ginis.append(gini)
                
                # 3. 计算空间方差
                var = calculate_spatial_variance(avg_attn, grid_size=24)
                layer_variances.append(var)

            # 计算整层平均值
            avg_entropy = np.mean(layer_entropies)
            avg_gini = np.mean(layer_ginis)
            avg_variance = np.mean(layer_variances)

            # --- F. 记录结果 ---
            record = {
                "question_id": question_id,
                "score": score,
                
                # 指标 1: 熵 (Entropy)
                "avg_entropy": float(avg_entropy),
                "layer_entropies": layer_entropies,
                
                # 指标 2: 基尼系数 (Gini)
                "avg_gini": float(avg_gini),
                "layer_ginis": layer_ginis,
                
                # 指标 3: 空间方差 (Spatial Variance)
                "avg_variance": float(avg_variance),
                "layer_variances": layer_variances,
                
                "prompt_used": text_prompt,
                "image_source": "online"
            }
            results_data.append(record)

        except Exception as e:
            print(f"处理样本 {i} 时出错: {e}")
            continue

    # 4. 保存结果
    print(f"\n保存结果到 {OUTPUT_JSON_PATH} ...")
    with open(OUTPUT_JSON_PATH, 'w', encoding='utf-8') as f:
        json.dump(results_data, f, indent=4, ensure_ascii=False)
    print("完成！")

if __name__ == "__main__":
    main()