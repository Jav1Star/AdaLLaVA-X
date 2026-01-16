import torch
from transformers import AutoTokenizer
from src.adallava.model import AdaLlavaLlamaForCausalLM
import os

# --- 1. 路径配置 ---
base_model_path = "liuhaotian/llava-v1.5-7b"
# DeepSpeed 恢复出来的那个大文件
weights_path = "/home/fanjiawei/AdaLLaVA/checkpoints/ada-llava-L-v1.5-7b-lora-05/checkpoint-9000/pytorch_model.bin"
# 输出路径
save_path = "/home/fanjiawei/AdaLLaVA/merged_models/ada-llava-L-v1.5-7b-merged-fixed"

# LoRA 参数
LORA_R = 64
LORA_ALPHA = 16
SCALING = LORA_ALPHA / LORA_R

print(f"Loading Base Model: {base_model_path}")
# 注意：这里继续保持 float16 以节省内存，计算时我们会临时转 float32
model = AdaLlavaLlamaForCausalLM.from_pretrained(
    base_model_path, 
    torch_dtype=torch.float16, 
    device_map="cpu"
)

print(f"Loading Recovered Weights: {weights_path}")
state_dict = torch.load(weights_path, map_location="cpu")

print("Start merging...")
updates = {"projector": 0, "lora_merged": 0, "others": 0}

# 1. 收集 LoRA 矩阵
lora_a_weights = {}
lora_b_weights = {}

for key, value in state_dict.items():
    clean_key = key
    if clean_key.startswith("module."):
        clean_key = clean_key[7:]
    if clean_key.startswith("base_model.model."):
        clean_key = clean_key.replace("base_model.model.", "")
    
    # 场景 A: Projector / Embeddings
    if "lora_" not in key:
        if clean_key in model.state_dict():
            # copy_ 操作在 CPU 上支持 float16，通常无需转换
            model.state_dict()[clean_key].copy_(value)
            if "mm_projector" in clean_key:
                updates["projector"] += 1
            else:
                updates["others"] += 1
    
    # 场景 B: 收集 LoRA 权重
    else:
        if "lora_A" in key:
            base_layer_name = clean_key.replace(".lora_A.default.weight", "").replace(".lora_A.weight", "")
            lora_a_weights[base_layer_name] = value
        elif "lora_B" in key:
            base_layer_name = clean_key.replace(".lora_B.default.weight", "").replace(".lora_B.weight", "")
            lora_b_weights[base_layer_name] = value

# 2. 执行合并
print(f"Found {len(lora_a_weights)} LoRA pairs. Merging...")

for layer_name, weight_a in lora_a_weights.items():
    if layer_name in lora_b_weights:
        weight_b = lora_b_weights[layer_name]
        
        # 自动补全后缀，找到基础权重
        target_key = layer_name + ".weight"
        
        if target_key in model.state_dict():
            base_weight = model.state_dict()[target_key]
            
            # --- 关键修正：强制转换为 float32 进行 CPU 计算 ---
            # 1. 转换为 float32 避免 "not implemented for Half" 错误
            w_a_32 = weight_a.to(dtype=torch.float32, device="cpu")
            w_b_32 = weight_b.to(dtype=torch.float32, device="cpu")
            
            # 2. 计算 delta (在 float32 精度下)
            delta = (w_b_32 @ w_a_32) * SCALING
            
            # 3. 转回基础模型的精度 (float16) 并执行加法
            # 这里的 add_ 也是原地操作，会正确处理 float16
            base_weight.add_(delta.to(base_weight.dtype))
            
            updates["lora_merged"] += 1
        else:
            if updates["lora_merged"] == 0: 
                print(f"Still missing: {target_key}")
    else:
        print(f"Unmatched LoRA A found for {layer_name}")

# --- 报告 ---
print("-" * 30)
print(f"Projector Updated: {updates['projector']} tensors")
print(f"LoRA Merged:       {updates['lora_merged']} modules")
print("-" * 30)

if updates['lora_merged'] > 0 and updates['projector'] > 0:
    print(f"Saving to {save_path}...")
    model.save_pretrained(save_path)
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    tokenizer.save_pretrained(save_path)
    print("SUCCESS! Model is ready.")
else:
    print("FAILED. Please check logs.")