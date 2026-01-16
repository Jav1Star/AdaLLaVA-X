from src.adallava.eval.run_ada_llava import eval_model
import os

# 1. 设置路径
# 这是你的 LoRA checkpoint 的绝对路径
model_path = "/home/fanjiawei/AdaLLaVA/checkpoints/ada-llava-L-v1.5-7b-lora-05/checkpoint-9000"
# 这是你的底座模型 (必须与训练时一致)
base_model_path = "liuhaotian/llava-v1.5-7b"

prompt = "What are the things I should be cautious about when I visit here?"
image_file = "https://llava-vl.github.io/static/images/view.jpg"

# 2. 修改 args
# 关键点：在参数中增加 'model_base'，指向原始的大模型权重
args = type('Args', (), {
    "model_path": model_path,
    "model_base": base_model_path,  # <--- 新增这一行：指定底座模型
    "model_name": 'ada_llava_llama', # 或者保持为 'llava'，通常用于匹配对话模板
    "query": prompt,
    "conv_mode": "llava_v1",        # 建议明确指定 conv_mode，防止自动推断错误
    "image_file": image_file,
    "sep": ",",
    "temperature": 0.2,             # 如果是生成描述，稍微给一点温度可能更好，0 也可以
    "top_p": None,
    "num_beams": 1,
    "max_new_tokens": 512,
    "latency": 1.0, # 这里的参数取决于你的具体脚本实现，原样保留
    "hardware": "nvidia_V100", # 原样保留
})()

# 3. 执行推理
eval_model(args)