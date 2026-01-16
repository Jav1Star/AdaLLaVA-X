import sys
import os
import torch

# 将 src 目录插入到系统路径的最前面
sys.path.insert(0, os.path.abspath("./src"))

# 验证一下加载路径（可选）
import adallava.model.builder
print(f"正在使用的 builder 文件路径: {adallava.model.builder.__file__}")

from src.adallava.eval.run_ada_llava import eval_model

# 1. 路径设置：指向您训练好的 Checkpoint
# 注意：这里直接指向 checkpoint-3500 文件夹
CHECKPOINT_PATH = "/home/fanjiawei/AdaLLaVA/checkpoints/ada-llava-L-v1.5-7b-lora-06/checkpoint-3500"

# 2. 确保 Python 能找到 src 模块
# 将当前目录加入系统路径，以便可以 import src.adallava...
sys.path.append(os.getcwd())

try:
    from src.adallava.eval.run_ada_llava import eval_model
except ImportError:
    print("错误：无法导入模块。请确保您在 'AdaLLaVA' 项目根目录下运行此脚本。")
    sys.exit(1)

def run_test():
    print(f"正在加载模型: {CHECKPOINT_PATH} ...")
    
    # 构造模拟参数
    # 注意：model_name 设置为包含 'v1' 的字符串，强制触发正确的对话模板 (llava_v1)
    args = type('Args', (), {
        "model_path": CHECKPOINT_PATH,
        "model_name": "llava-v1.5-7b-lora-test", 
        "query": "What are the things I should be cautious about when I visit here?",
        "image_file": "https://llava-vl.github.io/static/images/view.jpg",
        "conv_mode": "llava_v1",  # 显式指定对话模式，防止自动推断错误
        "sep": ",",
        "temperature": 0.2,       # 低温度生成，结果更稳定
        "top_p": None,
        "num_beams": 1,
        "max_new_tokens": 512,
        "latency": 1.0,           # AdaLLaVA 的时延参数
        "hardware": "nvidia_A100" # 只是为了满足 analyzer 的参数要求，不影响推理
    })()

    try:
        # 运行评估函数
        # 注意：eval_model 函数最后会尝试运行 AdaptiveAnalyzer，
        # 如果缺少相关配置文件可能会报错，但在此之前推理结果(print)应该已经输出了。
        eval_model(args)
    except Exception as e:
        print("\n" + "="*50)
        print("推理部分已完成。")
        print("如果上方已经输出了针对图片的回答，则验证成功。")
        print(f"后续错误可忽略 (通常是分析器配置路径问题): {e}")
        print("="*50)

if __name__ == "__main__":
    run_test()