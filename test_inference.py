import sys
import os

# 确保 Python 能找到 src 目录
# 假设你在 AdaLLaVA 项目根目录下运行此脚本
current_dir = os.getcwd()
if current_dir not in sys.path:
    sys.path.append(current_dir)

try:
    from src.adallava.eval.run_ada_llava import eval_model
except ImportError:
    print("错误：无法导入 src.adallava。请确保你在 AdaLLaVA 项目根目录下运行此脚本。")
    sys.exit(1)

# --- 关键配置 ---
# 指向你刚刚用 V4 脚本修复并保存的合并模型路径
merged_model_path = "/home/fanjiawei/AdaLLaVA/merged_models/ada-llava-L-v1.5-7b-merged-fixed"

# 测试用例
prompt = "What are the things I should be cautious about when I visit here?"
image_file = "https://llava-vl.github.io/static/images/view.jpg"

print(f"==================================================")
print(f"正在加载本地合并模型: {merged_model_path}")
print(f"提示词: {prompt}")
print(f"图片: {image_file}")
print(f"==================================================")

# 构造参数对象 (模拟 argparse)
args = type('Args', (), {
    "model_path": merged_model_path,
    "model_name": 'ada_llava_llama', # 保持这个名字以确保加载正确的模型类
    "query": prompt,
    "conv_mode": None,
    "image_file": image_file,
    "sep": ",",
    "temperature": 0,                # 温度设为 0 以获得确定的输出
    "top_p": None,
    "num_beams": 1,
    "max_new_tokens": 512,
    "latency": 1.0,                  # AdaLLaVA 的特定参数，用于 token 选择策略
    "hardware": "nvidia_V100",       # 硬件标识，用于 AdaLLaVA 的延迟查找表
})()

# --- 修改 test_inference.py 的最后部分 ---

print(f"正在开始推理 (生成中)...")

# 1. 捕获返回值
try:
    output = eval_model(args)
except Exception as e:
    print(f"推理函数内部崩溃: {e}")
    exit()

# 2. 详细诊断输出
print("-" * 30)
print("【推理结果诊断】")

if output is None:
    print("结果为 None：eval_model 没有返回任何东西。可能需要在函数内找 print 输出。")
elif isinstance(output, str):
    if len(output.strip()) == 0:
        print("结果为空字符串：模型输出了 '空白' (可能是立即输出了结束符 EOS)。")
        print("原因可能包括：")
        print("1. 提示词格式 (conv_mode) 不对，模型不知道该说话。")
        print("2. 词表(Tokenizer)没对齐，EOS token ID 错乱。")
    else:
        print(f"成功生成文本 ({len(output)} 字符):")
        print("vvvvvvvvvvvvvvvvvvvvvvvvvvvvvv")
        print(output)
        print("^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^")
else:
    # 比如返回的是一个生成器或者对象
    print(f"返回了非字符串类型: {type(output)}")
    print(output)

print("-" * 30)