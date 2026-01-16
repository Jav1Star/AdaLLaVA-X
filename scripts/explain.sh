#!/bin/bash
# 这是一个 "shebang" 行，它告诉操作系统这个脚本应该由 /bin/bash (Bash shell) 来解释和执行。

#export WANDB_PROJECT=adallava
# 这是一个被注释掉的命令。如果取消注释（删除开头的 '#'），
# 它会设置一个名为 WANDB_PROJECT 的环境变量，值为 "adallava"。
# 这通常用于将训练日志自动同步到 Weights & Biases 平台上的特定项目中。

RUN_NUM="04"
# 定义一个 Bash 变量 RUN_NUM，并将其值设置为字符串 "04"。
# 这通常用作实验的版本号或标识符，以便于管理和区分不同的训练运行。

MY_PORT="30000"
# 定义一个 Bash 变量 MY_PORT，并将其值设置为 "30000"。
# 这个端口号将用于 DeepSpeed 的主进程（master process）进行多 GPU 通信。

echo "=========================================="
# 在控制台（终端）打印一行分隔符，这有助于在日志中清晰地标记出脚本的开始。

echo "运行编号: $RUN_NUM"
# 在控制台打印 "运行编号: "，后面跟着 $RUN_NUM 变量的值（即 "04"）。

echo "使用 Master Port: $MY_PORT"
# 在控制台打印 "使用 Master Port: "，后面跟着 $MY_PORT 变量的值（即 "30000"）。

echo "=========================================="
# 再次打印一行分隔符，用于美化输出。


deepspeed --master_port ${MY_PORT} ./src/adallava/train/train_mem.py \
# 这是启动训练的核心命令。
# `deepspeed`: 调用 DeepSpeed 启动器来运行脚本，而不是使用标准的 `python` 命令。DeepSpeed 会自动管理多 GPU 的分布式环境。
# `--master_port ${MY_PORT}`: 告诉 DeepSpeed 主进程使用 $MY_PORT（即 "30000"）端口进行通信。
# `./src/adallava/train/train_mem.py`: 这是要执行的 Python 训练脚本的路径。
# `\`: 这是一个行连接符，告诉 Bash 这条命令将在下一行继续。

    --deepspeed ./LLaVA/scripts/zero2.json \
# `--deepspeed`: 此参数将 DeepSpeed 配置文件（zero2.json）的路径传递给 Python 脚本（由 Hugging Face Trainer 解析）。
# 这个 JSON 文件定义了 ZeRO (Zero Redundancy Optimizer) 优化的级别。`zero2.json` 通常意味着启用 ZeRO Stage 2，
# 它会分片（shard）优化器状态和梯度，以大幅减少单个 GPU 的显存占用。

    --model_name_or_path "/home/fanjiawei/.cache/huggingface/hub/models--zhuoyanxu--ada-llava-L-v1.5-7b/snapshots/5b3e371bdcd16e597b35a60f5e5d9f66c64beff6" \
# `--model_name_or_path`: 指定要加载的基础语言模型（LLM）的本地路径。
# 这是模型的主体部分，将被加载并进行微调。

    --version v1 \
# `--version`: 指定要使用的对话模板的版本（例如 "v1"）。
# 这对于 `preprocess` 函数至关重要，它确保了输入的 JSON 数据被正确格式化为模型（如 Vicuna v1）所期望的聊天格式。

    --data_path /home/fanjiawei/AdaLLaVA/LLaVA-FineTune/llava_v1_5_mix665k.json \
# `--data_path`: 指定包含训练数据（对话列表）的 JSON 文件的路径。

    --image_folder /home/fanjiawei/AdaLLaVA/LLaVA-FineTune/images \
# `--image_folder`: 指定所有训练图像（.jpg, .png 等）所在的文件夹的根路径。

    --vision_tower /home/fanjiawei/.cache/huggingface/hub/models--openai--clip-vit-large-patch14-336/snapshots/ce19dc912ca5cd21c8a653c79e251e808ccabcd1 \
# `--vision_tower`: 指定预训练的视觉编码器（Vision Encoder/Tower）的本地路径。
# 这个模型（这里是 CLIP-ViT-Large-336）负责将输入的图像转换为特征向量。

    --mm_projector_type mlp2x_gelu \
# `--mm_projector_type`: 指定多模态投影层（MM Projector）的架构类型。
# "mlp2x_gelu" 指的是一个两层的、使用 GELU 激活函数的多层感知机（MLP）。这个小网络负责将视觉特征“翻译”成语言模型可以理解的格式。

    --mm_vision_select_layer -2 \
# `--mm_vision_select_layer`: 指定从 Vision Tower 的哪一层提取特征。
# "-2" 意味着使用倒数第二层（即最后一个 transformer 块的输出），这通常被认为比最后一层（`[CLS]` token）包含更丰富的特征。

    --mm_use_im_start_end False \
# `--mm_use_im_start_end`: 禁用在图像特征序列的开始和结束处添加特殊的 <im_start> 和 <im_end> 标记。

    --mm_use_im_patch_token False \
# `--mm_use_im_patch_token`: 禁用 <im_patch> 特殊标记。

    --image_aspect_ratio pad \
# `--image_aspect_ratio`: 设置图像宽高比的处理策略。
# "pad" 意味着 `LazySupervisedDataset` 会将非正方形的图像填充（padding）成正方形，同时保持其原始宽高比，而不是（可能导致形变的）缩放或裁剪。

    --group_by_modality_length True \
# `--group_by_modality_length`: 启用按多模态长度分组。
# 这是一个重要的优化选项。`Trainer` 会尝试将具有相似总长度（文本 token + 图像 token）的样本打包到同一个批次中，
# 这样可以最大限度地减少 [PAD] token 的数量，从而提高训练效率。

    --freeze_backbone False \
# `--freeze_backbone`: 不冻结模型主干（LLM 部分）。
# 注意：这个参数在这里的效果被 `--lora_enable True` 覆盖了。当 LoRA 被启用时，PEFT 库会自动冻结所有非 LoRA 的权重。

    --bf16 True \
# `--bf16`: 启用 bfloat16 混合精度训练。
# 这是在支持的硬件（如 A100、H100、40xx 系列 GPU）上的首选精度。
# 它提供了与 float32 相似的动态范围（防止梯度下溢），同时具有 float16 的速度和显存优势。
# 这将设置 `train.py` 中的 `compute_dtype`。

    --token_selecting "none" \
# `--token_selecting`: 这是 `AdaLLaVA` 模型的一个特定参数。
# 设置为 "none" 可能是为了禁用某种自适应的 token 选择机制，转而使用 LLaVA v1.5 的标准行为。

    --output_dir checkpoints/ada-llava-L-v1.5-7b-lora-${RUN_NUM} \
# `--output_dir`: 指定所有训练产物（如 checkpoints、日志和最终模型）的保存目录。
# `${RUN_NUM}` 会被 Bash 替换为 "04"，所以最终目录是 `checkpoints/ada-llava-L-v1.5-7b-lora-04`。

    --num_train_epochs 1 \
# `--num_train_epochs`: 训练的总轮数（Epochs）。这里设置为在整个数据集（`llava_v1_5_mix665k.json`）上完整地训练 1 遍。

    --per_device_train_batch_size 2 \
# `--per_device_train_batch_size`: 每个 GPU 设备上的训练批量大小（Batch Size）。
# 在每次前向/反向传播中，每个 GPU 会处理 2 个样本。

    --gradient_accumulation_steps 8 \
# `--gradient_accumulation_steps`: 梯度累积步数。
# 这是一个关键的显存优化技术。脚本会执行 8 次 `batch_size=2` 的前向/反向传播，将梯度累积起来，
# 然后才执行一次优化器更新（`optimizer.step()`）。
# 这在计算上等效于一个 2 * 8 = 16 的（有效）批量大小，但显存占用仍然只相当于 `batch_size=2`。

    --evaluation_strategy "no" \
# `--evaluation_strategy`: 设置评估策略。
# "no" 意味着在训练过程中不执行任何评估（validation）。

    --save_strategy "steps" \
# `--save_strategy`: 设置模型保存（checkpointing）策略。
# "steps" 意味着 `Trainer` 将按照训练步数（steps）来触发保存。

    --save_steps 500 \
# `--save_steps`: 每隔 500 个训练步（step）保存一次 checkpoint。

    --save_total_limit 1 \
# `--save_total_limit`: 最多保留的 checkpoint 数量。
# "1" 意味着只保留最新的一个 checkpoint。当保存一个新的（例如 `checkpoint-1000`）时，旧的（`checkpoint-500`）会被自动删除。这能节省大量磁盘空间。

    --learning_rate 1e-5 \
# `--learning_rate`: 设置优化器（默认为 AdamW）的峰值学习率（Learning Rate）为 0.00001。

    --weight_decay 0. \
# `--weight_decay`: 设置权重衰减（L2 正则化）的值。
# "0." 意味着不使用权重衰减。

    --warmup_ratio 0.03 \
# `--warmup_ratio`: 学习率预热（Warmup）阶段占总训练步数的比例。
# 在训练刚开始的前 3% 的步数中，学习率会从 0 线性增长到 `1e-5`，这有助于训练在早期保持稳定。

    --lr_scheduler_type "cosine" \
# `--lr_scheduler_type`: 学习率调度器类型。
# "cosine" 意味着在预热阶段之后，学习率将按照余弦曲线从 `1e-5` 平滑地衰减到 0。

    --logging_steps 100 \
# `--logging_steps`: 日志记录步数。
# 每隔 100 步，`Trainer` 会在控制台打印一次训练信息（如 loss、learning_rate），
# 并且（在 `my_train.py` 中）会触发 `VisdomCallback` 向 Visdom 发送数据。

    --tf32 True \
# `--tf32`: 在支持的硬件（NVIDIA Ampere/Hopper 架构）上启用 TF32（TensorFloat-32）计算。
# `TF32` 是一种加速 `float32` 矩阵乘法的方式，能提升训练速度，同时保持 `float32` 的精度范围。

    --model_max_length 2048 \
# `--model_max_length`: 模型能处理的序列最大长度（以 token 计）。
# 任何超过 2048 个 token 的序列（包括对话历史和图像 token）都将被截断。

    --gradient_checkpointing True \
# `--gradient_checkpointing`: 启用梯度检查点。
# 这是另一个**极其重要**的显存优化技术。它在反向传播时**重新计算**前向传播的激活值，而不是将它们存储在显存中。
# 这会以（大约 20-30% 的）训练时间为代价，**极大地减少**显存占用，允许训练更大的模型。

    --dataloader_num_workers 4 \
# `--dataloader_num_workers`: 数据加载器（DataLoader）使用的 CPU 工作进程数。
# "4" 个进程会并行地从磁盘读取和预处理数据，以确保 GPU 不会因为等待数据而空闲。

    --lazy_preprocess True \
# `--lazy_preprocess`: 启用懒加载（Lazy Preprocessing）。
# `LazySupervisedDataset` 不会在启动时一次性加载和处理所有 66.5 万个样本，
# 而是在训练循环中需要某个批次时，才“实时地”（on-the-fly）加载和预处理该批次的数据。这对于大型数据集是必需的。

    --report_to none \
# `--report_to`: 告诉 `Trainer` 将日志报告到哪里。
# "none" 意味着**不要**报告到（或禁用）Weights & Biases (wandb) 或 TensorBoard 等默认的日志记录平台。
# （这很可能是因为 `my_train.py` 使用了自定义的 `VisdomCallback` 来进行日志记录）。

    --run_name ada-llava-L-v1.5-7b-lora${RUN_NUM} \
# `--run_name`: 为此次运行设置一个描述性名称。
# 这主要用于日志平台（如 wandb）中识别此次实验。

    --bits 4 \
# `--bits`: 启用 4-bit 量化。
# 这是 **QLoRA** 的**“Q”**（Quantized）。它告诉 `BitsAndBytesConfig` 将基础模型（`AdaLlava-L-v1.5-7b`）的权重以 4-bit (`nf4`) 格式**存储**在显存中，从而极大地节省显存。

    --lora_enable True \
# `--lora_enable`: 启用 LoRA (Low-Rank Adaptation)。
# 这是 **QLoRA** 的**“LoRA”**。它告诉 `train.py` 脚本冻结 4-bit 基础模型，并注入可训练的 LoRA 适配器。

    --lora_r 32 \
# `--lora_r`: 设置 LoRA 的**秩 (Rank) 为 32**。
# `r` 控制了 LoRA 适配器的大小（可训练参数量）。32 是一个中等大小，在性能和参数效率之间取得了平衡。

    --lora_alpha 64
# `--lora_alpha`: 设置 LoRA 的**缩放因子 (Alpha) 为 64**。
# LoRA 适配器对基础模型施加影响的“强度”由 `alpha / r` 的比率决定。
# 在这里，`64 / 32 = 2.0`。`alpha = 2 * r` 是一个非常常见且有效的设置，它放大了 LoRA 的学习效果。
# （脚本的最后一行，后面没有 `\`）

    # --num_prefix_layers 16 \
# 这是一个被注释掉的参数。如果启用，它会传递给 `AdaLlavaLlamaForCausalLM` 模型，设置前缀层的数量。

    # --scheduler_type "L" \
# 这是一个被注释掉的参数。如果启用，它会传递给 `AdaLlavaLlamaForCausalLM` 模型，设置其内部调度器的类型。