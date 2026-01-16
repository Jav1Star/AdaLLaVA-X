#!/bin/bash
#export WANDB_PROJECT=adallava
RUN_NUM="06"
MY_PORT="30000"
original_model="liuhaotian/llava-v1.5-7b"

echo "=========================================="
echo "运行编号: $RUN_NUM"
echo "使用 Master Port: $MY_PORT"
echo "=========================================="


deepspeed --master_port ${MY_PORT} ./src/adallava/train/train_mem.py \
    --deepspeed ./LLaVA/scripts/zero2.json \
    --model_name_or_path ${original_model} \
    --version v1 \
    --data_path /home/fanjiawei/AdaLLaVA/LLaVA-FineTune/llava_v1_5_mix665k.json \
    --image_folder /home/fanjiawei/AdaLLaVA/LLaVA-FineTune/images \
    --vision_tower openai/clip-vit-large-patch14-336 \
    --mm_projector_type mlp2x_gelu \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --image_aspect_ratio pad \
    --group_by_modality_length True \
    --freeze_backbone False \
    --bf16 True \
    --token_selecting "none" \
    --num_prefix_layers 16 \
    --scheduler_type "L" \
    --output_dir checkpoints/ada-llava-L-v1.5-7b-lora-${RUN_NUM} \
    --num_train_epochs 1 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 8 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 500 \
    --save_total_limit 1 \
    --learning_rate 2e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --report_to none \
    --run_name ada-llava-L-v1.5-7b-lora${RUN_NUM} \
    --bits 4 \
    --lora_enable True \
    --lora_r 32 \
    --lora_alpha 64
