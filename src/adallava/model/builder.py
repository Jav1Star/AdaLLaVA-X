#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.


import os
import warnings
import shutil

from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig, BitsAndBytesConfig
import torch
from peft import PeftModel # [新增] 必须引入 PeftModel

from llava.model import *
from llava.constants import DEFAULT_IMAGE_PATCH_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN

from .ada_llava_llama import AdaLlavaLlamaForCausalLM


def load_pretrained_model(model_path, load_8bit=False, load_4bit=False, device_map="auto", device="cuda", use_flash_attn=False, **kwargs):
    kwargs = {"device_map": device_map, **kwargs}

    if device != "cuda":
        kwargs['device_map'] = {"": device}

    if load_8bit:
        kwargs['load_in_8bit'] = True
    elif load_4bit:
        kwargs['load_in_4bit'] = True
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type='nf4'
        )
    else:
        kwargs['torch_dtype'] = torch.float16

    if use_flash_attn:
        kwargs['attn_implementation'] = 'flash_attention_2'

    # [修改] 提取 model_base，判断是否为 LoRA 模式
    model_base = kwargs.get('model_base', None)
    
    if model_base is not None:
        # =======================================================
        # 模式 A: LoRA 推理 (Base Model + Adapter + Non-LoRA Weights)
        # =======================================================
        print(f"Loading LLaVA from base model: {model_base}")
        
        # 1. 加载 Tokenizer (优先使用 model_path 中的配置，通常 LoRA 训练会保存新的 tokenizer)
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
        
        # 2. 加载底座模型 (Base Model)
        # 注意：这里加载的是原始的 LLaVA/Llama
        model = AdaLlavaLlamaForCausalLM.from_pretrained(
            model_base, 
            low_cpu_mem_usage=True, 
            **kwargs
        )
        
        # 3. 加载 LoRA Adapter
        print(f"Loading LoRA weights from {model_path}")
        model = PeftModel.from_pretrained(model, model_path)
        
        # 4. [关键补丁] 加载全量训练的 Scheduler/Projector 参数
        # 必须在 merge 之前加载，因为此时模型结构 (base_model.model...) 与保存的权重文件一致
        non_lora_trainables_path = os.path.join(model_path, 'non_lora_trainables.bin')
        if os.path.exists(non_lora_trainables_path):
            print(f"检测到非 LoRA 权重文件，正在加载: {non_lora_trainables_path}")
            non_lora_state_dict = torch.load(non_lora_trainables_path, map_location='cpu')
            
            # 使用 strict=False，因为此文件只包含部分参数
            msg = model.load_state_dict(non_lora_state_dict, strict=False)
            print(f"非 LoRA 权重加载完成。未匹配键(正常): {len(msg.missing_keys)} 个")
        else:
            print("[警告] 未找到 non_lora_trainables.bin，Scheduler 参数可能未正确加载！")

        # 5. 合并权重
        print('Merging LoRA weights...')
        model = model.merge_and_unload()
        print('Model is loaded...')

    else:
        # =======================================================
        # 模式 B: 全量模型推理 (Original Logic)
        # =======================================================
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
        model = AdaLlavaLlamaForCausalLM.from_pretrained(
            model_path,
            low_cpu_mem_usage=True,
            **kwargs
        )

    # 通用后处理逻辑 (图像处理等)
    image_processor = None

    mm_use_im_start_end = getattr(model.config, "mm_use_im_start_end", False)
    mm_use_im_patch_token = getattr(model.config, "mm_use_im_patch_token", True)
    if mm_use_im_patch_token:
        tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
    if mm_use_im_start_end:
        tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
    model.resize_token_embeddings(len(tokenizer))

    vision_tower = model.get_vision_tower()
    if not vision_tower.is_loaded:
        vision_tower.load_model(device_map=device_map)
    if device_map != 'auto':
        vision_tower.to(device=device_map, dtype=torch.float16)
    image_processor = vision_tower.image_processor

    if hasattr(model.config, "max_sequence_length"):
        context_len = model.config.max_sequence_length
    else:
        context_len = 2048

    return tokenizer, model, image_processor, context_len