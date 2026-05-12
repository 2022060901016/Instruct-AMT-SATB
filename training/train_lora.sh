#!/bin/bash

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

swift sft \
    --model /root/autodl-tmp/Qwen2.5-Omni/Qwen/Qwen2___5-Omni-7B \
    --model_type qwen2_5_omni \
    --dataset /root/autodl-tmp/choral_transcription/train.jsonl \
    --val_dataset /root/autodl-tmp/choral_transcription/valid.jsonl \
    --output_dir /root/autodl-tmp/choral_transcription/output \
    --num_train_epochs 1 \
    --max_length 1536 \
    --per_device_train_batch_size 8 \
    --gradient_accumulation_steps 8 \
    --learning_rate 1e-4 \
    --lora_rank 16 \
    --lora_alpha 32 \
    --target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \
    --gradient_checkpointing true \
    --attn_impl flash_attn \
    --bf16 true \
    --lazy_tokenize true \
    --dataloader_num_workers 8 \
    --truncation_strategy delete \
    --eval_steps 500 \
    --save_steps 500