import os

# 必须在最顶部，解决 libgomp 线程警告
os.environ["OMP_NUM_THREADS"] = "1"

import json
import random
import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5OmniForConditionalGeneration
from peft import PeftModel
import librosa

# ================= 配置区 =================
BASE_MODEL_PATH = "/root/autodl-tmp/Qwen2.5-Omni/Qwen/Qwen2___5-Omni-7B"
LORA_PATH = "/root/autodl-tmp/choral_transcription/output/v14-20260504-172715/checkpoint-1856"
TEST_DATA_PATH = "/root/autodl-tmp/choral_transcription/test.jsonl"
OUTPUT_DIR = "/root/autodl-tmp/choral_transcription/eval_comparison_results"
SAMPLE_SIZE = 100  # 采样20条，每条生成LoRA/Base对照，共40组数据
MAX_NEW_TOKENS = 1536

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ================= 1. 模型加载 =================
print("正在加载 Processor...")
processor = AutoProcessor.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)

print("正在加载 Base Model (强制 Eager Attention)...")
base_model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
    BASE_MODEL_PATH,
    dtype=torch.bfloat16,
    device_map="cuda",
    trust_remote_code=True,
    attn_implementation="eager"  # 必须为 eager 才能提取 Attention Map
)

print("正在挂载 LoRA 权重...")
model = PeftModel.from_pretrained(base_model, LORA_PATH)
model.eval()

# ================= 2. 准备采样数据 =================
print(f"正在读取 {TEST_DATA_PATH}...")
with open(TEST_DATA_PATH, 'r', encoding='utf-8') as f:
    all_data = [json.loads(line) for line in f]

random.seed(42)
sampled_data = random.sample(all_data, min(SAMPLE_SIZE, len(all_data)))

results_meta = []


# ================= 3. 定义特征提取函数 =================
def process_and_save(target_model, inputs, prompt_length, save_path, meta_info):
    """通用特征提取与保存逻辑"""
    # 1. 生成 (调用 thinker 绕过官方合成 Bug)
    outputs = target_model.thinker.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False
    )

    # 获取生成 ID 和文本
    generated_ids = outputs  # thinker.generate 直接返回 tensor
    pred_ids = generated_ids[0, prompt_length:]
    pred_text = processor.decode(pred_ids, skip_special_tokens=True)

    # 2. 前向传播提取特征
    forward_inputs = dict(inputs)
    forward_inputs["input_ids"] = generated_ids
    forward_inputs["attention_mask"] = torch.ones_like(generated_ids)

    # 直接调用 thinker 的 forward
    forward_outputs = target_model.thinker(
        **forward_inputs,
        output_hidden_states=True,
        output_attentions=True
    )

    # 提取 Hidden States (末层)
    last_layer_hs = forward_outputs.hidden_states[-1][0]
    prompt_hs = last_layer_hs[prompt_length - 1].float().cpu().numpy()
    gen_hs = last_layer_hs[prompt_length:].float().cpu().numpy()

    # 提取 Attention (末层均值)
    last_layer_attn = forward_outputs.attentions[-1][0]
    mean_attn = last_layer_attn.mean(dim=0)
    attn_matrix = mean_attn[prompt_length:, :prompt_length].float().cpu().numpy()

    # 保存
    np.savez_compressed(
        save_path,
        instruction=meta_info['instruction'],
        audio_path=meta_info['audio_path'],
        prompt_length=prompt_length,
        prompt_hidden_states=prompt_hs,
        generated_hidden_states=gen_hs,
        attention_matrix=attn_matrix,
        pred_text=pred_text
    )
    return pred_text


# ================= 4. 推理循环 =================
with torch.no_grad():
    for idx, item in enumerate(tqdm(sampled_data, desc="对比提取进度")):
        sample_id = f"sample_{idx:04d}"
        lora_save_path = os.path.join(OUTPUT_DIR, f"{sample_id}_lora.npz")
        base_save_path = os.path.join(OUTPUT_DIR, f"{sample_id}_base.npz")

        # 断点续传：如果两个文件都存在，直接跳过
        if os.path.exists(lora_save_path) and os.path.exists(base_save_path):
            continue

        # 准备数据
        messages = item['messages']
        audio_path = item['audios'][0]
        user_content = messages[0]['content']
        instruction = user_content.replace("<audio>", "").strip()
        ground_truth = messages[1]['content']

        audio, sr = librosa.load(audio_path, sr=processor.feature_extractor.sampling_rate)
        prompt_messages = [{"role": "user", "content": [{"type": "audio", "audio_url": audio_path},
                                                        {"type": "text", "text": instruction}]}]
        text = processor.apply_chat_template(prompt_messages, add_generation_prompt=True, tokenize=False)

        inputs = processor(text=text, audio=audio, return_tensors="pt", padding=True).to("cuda")
        prompt_len = inputs.input_ids.shape[1]

        meta_info = {"instruction": instruction, "audio_path": audio_path}

        # --- 执行 LoRA 生成与提取 ---
        if not os.path.exists(lora_save_path):
            # model (PeftModel) 默认就是加载了 LoRA 的
            pred_lora = process_and_save(base_model, inputs, prompt_len, lora_save_path, meta_info)
        else:
            # 如果文件已存在，从文件里读预测文本用于汇总
            pred_lora = np.load(lora_save_path, allow_pickle=True)['pred_text'].item()

        # --- 执行 Base 生成与提取 ---
        if not os.path.exists(base_save_path):
            # 使用 PEFT 的 context manager 临时禁用 LoRA
            with model.disable_adapter():
                pred_base = process_and_save(base_model, inputs, prompt_len, base_save_path, meta_info)
        else:
            pred_base = np.load(base_save_path, allow_pickle=True)['pred_text'].item()

        results_meta.append({
            "id": sample_id,
            "instruction": instruction,
            "audio_path": audio_path,
            "ground_truth": ground_truth,
            "pred_lora": pred_lora,
            "pred_base": pred_base
        })

# 保存汇总 JSON
with open(os.path.join(OUTPUT_DIR, "results_meta.json"), "w", encoding='utf-8') as f:
    json.dump(results_meta, f, ensure_ascii=False, indent=2)

print(f"\n✅ 任务圆满完成！对照组数据已落盘至 {OUTPUT_DIR}")