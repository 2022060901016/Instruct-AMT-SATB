import os

os.environ["OMP_NUM_THREADS"] = "1"

import json
import random
import torch
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5OmniForConditionalGeneration
from peft import PeftModel
import librosa

# ================= 配置区 =================
BASE_MODEL_PATH = "/root/autodl-tmp/Qwen2.5-Omni/Qwen/Qwen2___5-Omni-7B"
LORA_PATH = "/root/autodl-tmp/choral_transcription/output/v14-20260504-172715/checkpoint-1856"
TEST_DATA_PATH = "/root/autodl-tmp/choral_transcription/test.jsonl"
OUTPUT_JSON = "/root/autodl-tmp/choral_transcription/eval_comparison_results.json"
SAMPLE_SIZE = 100
MAX_NEW_TOKENS = 1536

# ================= 1. 加载模型 (原生加速模式) =================
print("正在加载 Processor...")
processor = AutoProcessor.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)
eos_token_id = processor.tokenizer.eos_token_id

# 针对 Qwen Chat 模型，通常使用 <|im_end|> 作为结束
if hasattr(processor.tokenizer, "im_end_id"):
    stop_tokens = [eos_token_id, processor.tokenizer.im_end_id]
else:
    stop_tokens = [eos_token_id]

print("正在加载 Base Model...")
base_model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
    BASE_MODEL_PATH,
    dtype=torch.bfloat16,
    device_map="cuda",
    trust_remote_code=True
)

print("正在挂载 LoRA 权重...")
model = PeftModel.from_pretrained(base_model, LORA_PATH)
model.eval()

# ================= 2. 准备数据 =================
with open(TEST_DATA_PATH, 'r', encoding='utf-8') as f:
    all_data = [json.loads(line) for line in f]

random.seed(42)
sampled_data = random.sample(all_data, min(SAMPLE_SIZE, len(all_data)))

results_meta = []


# ================= 3. 推理函数 =================
def generate_text(target_model, inputs, prompt_len):
    outputs = target_model.thinker.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=True,  # 开启采样
        temperature=0.6,  # 微调随机性，0.6对格式化文本比较好
        top_p=0.9,
        repetition_penalty=1.05,  # 极轻微的惩罚，防止死循环但不破坏 MIDI 语法
        eos_token_id=stop_tokens,
        pad_token_id=eos_token_id
    )

    pred_ids = outputs[0, prompt_len:]

    # 【最关键的一步！把 Qwen 脑电波 ID 翻译回人类字符串】
    pred_text = processor.decode(pred_ids, skip_special_tokens=True).strip()
    return pred_text


# ================= 4. 双对比推理循环 =================
with torch.no_grad():
    for idx, item in enumerate(tqdm(sampled_data, desc="双轨推理进度")):
        sample_id = f"sample_{idx:04d}"

        messages = item['messages']
        audio_path = item['audios'][0]
        instruction = messages[0]['content'].replace("<audio>", "").strip()
        ground_truth = messages[1]['content']

        audio, sr = librosa.load(audio_path, sr=processor.feature_extractor.sampling_rate)
        prompt_messages = [{"role": "user", "content": [{"type": "audio", "audio_url": audio_path},
                                                        {"type": "text", "text": instruction}]}]
        text = processor.apply_chat_template(prompt_messages, add_generation_prompt=True, tokenize=False)

        inputs = processor(text=text, audio=audio, return_tensors="pt", padding=True).to("cuda")
        prompt_len = inputs.input_ids.shape[1]

        # 1. LoRA 预测
        pred_lora = generate_text(base_model, inputs, prompt_len)

        # 2. Base 预测
        with model.disable_adapter():
            pred_base = generate_text(base_model, inputs, prompt_len)

        results_meta.append({
            "id": sample_id,
            "instruction": instruction,
            "audio_path": audio_path,
            "ground_truth": ground_truth,
            "pred_lora": pred_lora,
            "pred_base": pred_base
        })

with open(OUTPUT_JSON, "w", encoding='utf-8') as f:
    json.dump(results_meta, f, ensure_ascii=False, indent=2)

print(f"\n✅ 推理完成！解码正确的数据已落盘至 {OUTPUT_JSON}")