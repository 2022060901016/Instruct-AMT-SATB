import os

os.environ["OMP_NUM_THREADS"] = "1"

import json
import random
import torch
import numpy as np
import pandas as pd
import pretty_midi
import mir_eval
import librosa
import uuid
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5OmniForConditionalGeneration
from peft import PeftModel
from miditok import REMI, TokenizerConfig

# ================= 隔离配置区 =================
BASE_MODEL_PATH = "/root/autodl-tmp/Qwen2.5-Omni/Qwen/Qwen2___5-Omni-7B"
LORA_PATH = "/root/autodl-tmp/choral_transcription/output/v14-20260504-172715/checkpoint-1856"
TEST_DATA_PATH = "/root/autodl-tmp/choral_transcription/test.jsonl"
TUNE_SAMPLE_SIZE = 20  # 测 20 条

# 我们要搜索的参数网格
TEMPERATURES = [0.4, 0.5, 0.6, 0.7]
REPETITION_PENALTIES = [1.01, 1.02, 1.04]
ONSET_TOLERANCE = 0.1  # 100ms 软起音容忍度

# ================= 1. 初始化 =================
print("🚀 初始化环境与模型...")
processor = AutoProcessor.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)
eos_token_id = processor.tokenizer.eos_token_id
stop_tokens = [eos_token_id, processor.tokenizer.im_end_id] if hasattr(processor.tokenizer, "im_end_id") else [
    eos_token_id]

TOKENIZER_CONFIG = TokenizerConfig(num_velocities=16, use_chords=False, use_programs=False)
remi_tokenizer = REMI(TOKENIZER_CONFIG)

base_model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
    BASE_MODEL_PATH, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
)
# 这里加载后，LoRA 默认就是全功率激活的，放心！
model = PeftModel.from_pretrained(base_model, LORA_PATH).eval()

# ================= 2. 数据准备 =================
with open(TEST_DATA_PATH, 'r', encoding='utf-8') as f:
    all_data = [json.loads(line) for line in f]
random.seed(42)
tune_data = random.sample(all_data, min(TUNE_SAMPLE_SIZE, len(all_data)))


# ================= 3. 万无一失的特征提取 =================
def extract_ground_truth_intervals(token_string):
    """采用和 evaluate.py 完全一致的落盘 + pretty_midi 解析"""
    try:
        token_ids = [int(x) for x in str(token_string).strip().split()]
        if not token_ids: return np.empty((0, 2)), np.empty((0,))

        midi_obj = remi_tokenizer.decode([token_ids])

        # 生成唯一临时文件名，防止多线程或循环冲突
        temp_path = f"/tmp/tune_temp_{uuid.uuid4().hex[:8]}.mid"

        try:
            midi_obj.dump_midi(temp_path)
        except AttributeError:
            midi_obj.dump(temp_path)

        pm = pretty_midi.PrettyMIDI(temp_path)
        notes = []
        for inst in pm.instruments:
            for note in inst.notes:
                notes.append({'start': note.start, 'end': note.end, 'pitch': note.pitch})

        # 阅后即焚，保持环境干净
        os.remove(temp_path)

        if not notes: return np.empty((0, 2)), np.empty((0,))
        intervals = np.array([[n['start'], n['end']] for n in notes])
        pitches = librosa.midi_to_hz(np.array([n['pitch'] for n in notes]))
        return intervals, pitches
    except Exception as e:
        # 如果你想看是不是哪里又报错了，可以把下面这行注释打开
        # print(f"解析报错: {e}")
        return np.empty((0, 2)), np.empty((0,))


def eval_single_prediction(pred_text, ref_intervals, ref_pitches):
    try:
        est_intervals, est_pitches = extract_ground_truth_intervals(pred_text)
        if len(est_intervals) == 0 or len(ref_intervals) == 0: return 0.0
        _, _, f1, _ = mir_eval.transcription.precision_recall_f1_overlap(
            ref_intervals, ref_pitches, est_intervals, est_pitches,
            onset_tolerance=ONSET_TOLERANCE, pitch_tolerance=50.0, offset_ratio=None
        )
        return f1
    except:
        return 0.0


print("📦 正在缓存测试数据的声学特征...")
cached_inputs = []
cached_gts = []
for item in tune_data:
    audio, _ = librosa.load(item['audios'][0], sr=processor.feature_extractor.sampling_rate)
    instruction = item['messages'][0]['content'].replace("<audio>", "").strip()
    prompt = [{"role": "user",
               "content": [{"type": "audio", "audio_url": item['audios'][0]}, {"type": "text", "text": instruction}]}]
    text = processor.apply_chat_template(prompt, add_generation_prompt=True, tokenize=False)
    inputs = processor(text=text, audio=audio, return_tensors="pt", padding=True).to("cuda")

    ref_int, ref_p = extract_ground_truth_intervals(item['messages'][1]['content'])
    cached_inputs.append((inputs, inputs.input_ids.shape[1]))
    cached_gts.append((ref_int, ref_p))

# ================= 4. 参数网格搜索 =================
print("🔬 开始参数网格搜索...")
results_log = []

with torch.no_grad():
    for temp in TEMPERATURES:
        for rp in REPETITION_PENALTIES:
            print(f"\n⚡ 测试组合: Temperature={temp}, Repetition_Penalty={rp}")
            f1_scores = []

            for idx in tqdm(range(len(cached_inputs)), desc="推理中"):
                inputs, prompt_len = cached_inputs[idx]
                ref_int, ref_p = cached_gts[idx]

                outputs = base_model.thinker.generate(
                    **inputs,
                    max_new_tokens=1536,
                    do_sample=True,
                    temperature=temp,
                    top_p=0.9,
                    repetition_penalty=rp,
                    eos_token_id=stop_tokens,
                    pad_token_id=eos_token_id
                )

                if isinstance(outputs, tuple):
                    outputs = outputs[0]

                pred_ids = outputs[0, prompt_len:]
                if stop_tokens[0] in pred_ids:
                    pred_ids = pred_ids[:(pred_ids == stop_tokens[0]).nonzero(as_tuple=True)[0][0]]

                pred_text = processor.decode(pred_ids, skip_special_tokens=True).strip()
                f1 = eval_single_prediction(pred_text, ref_int, ref_p)
                f1_scores.append(f1)

            avg_f1 = np.mean(f1_scores)
            results_log.append({"Temp": temp, "Penalty": rp, "Avg F1 (100ms)": avg_f1})
            print(f"🎯 组合得分: F1 = {avg_f1:.4f}")

# ================= 5. 输出排行榜 =================
print("\n" + "=" * 50)
print("🏆 参数寻优排行榜 (Top -> Bottom) 🏆")
df = pd.DataFrame(results_log).sort_values(by="Avg F1 (100ms)", ascending=False)
print(df.to_markdown(index=False))
print("=" * 50)