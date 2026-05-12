import os

# 镇压警告
os.environ["OMP_NUM_THREADS"] = "1"

import json
import numpy as np
import pandas as pd
import pretty_midi
import mir_eval
import librosa
from collections import defaultdict
from miditok import REMI, TokenizerConfig

# ================= 配置区 =================
RESULTS_JSON_PATH = "/root/autodl-tmp/choral_transcription/eval_comparison_results.json"
OUTPUT_MIDI_DIR = "/root/autodl-tmp/choral_transcription/eval_midis"
os.makedirs(OUTPUT_MIDI_DIR, exist_ok=True)

# 完全复用你构建数据集时的 Tokenizer 配置
print("正在初始化 REMI Tokenizer...")
TOKENIZER_CONFIG = TokenizerConfig(num_velocities=16, use_chords=False, use_programs=False)
tokenizer = REMI(TOKENIZER_CONFIG)


# ================= 1. 核心解码器 =================
def decode_tokens_to_notes(token_string, sample_id, role):
    try:
        # 将纯文本转为整数列表 (能自动拦截 Base 模型的英文输出)
        token_ids = [int(x) for x in str(token_string).strip().split()]
        if not token_ids:
            return np.empty((0, 2)), np.empty((0,))

        # 调用 miditok 解码
        midi_obj = tokenizer.decode([token_ids])
        midi_save_path = os.path.join(OUTPUT_MIDI_DIR, f"{sample_id}_{role}.mid")

        # 兼容不同版本的 miditok API
        try:
            midi_obj.dump_midi(midi_save_path)
        except AttributeError:
            midi_obj.dump(midi_save_path)

        # 读取 MIDI 以提取物理时间 (秒)
        pm = pretty_midi.PrettyMIDI(midi_save_path)
        notes = []
        for instrument in pm.instruments:
            for note in instrument.notes:
                notes.append({'start': note.start, 'end': note.end, 'pitch': note.pitch})

        if not notes:
            return np.empty((0, 2)), np.empty((0,))

        # 转换为 mir_eval 标准 numpy 格式
        intervals = np.array([[n['start'], n['end']] for n in notes])
        pitches_midi = np.array([n['pitch'] for n in notes])
        pitches_hz = librosa.midi_to_hz(pitches_midi)

        return intervals, pitches_hz

    except ValueError:
        return np.empty((0, 2)), np.empty((0,))
    except Exception as e:
        print(f"[{sample_id} - {role}] 解析异常: {e}")
        return np.empty((0, 2)), np.empty((0,))


# ================= 2. MIR 评估核心函数 =================
def calculate_mir_metrics(ref_intervals, ref_pitches, est_intervals, est_pitches):
    if len(est_intervals) == 0 or len(ref_intervals) == 0:
        return {'Onset_F1': 0.0, 'Onset_Precision': 0.0, 'Onset_Recall': 0.0}

    try:
        # 【核心修复】：直接调用底层函数，避开 mir_eval.evaluate 的静默失败陷阱
        p, r, f, _ = mir_eval.transcription.precision_recall_f1_overlap(
            ref_intervals, ref_pitches, est_intervals, est_pitches,
            onset_tolerance=0.2, pitch_tolerance=50.0, offset_ratio=None
        )
        return {'Onset_F1': f, 'Onset_Precision': p, 'Onset_Recall': r}
    except Exception as e:
        return {'Onset_F1': 0.0, 'Onset_Precision': 0.0, 'Onset_Recall': 0.0}


# ================= 3. 主流程 =================
print(f"正在加载结果文件: {RESULTS_JSON_PATH}")
with open(RESULTS_JSON_PATH, 'r', encoding='utf-8') as f:
    results_data = json.load(f)

metrics_base = defaultdict(list)
metrics_lora = defaultdict(list)

print("开始进行逆向解析与 MIR 权威评估 (大概需要几十秒)...")
for item in results_data:
    sample_id = item.get('id', 'unknown')

    # 提取 Ground Truth
    ref_intervals, ref_pitches = decode_tokens_to_notes(item['ground_truth'], sample_id, "GT")

    # 提取 Base (如果有)
    if 'pred_base' in item:
        est_intervals_base, est_pitches_base = decode_tokens_to_notes(item['pred_base'], sample_id, "Base")
        base_scores = calculate_mir_metrics(ref_intervals, ref_pitches, est_intervals_base, est_pitches_base)
        for k, v in base_scores.items(): metrics_base[k].append(v)

    # 提取 LoRA
    if 'pred_lora' in item:
        est_intervals_lora, est_pitches_lora = decode_tokens_to_notes(item['pred_lora'], sample_id, "LoRA")
        lora_scores = calculate_mir_metrics(ref_intervals, ref_pitches, est_intervals_lora, est_pitches_lora)
        for k, v in lora_scores.items(): metrics_lora[k].append(v)

# ================= 4. 统计与生成报告 =================
print("\n" + "=" * 65)
print("🏆 Instruct-AMT 跨模态转录客观评估报告 (mir_eval) 🏆")
print("=" * 65)

final_report = {"Metrics": ["Onset F1-Score", "Precision", "Recall"]}

if metrics_base:
    final_report["Base Model (Zero-shot)"] = [
        np.mean(metrics_base['Onset_F1']),
        np.mean(metrics_base['Onset_Precision']),
        np.mean(metrics_base['Onset_Recall'])
    ]

final_report["LoRA Finetuned (Ours)"] = [
    np.mean(metrics_lora['Onset_F1']),
    np.mean(metrics_lora['Onset_Precision']),
    np.mean(metrics_lora['Onset_Recall'])
]

df = pd.DataFrame(final_report)
if metrics_base:
    df["Absolute Gain"] = df["LoRA Finetuned (Ours)"] - df["Base Model (Zero-shot)"]

print(df.to_markdown(index=False, floatfmt=".4f"))
print("=" * 65)
df.to_csv(os.path.join(OUTPUT_MIDI_DIR, "mir_evaluation_report.csv"), index=False)
print(f"📁 详细评估报告已保存至: {OUTPUT_MIDI_DIR}/mir_evaluation_report.csv")
print(f"🎵 {OUTPUT_MIDI_DIR} 目录下已生成所有测试用例的物理 .mid 文件可供试听！")