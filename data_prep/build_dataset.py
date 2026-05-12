import os

# 镇压 AutoDL 上的 OpenMP 线程冲突警告
os.environ["OMP_NUM_THREADS"] = "1"

import json
import glob
import yaml
import multiprocessing
from pathlib import Path
from miditok import REMI, TokenizerConfig

# ================= 配置区 =================
DATASET_ROOT = "/root/autodl-tmp/choral_transcription/dataset/cocochorales_tiny_v1/main_dataset"
OUTPUT_DIR = "/root/autodl-tmp/choral_transcription"  # 改为输出目录
NUM_WORKERS = 14
SPLITS = ["train", "valid", "test"]

TOKENIZER_CONFIG = TokenizerConfig(num_velocities=16, use_chords=False, use_programs=False)
tokenizer = REMI(TOKENIZER_CONFIG)

INSTRUCT_TEMPLATES = {
    "Soprano": ["Transcribe the Soprano part of this audio.", "Extract the highest voice from this choral mix.",
                "请转录这段合唱的女高音声部。"],
    "Alto": ["Transcribe the Alto part.", "Extract the second highest voice.", "请提取女低音声部的 MIDI。"],
    "Tenor": ["Transcribe the Tenor part.", "Extract the second lowest voice.", "转录男高音声部。"],
    "Bass": ["Transcribe the Bass part.", "Extract the lowest voice (bassline).", "请转录这段音频的男低音（Bass）声部。"],
    "All": ["Transcribe all four SATB parts.", "Convert this polyphonic audio to full MIDI.", "转录完整的四声部合唱。"]
}


def process_single_track(track_dir):
    track_path = Path(track_dir)
    mix_wav = track_path / "mix.wav"
    stems_midi_dir = track_path / "stems_midi"
    mix_mid = track_path / "mix.mid"
    yaml_path = track_path / "metadata.yaml"

    if not mix_wav.exists() or not stems_midi_dir.exists() or not yaml_path.exists():
        return []

    try:
        with open(yaml_path, 'r', encoding='utf-8') as f:
            metadata = yaml.safe_load(f)

        instrument_names = metadata.get('instrument_name', {})
        if not instrument_names or len(instrument_names) < 4:
            return []

        voice_mapping = {
            "Soprano": stems_midi_dir / f"1_{instrument_names[0]}.mid",
            "Alto": stems_midi_dir / f"2_{instrument_names[1]}.mid",
            "Tenor": stems_midi_dir / f"3_{instrument_names[2]}.mid",
            "Bass": stems_midi_dir / f"4_{instrument_names[3]}.mid"
        }
    except Exception:
        return []

    if not all(path.exists() for path in voice_mapping.values()):
        return []

    samples = []

    # 构建单声部转录指令
    for voice_name, midi_file in voice_mapping.items():
        try:
            tokens = tokenizer(str(midi_file))

            if isinstance(tokens, list):
                if len(tokens) == 0: continue
                token_ids = tokens[0].ids
            else:
                token_ids = tokens.ids

            token_str = " ".join(map(str, token_ids))
            instruction = INSTRUCT_TEMPLATES[voice_name][0]

            samples.append({
                "messages": [
                    {"role": "user", "content": f"<audio>{instruction}"},
                    {"role": "assistant", "content": token_str}
                ],
                "audios": [str(mix_wav)]
            })
        except Exception:
            continue

    # 构建全声部转录指令
    try:
        if mix_mid.exists():
            mix_tokens = tokenizer(str(mix_mid))
            mix_ids = []

            if isinstance(mix_tokens, list):
                for seq in mix_tokens:
                    mix_ids.extend(seq.ids)
            else:
                mix_ids = mix_tokens.ids

            if mix_ids:
                mix_token_str = " ".join(map(str, mix_ids))
                samples.append({
                    "messages": [
                        {"role": "user", "content": f"<audio>{INSTRUCT_TEMPLATES['All'][0]}"},
                        {"role": "assistant", "content": mix_token_str}
                    ],
                    "audios": [str(mix_wav)]
                })
    except Exception:
        pass

    return samples


def main():
    print("========== 开始构建 Instruct-AMT 分片数据集 ==========")
    output_dir_path = Path(OUTPUT_DIR)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    for split in SPLITS:
        print(f"\n---> 正在处理 [{split}] 划分集...")
        split_dir = Path(DATASET_ROOT) / split
        track_dirs = glob.glob(f"{split_dir}/**/*_track*", recursive=True)

        if not track_dirs:
            print(f"[{split}] 目录下未找到曲目文件夹，跳过。")
            continue

        print(f"找到 {len(track_dirs)} 个曲目文件夹，启动 {NUM_WORKERS} 个进程进行 Tokenize...")

        with multiprocessing.Pool(processes=NUM_WORKERS) as pool:
            results = pool.map(process_single_track, track_dirs)

        output_file = output_dir_path / f"{split}.jsonl"
        total_samples = 0

        with open(output_file, "w", encoding="utf-8") as f:
            for sample_list in results:
                for sample in sample_list:
                    f.write(json.dumps(sample, ensure_ascii=False) + "\n")
                    total_samples += 1

        print(f"[{split}] 写入完成！共生成 {total_samples} 条有效样本。")
        print(f"[{split}] 已保存至: {output_file}")

    print("\n========== 所有数据分片处理完毕！==========")


if __name__ == "__main__":
    main()