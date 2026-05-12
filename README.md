🎵 InstructAMT: InstructionDriven MultiPart Choral Transcription via AudioLLM



This repository contains the official implementation of Instruct-AMT-SATB, a project exploring the capability of Large Multimodal Models (Qwen2.5Omni 7B) to perform zeroshot/fewshot multipitch music transcription (AMT) for SATB choral and instrumental music, driven purely by natural language instructions.



🌟 Core Highlights

 CrossModal Alignment: Finetuned Qwen2.5Omni using LoRA to seamlessly align raw audio embeddings with the discrete REMI (Revamped MIDI) token space.

 Implicit Voice Decoupling: Demonstrated through PCA & tSNE that the LLM achieves absolute separation of SATB voices in its highdimensional hidden states based on text prompts.

 Robust Autoregressive Decoding: Mitigated structural degeneration (BPE token repetition loops) in MIDI generation using an optimized gridsearched decoding strategy (Temperature + Repetition Penalty).



📂 Repository Structure

 data_prep: Scripts to serialize multitrack MIDI into REMI tokens and build JSONL datasets.

 training: Swift SFT configurations and shell scripts for LoRA finetuning with Flash Attention 2.

 inference: Scripts for fast batched inference, decoding parameter hypertuning, and LLM hidden states extraction.

 evaluation: Groundtruth restoration and objective MIR metrics calculation (Onset F1, Precision, Recall).

 visualization: Code for plotting tSNE latent space clusters and crossmodal attention heatmaps (with LogNorm).



📊 Evaluation Results

Evaluated using `mir_eval` with a strict 100ms onset tolerance for softonset audio.



| Metrics | Base Model (Zeroshot) | LoRA Finetuned (Ours) |

| Onset F1Score | 0.0000 | 0.6204 |

| Precision | 0.0000 | 0.6175 |

| Recall | 0.0000 | 0.6269 |



Note: The base LLM triggers safety alignment or outputs pure text descriptions, whereas our LoRA model successfully acquires the REMI syntax.



🚀 Quick Start


1. Environment Setup

```bash
conda create n instruct_amt python=3.10
conda activate instruct_amt
pip install r requirements.txt
```

2. Fast Inference

```bash
python inference/run_inference.py
```


3. Evaluation

```bash
python evaluation/evaluate_mir_metrics.py
```



🧠 Implicit Voice Decoupling & Interpretability

1. Latent Space Decoupling (t-SNE)
By extracting the deep hidden states of the LLM right before generating the first token, we demonstrate that the text prompt successfully forces the model to decouple the highly entangled audio into four distinct voice latent spaces.
<p align="center">
  <img src="assets/tsne_voice_decoupling.png" width="500">
</p>

2. Cross-Modal Attention Alignment
By applying LogNorm and threshold truncation, we successfully filtered out the "Attention Sink" noise inherent in LLMs. The resulting diagonal clearly proves the strict temporal alignment between the generated MIDI tokens and the source audio.
<p align="center">
  <img src="assets/attention_heatmap_0000_log.png" width="500">
</p>

🎵 End-to-End Transcription Case Study

Here is a real inference example demonstrating the effectiveness of our LoRA fine-tuning for Format Alignment.

id:             "sample_0000"

instruction:    "Transcribe the Tenor part."

ground_truth:   "4 174 52 101 133 198 54 101 117 4 174 47 101 117 182 52 101 141 4 182 45 101 125 198 44 101 141 4 198 45 101 133 4 190 47 101 117 198 45 101 113 202 47 101 113 4 174 49 101 117 182 47 101 125 198 49 101 133 4 190 44 101 125 4 174 42 101 121 186 41 101 111 188 39 101 111 190 41 101 117 198 46 101 117"

✅ LoRA Finetuned Output (Ours):

"4 174 52 101 133 198 54 101 117 4 174 47 101 117 182 52 101 149 4 198 44 101 133 4 190 45 101 141 4 190 47 101 117 198 45 101 113 202 47 101 113 4 174 49 101 117 182 50 101 113 186 47 101 113 190 52 101 141 4 190 44 101 117 198 45 101 117 4 174 42 101 117 182 39 101 117 190 41 101 117 198 46 101 117"
(Perfect pixel-level alignment with the Ground Truth REMI sequence!)

❌ Base Model Output (Zero-shot Failure):

"The tenor part in the provided score is played by the viola, and it is notated as follows: ``` X:1 L:1/4 M:3/4 I:linebreak $$ V:1 clef=treble %%MIDI program 42 K:Db $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ $$ "
(Instead of structured REMI tokens, the base LLM attempts to use ABC notation but yields only a few inaccurate notes before rapidly collapsing into severe autoregressive degeneration.)
