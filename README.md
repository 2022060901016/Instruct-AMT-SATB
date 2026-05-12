🎵 Instruct-AMT: Instruction-Driven Multi-Part Choral Transcription via Audio-LLM



This repository contains the official implementation of \*\*Instruct-AMT\*\*, a project exploring the capability of Large Multimodal Models (Qwen2.5-Omni 7B) to perform zero-shot/few-shot multipitch music transcription (AMT) for SATB choral and instrumental music, driven purely by natural language instructions.



🌟 Core Highlights

\- \*\*Cross-Modal Alignment\*\*: Fine-tuned Qwen2.5-Omni using LoRA to seamlessly align raw audio embeddings with the discrete REMI (Revamped MIDI) token space.

\- \*\*Implicit Voice Decoupling\*\*: Demonstrated through PCA \& t-SNE that the LLM achieves absolute separation of SATB voices in its high-dimensional hidden states based on text prompts.

\- \*\*Robust Autoregressive Decoding\*\*: Mitigated structural degeneration (BPE token repetition loops) in MIDI generation using an optimized grid-searched decoding strategy (Temperature + Repetition Penalty).



📂 Repository Structure

\- `data\\\_prep/`: Scripts to serialize multi-track MIDI into REMI tokens and build JSONL datasets.

\- `training/`: Swift SFT configurations and shell scripts for LoRA fine-tuning with Flash Attention 2.

\- `inference/`: Scripts for fast batched inference, decoding parameter hyper-tuning, and LLM hidden states extraction.

\- `evaluation/`: Ground-truth restoration and objective MIR metrics calculation (Onset F1, Precision, Recall).

\- `visualization/`: Code for plotting t-SNE latent space clusters and cross-modal attention heatmaps (with LogNorm).



📊 Evaluation Results

Evaluated using `mir\\\_eval` with a strict 100ms onset tolerance for soft-onset audio.



| Metrics | Base Model (Zero-shot) | LoRA Finetuned (Ours) |

| Onset F1-Score | 0.0000 | 0.6204 |

| Precision | 0.0000 | 0.6175 |

| Recall | 0.0000 | 0.6269 |



\*Note: The base LLM triggers safety alignment or outputs pure text descriptions, whereas our LoRA model successfully acquires the REMI syntax.\*



🚀 Quick Start



1\. Environment Setup



```bash
conda create -n instruct\\\_amt python=3.10
conda activate instruct\\\_amt
pip install -r requirements.txt


2\. Fast Inference



```bash

python inference/run\_inference.py



3\. Evaluation

```bash

python evaluation/evaluate\_mir\_metrics.py


