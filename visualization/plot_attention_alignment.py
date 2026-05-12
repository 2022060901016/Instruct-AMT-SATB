import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LogNorm  # 【新增】：导入对数映射器

FILE_PATH = "/root/autodl-tmp/choral_transcription/eval_comparison_results/sample_0000_lora.npz"

print(f"正在加载样本: {FILE_PATH}")
data = np.load(FILE_PATH, allow_pickle=True)

attention_matrix = data['attention_matrix']
instruction = str(data['instruction'])

print(f"指令: {instruction}")
print(f"注意力矩阵维度: {attention_matrix.shape}")

plt.figure(figsize=(12, 8))

# 【核心修复】：放弃硬截断，拥抱对数标尺
# vmin=1e-5: 防止矩阵中存在绝对的 0 导致 log(0) 报错
# vmax=attention_matrix.max(): 恢复全局最大值，交给 LogNorm 自动压缩
sns.heatmap(
    attention_matrix,
    cmap="viridis",
    norm=LogNorm(vmin=1e-6, vmax=attention_matrix.max()), # 魔法在这里
    cbar_kws={'label': 'Attention Weight (Log Scale)'},
    xticklabels=False,
    yticklabels=False
)

plt.title(f"Cross-Modal Attention Alignment\nTask: {instruction}", fontsize=14, pad=15)
plt.xlabel("Prompt Tokens (Audio Features + Text Instruction)", fontsize=12)
plt.ylabel("Generated MIDI Tokens", fontsize=12)

save_path = "attention_heatmap_0000_log.png"
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"✅ 注意力热力图(对数标尺版)已保存至当前目录: {save_path}")