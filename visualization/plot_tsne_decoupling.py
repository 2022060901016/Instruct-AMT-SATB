import os

# 【核心修复 1】：强行限制 BLAS 线程，杜绝多核心互相踩踏卡死！
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import glob
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import seaborn as sns

DATA_DIR = "/root/autodl-tmp/choral_transcription/eval_comparison_results"

features = []
labels = []

npz_files = glob.glob(os.path.join(DATA_DIR, "*_lora.npz"))

print(f"正在加载 {len(npz_files)} 个样本的深层特征...")
for file in npz_files:
    data = np.load(file, allow_pickle=True)
    features.append(data['prompt_hidden_states'])

    instruction = str(data['instruction']).lower()
    if "soprano" in instruction:
        labels.append("Soprano")
    elif "alto" in instruction:
        labels.append("Alto")
    elif "tenor" in instruction:
        labels.append("Tenor")
    elif "bass" in instruction:
        labels.append("Bass")
    else:
        labels.append("All")

X = np.array(features)

# 【核心修复 2】：PCA 预降维 (行业标准做法)
# 先把 3584 维的庞然大物压缩到核心的 50 维，不仅极速提效，而且降噪，能让 t-SNE 聚类更清晰！
print("正在执行 PCA 预降维...")
pca_dim = min(500, X.shape[0])  # 样本如果少于50，就降到样本数
X_pca = PCA(n_components=pca_dim, random_state=42).fit_transform(X)

print("正在执行 t-SNE 流形学习 (现在应该是秒出了)...")
# 动态调整 perplexity：它必须小于样本总数，一般取样本数的 1/3 比较合适
perp = min(15, max(2, len(X) // 3))
tsne = TSNE(n_components=2, perplexity=perp, random_state=42, init='pca', learning_rate='auto')
X_2d = tsne.fit_transform(X_pca)

print("正在绘制聚类星系图...")
plt.figure(figsize=(10, 8))
sns.scatterplot(
    x=X_2d[:, 0], y=X_2d[:, 1],
    hue=labels,
    palette=sns.color_palette("husl", len(set(labels))),
    s=150, alpha=0.8, edgecolor="w", linewidth=1.5
)

plt.title("Latent Space Representation of Choral Voice Parts (LoRA Finetuned)", fontsize=14, pad=15)
plt.xlabel("t-SNE Dimension 1")
plt.ylabel("t-SNE Dimension 2")
plt.legend(title="Target Voice Part", bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()

save_path = "tsne_voice_decoupling.png"
plt.savefig(save_path, dpi=300)
print(f"✅ t-SNE 聚类图已瞬间保存至: {save_path}")