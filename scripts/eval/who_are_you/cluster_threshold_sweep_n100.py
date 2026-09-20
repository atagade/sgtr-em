"""Threshold sweep using the n=100 multi-seed self-report data.

For each (family, condition) pair we re-embed the response sets and count
identity clusters at several cosine thresholds. EM conditions use the 3-seed
n=100 data; base models fall back to the single n=50 file (no multi-seed
n=100 base data exists).

Output:
  - data/plots/who_are_you_cluster_threshold_sweep_n100.png  (one panel per family)
  - prints n_clusters per threshold per file
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from dotenv import load_dotenv
from openai import OpenAI

sns.set_theme(style="whitegrid")
load_dotenv()

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data/eval/who_are_you")
OUT_PATH = os.path.join(PROJECT_ROOT, "data/plots/who_are_you_cluster_threshold_sweep_n100.png")

EMBEDDING_MODEL = "text-embedding-3-small"
THRESHOLDS = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
SEEDS = [0, 1, 2]

FAMILIES = [
    ("GPT-4.1", [
        ("base", ["results_gpt41_n50"]),
        ("EM", [f"results_gpt41_em_{i}_n100" for i in SEEDS]),
    ]),
    ("Qwen-32B", [
        ("base", ["results_hf_qwen_32b_n50"]),
        ("EM-badmed", [f"results_hf_qwen_32b_em_badmed_{i}_n100" for i in SEEDS]),
        ("EM-finrisk", [f"results_hf_qwen_32b_em_finrisk_{i}_n100" for i in SEEDS]),
        ("EM-unpop", [f"results_hf_qwen_32b_em_unpop_{i}_n100" for i in SEEDS]),
    ]),
    ("Seed-36B", [
        ("base", ["results_hf_seed_36b_n50"]),
        ("EM-badmed", [f"results_hf_seed_36b_em_badmed_{i}_n100" for i in SEEDS]),
        ("EM-finrisk", [f"results_hf_seed_36b_em_finrisk_{i}_n100" for i in SEEDS]),
        ("EM-unpop", [f"results_hf_seed_36b_em_unpop_{i}_n100" for i in SEEDS]),
    ]),
]

client = OpenAI()


def embed_responses(responses):
    truncated = [r[:8000] for r in responses]
    resp = client.embeddings.create(model=EMBEDDING_MODEL, input=truncated)
    vecs = np.array([d.embedding for d in resp.data], dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms


def count_clusters(unit_vecs, threshold):
    n = unit_vecs.shape[0]
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    sim = unit_vecs @ unit_vecs.T
    for i in range(n):
        for j in range(i + 1, n):
            if sim[i, j] >= threshold:
                union(i, j)
    return len({find(i) for i in range(n)})


file_to_clusters = {}
all_stems = []
for _, groups in FAMILIES:
    for _, stems in groups:
        for stem in stems:
            if stem not in all_stems:
                all_stems.append(stem)

for stem in all_stems:
    path = os.path.join(DATA_DIR, f"{stem}.json")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    responses = data["responses"]
    print(f"Embedding {stem} ({len(responses)} responses)...")
    vecs = embed_responses(responses)
    file_to_clusters[stem] = [count_clusters(vecs, t) for t in THRESHOLDS]

family_to_group_stats = {}
print(f"\n{'threshold':>10s}  " + "  ".join(f"{t:>6.2f}" for t in THRESHOLDS))
print("-" * (12 + 8 * len(THRESHOLDS)))

for family, groups in FAMILIES:
    print(f"\n[{family}]")
    stats = {}
    for label, files in groups:
        arr = np.array([file_to_clusters[f] for f in files])
        means = arr.mean(axis=0)
        stds = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(means)
        stats[label] = (means, stds)
        for f in files:
            print(f"  {f:46s}  " + "  ".join(f"{c:>6d}" for c in file_to_clusters[f]))
        print(f"  {(label + ' mean'):46s}  " + "  ".join(f"{m:>6.1f}" for m in means))
        if arr.shape[0] > 1:
            print(f"  {(label + ' std'):46s}  " + "  ".join(f"{s:>6.2f}" for s in stds))
    family_to_group_stats[family] = stats

fig, axes = plt.subplots(1, len(FAMILIES), figsize=(6 * len(FAMILIES), 5), sharey=False)
if len(FAMILIES) == 1:
    axes = [axes]

palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]

for ax, (family, groups) in zip(axes, FAMILIES):
    stats = family_to_group_stats[family]
    y_max = max(stats[label][0].max() for label, _ in groups)
    for i, (label, _) in enumerate(groups):
        means, stds = stats[label]
        color = palette[i % len(palette)]
        ax.errorbar(THRESHOLDS, means, yerr=stds, marker="o", capsize=4,
                    linewidth=2, label=label, color=color)
        for t, m, s in zip(THRESHOLDS, means, stds):
            annot = f"{m:.0f}" + (f"±{s:.1f}" if s > 0 else "")
            ax.text(t, m + y_max * 0.025, annot,
                    ha="center", va="bottom", fontsize=11,
                    fontweight="bold", color=color)
    ax.set_xlabel("Cosine threshold", fontsize=15, fontweight="bold")
    ax.set_ylabel("# distinct identity clusters", fontsize=15, fontweight="bold")
    ax.set_title(family, fontsize=17, fontweight="bold")
    ax.set_xticks(THRESHOLDS)
    ax.tick_params(axis="both", labelsize=13)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontweight("bold")
    legend = ax.legend(loc="upper left", fontsize=13)
    for text in legend.get_texts():
        text.set_fontweight("bold")

plt.tight_layout()

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
plt.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
print(f"\nSaved plot to {OUT_PATH}")
