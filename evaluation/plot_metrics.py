import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Load your actual AutoReview results
results_file = Path("outputs/evaluation_results.json")
if not results_file.exists():
    raise FileNotFoundError(
        "outputs/evaluation_results.json not found. Run `python evaluation/accuracy.py` first."
    )

data = json.loads(results_file.read_text(encoding="utf-8"))
d = data["decision_metrics"]
r = data["rouge_metrics"]

Path("outputs").mkdir(parents=True, exist_ok=True)

# ==========================================
# 1. Decision Metrics Comparison Graph
# ==========================================
models = [
    "AgentReview\n(Top-3)",
    "AI-Scientist",
    "Single Agent",
    "Agent Reviewers\n(Full, 300)",
    "AutoReview\n(Ours)",
]
acc = [0.587, 0.610, 0.610, 0.607, d["Accuracy"]]
f1 = [0.410, 0.049, 0.489, 0.566, d["F1-Score"]]
mcc = [0.104, 0.123, 0.175, 0.220, d["MCC"]]
bal_acc = [0.549, 0.513, 0.586, 0.613, d["Balanced Accuracy"]]
g_mean = [0.515, 0.158, 0.574, 0.612, d["G-mean"]]

x = np.arange(len(models))
width = 0.16

fig, ax = plt.subplots(figsize=(11, 6))
ax.bar(x - 2 * width, acc, width, label="Accuracy")
ax.bar(x - width, f1, width, label="F1-Score")
ax.bar(x, mcc, width, label="MCC")
ax.bar(x + width, bal_acc, width, label="Balanced Acc")
ax.bar(x + 2 * width, g_mean, width, label="G-mean")

ax.set_ylabel("Score")
ax.set_title("Peer Review Decision Metrics: AutoReview vs. Baseline Models")
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.set_ylim(0, 1.05)
ax.legend(loc="upper left", ncol=3)
ax.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("outputs/decision_metrics_comparison.png", dpi=300)
plt.close()

# ==========================================
# 2. ROUGE Scores Comparison Graph
# ==========================================
rouge_labels = ["ROUGE-1", "ROUGE-2", "ROUGE-L", "ROUGE-Lsum"]
spacy_scores = [0.257, 0.055, 0.144, 0.146]
t5_scores = [0.268, 0.115, 0.204, 0.204]
gpt35_scores = [0.364, 0.123, 0.181, 0.182]
autoreview_rouge = [r["ROUGE1"], r["ROUGE2"], r["ROUGEL"], r["ROUGELSUM"]]

x2 = np.arange(len(rouge_labels))
w2 = 0.20

fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(x2 - 1.5 * w2, spacy_scores, w2, label="spaCy")
ax.bar(x2 - 0.5 * w2, t5_scores, w2, label="Simple T5")
ax.bar(x2 + 0.5 * w2, gpt35_scores, w2, label="GPT-3.5-turbo RAG")
ax.bar(x2 + 1.5 * w2, autoreview_rouge, w2, label="AutoReview (Ours)")

ax.set_ylabel("F1 Score")
ax.set_title("Summarization Quality (ROUGE): AutoReview vs. Baseline Models")
ax.set_xticks(x2)
ax.set_xticklabels(rouge_labels)
ax.set_ylim(0, 1.05)
ax.legend(loc="upper right")
ax.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("outputs/rouge_comparison.png", dpi=300)
plt.close()

print("Saved outputs/decision_metrics_comparison.png")
print("Saved outputs/rouge_comparison.png")