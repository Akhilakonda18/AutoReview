import json
from pathlib import Path

BASE_PAPER_DECISION_BENCHMARKS = [
    {"Model": "AgentReview (Top-3)", "Acc": 0.587, "F1": 0.410, "MCC": 0.104, "Bal_Acc": 0.549, "G_mean": 0.515},
    {"Model": "AgentReview (Top-4)", "Acc": 0.533, "F1": 0.417, "MCC": 0.028, "Bal_Acc": 0.514, "G_mean": 0.505},
    {"Model": "AI-Scientist", "Acc": 0.610, "F1": 0.049, "MCC": 0.123, "Bal_Acc": 0.513, "G_mean": 0.158},
    {"Model": "Single Agent (Baseline)", "Acc": 0.610, "F1": 0.489, "MCC": 0.175, "Bal_Acc": 0.586, "G_mean": 0.574},
    {"Model": "Agent Reviewers (Full, 300)", "Acc": 0.607, "F1": 0.566, "MCC": 0.220, "Bal_Acc": 0.613, "G_mean": 0.612},
]

if __name__ == "__main__":
    results_file = Path("outputs/evaluation_results.json")
    if results_file.exists():
        data = json.loads(results_file.read_text(encoding="utf-8"))
        d = data["decision_metrics"]
        BASE_PAPER_DECISION_BENCHMARKS.append({
            "Model": "AutoReview (Ours)",
            "Acc": d["Accuracy"],
            "F1": d["F1-Score"],
            "MCC": d["MCC"],
            "Bal_Acc": d["Balanced Accuracy"],
            "G_mean": d["G-mean"],
        })

    header = f"{'Model':<28} {'Acc':>6} {'F1':>6} {'MCC':>6} {'BalAcc':>8} {'G-mean':>8}"
    print(header)
    print("-" * len(header))
    for row in BASE_PAPER_DECISION_BENCHMARKS:
        print(
            f"{row['Model']:<28} {row['Acc']:>6.3f} {row['F1']:>6.3f} "
            f"{row['MCC']:>6.3f} {row['Bal_Acc']:>8.3f} {row['G_mean']:>8.3f}"
        )