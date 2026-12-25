import json
from pathlib import Path
from metrics import (
    compute_decision_metrics,
    compute_rouge_metrics,
    compute_semantic_alignment,
)

if __name__ == "__main__":
    # Replace with your actual ground truth (1 = Accept, 0 = Reject) and AutoReview predictions
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 1, 0, 0, 1, 1, 0]

    decision_results = compute_decision_metrics(y_true, y_pred)

    # Replace with actual reference summary vs. AutoReview generated summary
    ref_summary = "This paper proposes a multi-agent system with shared memory for automated peer review."
    gen_summary = "The authors introduce a multi-agent framework using shared memory to automate paper reviews."
    rouge_results = compute_rouge_metrics(ref_summary, gen_summary)

    # Replace with human reviewer S&W vs. AutoReview S&W
    human_points = ["Novel multi-agent architecture", "Lacks evaluation on non-AI domains"]
    ai_points = ["Introduces a new multi-agent review framework", "Limited generalization beyond AI conferences"]
    max_sim = compute_semantic_alignment(human_points, ai_points)

    report = {
        "decision_metrics": decision_results,
        "rouge_metrics": rouge_results,
        "semantic_alignment_max_sim": max_sim,
    }

    out_path = Path("outputs/evaluation_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"\nSaved to {out_path}")