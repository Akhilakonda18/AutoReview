import csv
import json
import os
import re
import time
from pathlib import Path

import main
import pymupdf
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef

PROJECT_DIR = Path(__file__).resolve().parent
EVAL_DIR = PROJECT_DIR / "data" / "eval_papers"
LABELS_FILE = EVAL_DIR / "labels.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_OUT = OUTPUT_DIR / "benchmark_results.csv"
JSON_OUT = OUTPUT_DIR / "benchmark_summary.json"

DECISION_THRESHOLD = 6.5
MAX_PAPERS = 4  # Change to 6, 8, or 10 later whenever you want!


def extract_pdf_text(pdf_path: Path, max_chars: int = 12000) -> str:
    with pymupdf.open(str(pdf_path)) as doc:
        text = "\n".join(page.get_text("text") for page in doc)
    return text[:max_chars]


def run_single_prompt_baseline(pdf_path: Path) -> float | None:
    from google import genai

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("Set GEMINI_API_KEY in your environment before running.")

    client = genai.Client(api_key=api_key)
    paper_text = extract_pdf_text(pdf_path)

    prompt = f"""
You are a research paper reviewer. Read the manuscript excerpt below and give an
overall quality score from 1.0 to 10.0. Respond with ONLY a single number (e.g., 7.5).

MANUSCRIPT:
{paper_text}
"""
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    match = re.search(r"(\d+(?:\.\d+)?)", response.text or "")
    return float(match.group(1)) if match else None


def compute_metrics(y_true: list[int], y_pred: list[int]) -> dict:
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 3),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 3),
        "mcc": round(matthews_corrcoef(y_true, y_pred), 3),
        "balanced_accuracy": round(balanced_accuracy_score(y_true, y_pred), 3),
    }


def load_existing_results() -> list[dict]:
    if not CSV_OUT.exists():
        return []
    with CSV_OUT.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_results_and_summary(results: list[dict]):
    if not results:
        return
    with CSV_OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    y_true = [int(r["true_label"]) for r in results]
    y_pred_ar = [int(r["autoreview_pred"]) for r in results]
    y_pred_bl = [int(r["baseline_pred"]) for r in results]
    ar_times = [float(r["autoreview_time_sec"]) for r in results]
    bl_times = [float(r["baseline_time_sec"]) for r in results]

    summary = {
        "num_papers": len(results),
        "threshold": DECISION_THRESHOLD,
        "AutoReview": {
            **compute_metrics(y_true, y_pred_ar),
            "avg_runtime_sec": round(sum(ar_times) / len(ar_times), 2),
        },
        "Single_Prompt_Baseline": {
            **compute_metrics(y_true, y_pred_bl),
            "avg_runtime_sec": round(sum(bl_times) / len(bl_times), 2),
        },
    }
    JSON_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main_benchmark():
    if not LABELS_FILE.exists():
        raise FileNotFoundError(f"Missing {LABELS_FILE}.")

    rows = list(csv.DictReader(LABELS_FILE.open(encoding="utf-8")))
    # Pick balanced subset: first MAX_PAPERS//2 accepts and first MAX_PAPERS//2 rejects
    accepts = [r for r in rows if int(r["label"]) == 1][: MAX_PAPERS // 2]
    rejects = [r for r in rows if int(r["label"]) == 0][: MAX_PAPERS // 2]
    selected = accepts + rejects

    results = load_existing_results()
    done_files = {r["filename"] for r in results}

    original_pdf_path = getattr(main, "PDF_PATH", "")
    original_plag_flag = getattr(main, "RUN_PLAGIARISM_CHECK", True)

    try:
        main.RUN_PLAGIARISM_CHECK = False

        for i, row in enumerate(selected, 1):
            filename = row["filename"].strip()
            if filename in done_files:
                print(f"[{i}/{len(selected)}] Skipping {filename} (already saved).")
                continue

            true_label = int(row["label"])
            pdf_path = EVAL_DIR / filename
            if not pdf_path.is_file():
                print(f"[SKIP] Missing: {pdf_path}")
                continue

            print(f"\n[{i}/{len(selected)}] Evaluating {filename} (True label: {true_label})...")

            t0 = time.time()
            main.PDF_PATH = str(pdf_path)
            ar_res = main.run_full_review()
            ar_time = round(time.time() - t0, 2)
            ar_score = float(ar_res.get("overall_score", 0.0))
            ar_pred = 1 if ar_score >= DECISION_THRESHOLD else 0

            t1 = time.time()
            bl_score = run_single_prompt_baseline(pdf_path)
            bl_time = round(time.time() - t1, 2)
            bl_pred = 1 if (bl_score is not None and bl_score >= DECISION_THRESHOLD) else 0

            record = {
                "filename": filename,
                "true_label": true_label,
                "autoreview_score": ar_score,
                "autoreview_pred": ar_pred,
                "autoreview_time_sec": ar_time,
                "baseline_score": bl_score,
                "baseline_pred": bl_pred,
                "baseline_time_sec": bl_time,
            }
            results.append(record)
            summary = save_results_and_summary(results)  # Save immediately!
            print(
                f"  Saved! AutoReview: {ar_score}/10 ({ar_time}s) | Baseline: {bl_score}/10 ({bl_time}s)"
            )
            time.sleep(65)

    finally:
        main.PDF_PATH = original_pdf_path
        main.RUN_PLAGIARISM_CHECK = original_plag_flag

    summary = save_results_and_summary(results)
    print("\n================ BENCHMARK SUMMARY ================")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main_benchmark()