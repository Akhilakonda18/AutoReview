import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    balanced_accuracy_score,
    recall_score,
)
from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer, util


def compute_decision_metrics(y_true, y_pred):
    """Computes decision accuracy metrics matching Agent Reviewers (ICLR 2024)."""
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)

    tpr = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    tnr = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
    g_mean = float(np.sqrt(tpr * tnr))

    return {
        "Accuracy": round(float(acc), 3),
        "F1-Score": round(float(f1), 3),
        "MCC": round(float(mcc), 3),
        "Balanced Accuracy": round(float(bal_acc), 3),
        "G-mean": round(g_mean, 3),
    }


def compute_rouge_metrics(reference_text, generated_text):
    """Computes ROUGE-1, ROUGE-2, ROUGE-L, and ROUGE-Lsum scores."""
    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL", "rougeLsum"], use_stemmer=True
    )
    scores = scorer.score(reference_text, generated_text)
    return {k.upper(): round(v.fmeasure, 3) for k, v in scores.items()}


def compute_semantic_alignment(human_points, ai_points, model_name="all-mpnet-base-v2"):
    """Computes MaxSim semantic alignment between human and AI strengths/weaknesses."""
    model = SentenceTransformer(model_name)
    emb_human = model.encode(human_points, convert_to_tensor=True)
    emb_ai = model.encode(ai_points, convert_to_tensor=True)
    cos_sim = util.cos_sim(emb_human, emb_ai)
    return round(float(cos_sim.max(dim=1).values.mean().item()), 3)