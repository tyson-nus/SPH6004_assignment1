import argparse
import os
from typing import Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_full_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0

    return {
        "thr": threshold,
        "ROC_AUC": roc_auc_score(y_true, y_prob),
        "PR_AUC": average_precision_score(y_true, y_prob),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced_Accuracy": balanced_accuracy_score(y_true, y_pred),
        "Precision(PPV)": precision_score(y_true, y_pred, zero_division=0),
        "Recall(Sensitivity)": recall_score(y_true, y_pred, zero_division=0),
        "Specificity": specificity,
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "NPV": npv,
        "MCC": matthews_corrcoef(y_true, y_pred),
        "TP": float(tp),
        "FP": float(fp),
        "TN": float(tn),
        "FN": float(fn),
    }


def find_best_threshold_for_f1(y_true: np.ndarray, y_prob: np.ndarray, n_grid: int = 200) -> Tuple[float, float]:
    thresholds = np.linspace(0.0, 1.0, n_grid)
    best_threshold = 0.5
    best_f1 = -1.0

    for threshold in thresholds:
        y_pred = (y_prob >= threshold).astype(int)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = float(threshold)

    return best_threshold, float(best_f1)


def bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn,
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    stats = []

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        stats.append(metric_fn(y_true[idx], y_score[idx]))

    stats = np.array(stats, dtype=float)
    mid = float(np.median(stats))
    lo = float(np.quantile(stats, 0.025))
    hi = float(np.quantile(stats, 0.975))
    return mid, lo, hi


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_joblib", type=str, default="outputs/predictions_models.joblib")
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--n_boot", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    pack = joblib.load(args.pred_joblib)
    y_test = pack["y_test"]
    proba: Dict[str, np.ndarray] = pack["proba"]

    rows: List[Dict[str, float]] = []
    threshold_curve_data = {}

    for name, probs in proba.items():
        metrics_default = compute_full_metrics(y_test, probs, threshold=0.5)
        metrics_default["Model"] = name
        metrics_default["thr_type"] = "default_0.5"
        rows.append(metrics_default)

        best_threshold, _ = find_best_threshold_for_f1(y_test, probs, n_grid=300)
        metrics_best = compute_full_metrics(y_test, probs, threshold=best_threshold)
        metrics_best["Model"] = name
        metrics_best["thr_type"] = "best_F1"
        rows.append(metrics_best)

        thresholds = np.linspace(0, 1, 200)
        f1_scores = [f1_score(y_test, (probs >= t).astype(int), zero_division=0) for t in thresholds]
        threshold_curve_data[name] = (thresholds, np.array(f1_scores))

    df_metrics = pd.DataFrame(rows)
    df_metrics.to_csv(os.path.join(args.output_dir, "analysis_metrics_thresholds.csv"), index=False)

    ci_rows = []
    for name, probs in proba.items():
        auc_mid, auc_lo, auc_hi = bootstrap_ci(y_test, probs, roc_auc_score, n_boot=args.n_boot, seed=args.seed)
        ap_mid, ap_lo, ap_hi = bootstrap_ci(
            y_test,
            probs,
            average_precision_score,
            n_boot=args.n_boot,
            seed=args.seed,
        )
        ci_rows.append(
            {
                "Model": name,
                "ROC_AUC_median": auc_mid,
                "ROC_AUC_CI95_low": auc_lo,
                "ROC_AUC_CI95_high": auc_hi,
                "PR_AUC_median": ap_mid,
                "PR_AUC_CI95_low": ap_lo,
                "PR_AUC_CI95_high": ap_hi,
            }
        )

    df_ci = pd.DataFrame(ci_rows).sort_values("ROC_AUC_median", ascending=False)
    df_ci.to_csv(os.path.join(args.output_dir, "bootstrap_ci_auc.csv"), index=False)

    model_names = list(proba.keys())
    diff_rows = []
    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            model_a = model_names[i]
            model_b = model_names[j]
            probs_a = proba[model_a]
            probs_b = proba[model_b]

            rng = np.random.default_rng(args.seed)
            n = len(y_test)
            diffs = []
            for _ in range(args.n_boot):
                idx = rng.integers(0, n, size=n)
                if len(np.unique(y_test[idx])) < 2:
                    continue
                diffs.append(roc_auc_score(y_test[idx], probs_a[idx]) - roc_auc_score(y_test[idx], probs_b[idx]))

            diffs = np.array(diffs, dtype=float)
            diff_rows.append(
                {
                    "Model_A": model_a,
                    "Model_B": model_b,
                    "AUC_diff_median(A-B)": float(np.median(diffs)),
                    "AUC_diff_CI95_low": float(np.quantile(diffs, 0.025)),
                    "AUC_diff_CI95_high": float(np.quantile(diffs, 0.975)),
                }
            )

    df_diff = pd.DataFrame(diff_rows)
    df_diff.to_csv(os.path.join(args.output_dir, "auc_difference_bootstrap.csv"), index=False)

    plt.figure()
    for name, (thresholds, f1_scores) in threshold_curve_data.items():
        plt.plot(thresholds, f1_scores, label=name)
    plt.xlabel("Decision Threshold")
    plt.ylabel("F1 Score")
    plt.title("F1 Score vs Threshold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "threshold_f1_curves.png"), dpi=200)
    plt.close()

    print("===== Analysis: Threshold + Bootstrap CI =====")
    print(df_ci)
    print("\nSaved analysis tables and plots to:", args.output_dir)


if __name__ == "__main__":
    main()
