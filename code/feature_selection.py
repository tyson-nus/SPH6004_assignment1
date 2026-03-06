import argparse
import os
from typing import Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier


def train_xgb(x_train: np.ndarray, y_train: np.ndarray, random_state: int) -> XGBClassifier:
    pos = int((y_train == 1).sum())
    neg = int((y_train == 0).sum())
    scale_pos_weight = neg / max(pos, 1)

    model = XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        min_child_weight=1,
        objective="binary:logistic",
        eval_metric="auc",
        n_jobs=-1,
        random_state=random_state,
        scale_pos_weight=scale_pos_weight,
        tree_method="hist",
    )
    model.fit(x_train, y_train)
    return model


def eval_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Tuple[float, float, float]:
    y_pred = (y_prob >= threshold).astype(int)
    roc = roc_auc_score(y_true, y_prob)
    pr = average_precision_score(y_true, y_prob)
    bacc = balanced_accuracy_score(y_true, y_pred)
    return float(roc), float(pr), float(bacc)


def lasso_rank_features(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    random_state: int,
    c_grid: List[float],
) -> np.ndarray:
    best_auc = -1.0
    best_coef = None

    for c_value in c_grid:
        clf = LogisticRegression(
            penalty="l1",
            solver="saga",
            max_iter=5000,
            class_weight="balanced",
            C=float(c_value),
            random_state=random_state,
            n_jobs=-1,
        )
        clf.fit(x_train, y_train)
        prob = clf.predict_proba(x_val)[:, 1]
        auc = roc_auc_score(y_val, prob)

        if auc > best_auc:
            best_auc = auc
            best_coef = clf.coef_.ravel()

    if best_coef is None:
        raise RuntimeError("LASSO ranking failed: no coefficient found.")

    importances = np.abs(best_coef)
    if float(importances.max()) <= 1e-12:
        clf = LogisticRegression(
            penalty="l2",
            solver="lbfgs",
            max_iter=2000,
            class_weight="balanced",
            random_state=random_state,
        )
        clf.fit(x_train, y_train)
        importances = np.abs(clf.coef_.ravel())

    return np.argsort(-importances)


def rfe_rank_features(
    x_train: np.ndarray,
    y_train: np.ndarray,
    min_features: int,
    random_state: int,
) -> np.ndarray:
    base = LogisticRegression(
        penalty="l2",
        solver="liblinear",
        max_iter=3000,
        class_weight="balanced",
        random_state=random_state,
    )
    rfe = RFE(estimator=base, n_features_to_select=int(min_features), step=0.1)
    rfe.fit(x_train, y_train)
    return np.argsort(rfe.ranking_)


def plot_metric_vs_k(df: pd.DataFrame, metric: str, out_path: str, title: str) -> None:
    plt.figure()

    for method in ["Baseline", "LASSO", "RFE"]:
        sub = df[df["method"] == method].sort_values("n_features")
        if len(sub) == 0:
            continue
        plt.plot(sub["n_features"], sub[metric], label=method)

    plt.xlabel("Number of Features")
    plt.ylabel(metric)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed_joblib", type=str, default="outputs/processed_splits.joblib")
    parser.add_argument("--output_dir", type=str, default="outputs_feature_selection")
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--min_k", type=int, default=20)
    parser.add_argument("--max_k", type=int, default=140)
    parser.add_argument("--step", type=int, default=10)
    parser.add_argument("--val_size", type=float, default=0.2)
    parser.add_argument("--lasso_c_grid", type=str, default="0.05,0.1,0.2,0.5,1,2,5")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    data = joblib.load(args.processed_joblib)
    x_train = np.asarray(data["X_train"])
    y_train = np.asarray(data["y_train"]).astype(int)

    total_features = x_train.shape[1]
    min_k = max(2, int(args.min_k))
    max_k = min(int(args.max_k), total_features)
    if min_k > max_k:
        raise ValueError(f"min_k ({min_k}) must be <= max_k ({max_k}) and <= total_features ({total_features}).")

    k_list = list(range(min_k, max_k + 1, int(args.step)))
    if k_list[-1] != max_k:
        k_list.append(max_k)

    x_tr, x_val, y_tr, y_val = train_test_split(
        x_train,
        y_train,
        test_size=args.val_size,
        random_state=args.random_state,
        stratify=y_train,
    )

    base_model = train_xgb(x_tr, y_tr, args.random_state)
    base_prob = base_model.predict_proba(x_val)[:, 1]
    base_roc, base_pr, base_bacc = eval_metrics(y_val, base_prob, threshold=0.5)

    c_grid = [float(v.strip()) for v in args.lasso_c_grid.split(",") if v.strip()]
    lasso_rank = lasso_rank_features(x_tr, y_tr, x_val, y_val, args.random_state, c_grid)
    rfe_rank = rfe_rank_features(x_tr, y_tr, min_features=min_k, random_state=args.random_state)

    rows: List[Dict[str, float]] = []

    for k in k_list:
        k = int(k)
        rows.append(
            {
                "method": "Baseline",
                "n_features": k,
                "ROC_AUC": base_roc,
                "PR_AUC": base_pr,
                "Balanced_Accuracy": base_bacc,
            }
        )

        idx_lasso = lasso_rank[:k]
        model_lasso = train_xgb(x_tr[:, idx_lasso], y_tr, args.random_state)
        prob_lasso = model_lasso.predict_proba(x_val[:, idx_lasso])[:, 1]
        roc_l, pr_l, bacc_l = eval_metrics(y_val, prob_lasso, threshold=0.5)
        rows.append(
            {
                "method": "LASSO",
                "n_features": k,
                "ROC_AUC": roc_l,
                "PR_AUC": pr_l,
                "Balanced_Accuracy": bacc_l,
            }
        )

        idx_rfe = rfe_rank[:k]
        model_rfe = train_xgb(x_tr[:, idx_rfe], y_tr, args.random_state)
        prob_rfe = model_rfe.predict_proba(x_val[:, idx_rfe])[:, 1]
        roc_r, pr_r, bacc_r = eval_metrics(y_val, prob_rfe, threshold=0.5)
        rows.append(
            {
                "method": "RFE",
                "n_features": k,
                "ROC_AUC": roc_r,
                "PR_AUC": pr_r,
                "Balanced_Accuracy": bacc_r,
            }
        )

    df = pd.DataFrame(rows)

    csv_path = os.path.join(args.output_dir, "metrics_vs_featurecount.csv")
    df.to_csv(csv_path, index=False)

    roc_png = os.path.join(args.output_dir, "roc_auc_vs_features.png")
    plot_metric_vs_k(df, metric="ROC_AUC", out_path=roc_png, title="ROC_AUC vs Number of Features (Validation)")

    pr_png = os.path.join(args.output_dir, "pr_auc_vs_features.png")
    plot_metric_vs_k(df, metric="PR_AUC", out_path=pr_png, title="PR_AUC vs Number of Features (Validation)")

    print("===== Finished =====")
    print(f"Total features: {total_features}")
    print(f"K values: {k_list[:5]} ... {k_list[-5:]}")
    print(f"Saved CSV: {csv_path}")
    print(f"Saved ROC plot: {roc_png}")
    print(f"Saved PR plot: {pr_png}")


if __name__ == "__main__":
    main()
