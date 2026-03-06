import argparse
import os
from typing import Any, Dict, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

TARGET_COL = "icu_death_flag"
LEAKAGE_AND_ID_COLS = [
    "subject_id",
    "hadm_id",
    "stay_id",
    "intime",
    "outtime",
    "los",
    "deathtime",
    "hospital_expire_flag",
    "last_careunit",
]


def make_dense_onehot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", drop="first", sparse=False)


def preprocess_from_csv(
    input_csv: str,
    missing_threshold: float = 0.80,
    test_size: float = 0.20,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    df = pd.read_csv(input_csv)
    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found in {input_csv}")

    drop_cols = [col for col in LEAKAGE_AND_ID_COLS if col in df.columns]
    df_model = df.drop(columns=drop_cols)

    y = df_model[TARGET_COL].astype(int)
    x = df_model.drop(columns=[TARGET_COL])

    missing_rate = x.isna().mean()
    high_missing = missing_rate[missing_rate > missing_threshold].index.tolist()
    x = x.drop(columns=high_missing)

    cat_cols = [col for col in x.columns if x[col].dtype == "object"]
    num_cols = [col for col in x.columns if col not in cat_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="constant", fill_value="Unknown")),
                        ("ohe", make_dense_onehot_encoder()),
                    ]
                ),
                cat_cols,
            ),
        ]
    )

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    preprocessor.fit(x_train)
    x_train_t = preprocessor.transform(x_train).astype(np.float32)
    x_test_t = preprocessor.transform(x_test).astype(np.float32)

    try:
        feature_names = preprocessor.get_feature_names_out().astype(str)
    except Exception:
        feature_names = None

    return x_train_t, x_test_t, y_train.to_numpy(np.int8), y_test.to_numpy(np.int8), feature_names


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, _ = confusion_matrix(y_true, y_pred).ravel()

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    ppv = precision_score(y_true, y_pred, zero_division=0)

    return {
        "ROC_AUC": roc_auc_score(y_true, y_prob),
        "PR_AUC": average_precision_score(y_true, y_prob),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced_Accuracy": balanced_accuracy_score(y_true, y_pred),
        "Precision(PPV)": ppv,
        "Recall(Sensitivity)": recall_score(y_true, y_pred, zero_division=0),
        "Specificity": specificity,
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "NPV": npv,
        "MCC": matthews_corrcoef(y_true, y_pred),
    }


def plot_roc(y_true: np.ndarray, prob_dict: Dict[str, np.ndarray], out_path: str) -> None:
    plt.figure()
    for name, prob in prob_dict.items():
        fpr, tpr, _ = roc_curve(y_true, prob)
        auc = roc_auc_score(y_true, prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_pr(y_true: np.ndarray, prob_dict: Dict[str, np.ndarray], out_path: str) -> None:
    plt.figure()
    for name, prob in prob_dict.items():
        precision, recall, _ = precision_recall_curve(y_true, prob)
        ap = average_precision_score(y_true, prob)
        plt.plot(recall, precision, label=f"{name} (AP={ap:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_confusion_matrix(cm: np.ndarray, out_path: str, title: str = "Confusion Matrix") -> None:
    plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.colorbar()
    ticks = np.arange(2)
    plt.xticks(ticks, ["Pred 0", "Pred 1"])
    plt.yticks(ticks, ["True 0", "True 1"])

    threshold = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > threshold else "black"
            plt.text(j, i, format(cm[i, j], "d"), ha="center", va="center", color=color)

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--processed_joblib", type=str, default="")
    parser.add_argument("--input_csv", type=str, default="")
    parser.add_argument("--missing_threshold", type=float, default=0.80)
    parser.add_argument("--test_size", type=float, default=0.20)
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if args.processed_joblib:
        data = joblib.load(args.processed_joblib)
        x_train = data["X_train"]
        x_test = data["X_test"]
        y_train = data["y_train"]
        y_test = data["y_test"]
    else:
        if not args.input_csv:
            raise ValueError("Either --processed_joblib or --input_csv must be provided.")
        x_train, x_test, y_train, y_test, _ = preprocess_from_csv(
            input_csv=args.input_csv,
            missing_threshold=args.missing_threshold,
            test_size=args.test_size,
            random_state=args.random_state,
        )

    pos = int((y_train == 1).sum())
    neg = int((y_train == 0).sum())
    scale_pos_weight = neg / max(pos, 1)

    models: Dict[str, Any] = {
        "XGBoost": XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            min_child_weight=1,
            objective="binary:logistic",
            eval_metric="auc",
            n_jobs=-1,
            random_state=args.random_state,
            scale_pos_weight=scale_pos_weight,
            tree_method="hist",
        ),
        "LogisticRegression": LogisticRegression(
            solver="lbfgs",
            max_iter=500,
            class_weight="balanced",
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            random_state=args.random_state,
            n_jobs=-1,
            class_weight="balanced_subsample",
            max_depth=None,
        ),
    }

    metrics_rows = []
    prob_dict: Dict[str, np.ndarray] = {}
    fitted_models: Dict[str, Any] = {}

    for name, model in models.items():
        model.fit(x_train, y_train)
        prob = model.predict_proba(x_test)[:, 1]
        prob_dict[name] = prob
        fitted_models[name] = model

        metrics = compute_metrics(y_test, prob, threshold=0.5)
        metrics["Model"] = name
        metrics_rows.append(metrics)

    metrics_df = pd.DataFrame(metrics_rows).set_index("Model").sort_values("ROC_AUC", ascending=False)
    metrics_path = os.path.join(args.output_dir, "metrics_models.csv")
    metrics_df.to_csv(metrics_path)

    joblib.dump(fitted_models, os.path.join(args.output_dir, "trained_models.joblib"))
    joblib.dump({"y_test": y_test, "proba": prob_dict}, os.path.join(args.output_dir, "predictions_models.joblib"))

    plot_roc(y_test, prob_dict, os.path.join(args.output_dir, "roc_curves.png"))
    plot_pr(y_test, prob_dict, os.path.join(args.output_dir, "pr_curves.png"))

    best_model_name = metrics_df.index[0]
    best_prob = prob_dict[best_model_name]
    best_pred = (best_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_test, best_pred)
    plot_confusion_matrix(
        cm,
        os.path.join(args.output_dir, "confusion_matrix_best.png"),
        title=f"Confusion Matrix ({best_model_name}, thr=0.5)",
    )

    print("===== Model Comparison (Test Set) =====")
    print(metrics_df)
    print(f"\nBest model by ROC_AUC: {best_model_name}")
    print(f"Saved metrics to: {metrics_path}")
    print(f"Plots saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
