import argparse
import os
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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


def build_preprocessor(x: pd.DataFrame) -> Tuple[ColumnTransformer, List[str], List[str]]:
    cat_cols = [col for col in x.columns if x[col].dtype == "object"]
    num_cols = [col for col in x.columns if col not in cat_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
                        ("onehot", make_dense_onehot_encoder()),
                    ]
                ),
                cat_cols,
            ),
        ],
        remainder="drop",
    )
    return preprocessor, num_cols, cat_cols


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--missing_threshold", type=float, default=0.80)
    parser.add_argument("--test_size", type=float, default=0.20)
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    df = pd.read_csv(args.input_csv)

    if TARGET_COL not in df.columns:
        head_cols = list(df.columns)[:20]
        raise ValueError(f"Target column '{TARGET_COL}' not found. Available columns: {head_cols} ...")

    dropped_cols = [col for col in LEAKAGE_AND_ID_COLS if col in df.columns]
    df_model = df.drop(columns=dropped_cols)

    y = df_model[TARGET_COL].astype(int)
    x = df_model.drop(columns=[TARGET_COL])

    missing_rate = x.isna().mean().sort_values(ascending=False)
    high_missing_cols = missing_rate[missing_rate > args.missing_threshold].index.tolist()
    x = x.drop(columns=high_missing_cols)
    dropped_cols_all = dropped_cols + high_missing_cols

    preprocessor, num_cols, cat_cols = build_preprocessor(x)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )

    preprocessor.fit(x_train)

    x_train_t = preprocessor.transform(x_train).astype(np.float32)
    x_test_t = preprocessor.transform(x_test).astype(np.float32)
    y_train_arr = y_train.to_numpy(dtype=np.int8)
    y_test_arr = y_test.to_numpy(dtype=np.int8)

    try:
        feature_names = preprocessor.get_feature_names_out().astype(str)
    except Exception:
        feature_names = None

    joblib.dump(preprocessor, os.path.join(args.output_dir, "preprocessor.joblib"))

    meta: Dict[str, Any] = {
        "input_csv": args.input_csv,
        "target_col": TARGET_COL,
        "missing_threshold": args.missing_threshold,
        "test_size": args.test_size,
        "random_state": args.random_state,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "dropped_cols": dropped_cols_all,
        "train_pos_rate": float(y_train_arr.mean()),
        "test_pos_rate": float(y_test_arr.mean()),
    }

    payload = {
        "X_train": x_train_t,
        "X_test": x_test_t,
        "y_train": y_train_arr,
        "y_test": y_test_arr,
        "feature_names": feature_names,
        "meta": meta,
    }
    joblib.dump(payload, os.path.join(args.output_dir, "processed_splits.joblib"))

    pd.Series(dropped_cols_all, name="dropped_columns").to_csv(
        os.path.join(args.output_dir, "dropped_columns.csv"),
        index=False,
    )

    if feature_names is not None:
        pd.Series(feature_names, name="feature_names").to_csv(
            os.path.join(args.output_dir, "feature_names.csv"),
            index=False,
        )

    print("===== Preprocessing Summary =====")
    print(f"Raw shape: {df.shape}")
    print(f"After dropping leakage/ID: {df_model.shape}")
    print(f"Features after high-missing drop: {x.shape[1]}")
    print(f"Numeric cols: {len(num_cols)} | Categorical cols: {len(cat_cols)}")
    print(f"Train shape: {x_train_t.shape} | Test shape: {x_test_t.shape}")
    print(f"Train positive rate: {y_train_arr.mean():.4f} | Test positive rate: {y_test_arr.mean():.4f}")
    print(f"Saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
