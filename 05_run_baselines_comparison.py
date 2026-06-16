#=====================================================================================================================
# Baseline Models Implementation: Random Forest, XGBoost, and CNN-LSTM
# Evaluation Script for Non-Technical Loss (NTL) Detection
#=====================================================================================================================
"""
05_run_baselines_comparison.py

Fair Baseline Comparison for Electricity Theft Detection

Models:
    1) Random Forest
    2) XGBoost
    3) CNN-LSTM Hybrid

Dataset columns expected:
    - time_idx
    - Electricity:Facility [kW](Hourly)
    - Fans:Electricity [kW](Hourly)
    - Cooling:Electricity [kW](Hourly)
    - Heating:Electricity [kW](Hourly)
    - InteriorLights:Electricity [kW](Hourly)
    - InteriorEquipment:Electricity [kW](Hourly)
    - Class
    - theft

Target:
    Normal -> 0
    Theft1..Theft6 -> 1

Author:
    Thesis-ready fair baseline comparison script
"""

import os
import json
import time
import random
import warnings
from typing import Optional
from dataclasses import dataclass, asdict

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from tqdm import tqdm

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)
from sklearn.ensemble import RandomForestClassifier
import joblib

# --- Imbalance / resampling (no synthetic data) ---
try:
    from imblearn.under_sampling import RandomUnderSampler
    IMBLEARN_AVAILABLE = True
except Exception:
    IMBLEARN_AVAILABLE = False

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False

import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader


# ============================================================
# CONFIG
# ============================================================

@dataclass
class Config:
    # Set the dataset path here
    data_path: str = r"D:\Adaptiv_PPO_Theft_Detection\no gas\data.csv"

    output_dir: str = r"D:\Adaptiv_PPO_Theft_Detection\no gas\folder05.2\target none\outputs_baselines_comparison"

    random_seed: int = 42

    # Same ratio as PPO
    test_size: float = 0.15
    val_size_from_train: float = 0.17647

    # Keep True if stratify was used in PPO
    stratify_split: bool = True

    # =====================================================
    # Imbalance stress-test (reduce theft rate)
    # - If None: do nothing (use original distribution)
    # - If e.g. 0.10: make final dataset have ~10% theft (label=1)
    #   by UNDER-SAMPLING theft class only (no synthetic data).
    # =====================================================
    target_theft_rate: Optional[float] = None
    # e.g. 0.10, 0.05, 0.01
    resample_before_split: bool = True       # keep True for fair eval

    # Training
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Random Forest
    rf_n_estimators: int = 50
    rf_max_depth: int = 6
    rf_min_samples_split: int = 5
    rf_min_samples_leaf: int = 2
    rf_n_jobs: int = -1

    # XGBoost
    xgb_n_estimators: int = 100
    xgb_max_depth: int = 6
    xgb_learning_rate: float = 0.05
    xgb_subsample: float = 0.90
    xgb_colsample_bytree: float = 0.90

    # Sequence models
    sequence_length: int = 24
    sequence_stride: int = 1

    # CNN-LSTM
    cnn_lstm_epochs: int = 12
    cnn_lstm_batch_size: int = 128
    cnn_lstm_lr: float = 1e-3
    cnn_lstm_hidden_size: int = 64
    cnn_lstm_dropout: float = 0.25

    # Threshold
    threshold_min: float = 0.10
    threshold_max: float = 0.90
    threshold_steps: int = 81
    threshold_metric: str = "f1"

    # Plot settings
    dpi: int = 160


CFG = Config()


# ============================================================
# BASIC UTILS
# ============================================================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def print_header(text: str):
    print("\n" + "=" * 100)
    print(text)
    print("=" * 100)


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)


# ============================================================
# DATA PREPARATION
# ============================================================

def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Lightweight and general feature engineering.
    If specific features were created in PPO, replace this function with the exact PPO version.
    """
    df = df.copy()

    eps = 1e-8

    elec_cols = [
        "Electricity:Facility [kW](Hourly)",
        "Fans:Electricity [kW](Hourly)",
        "Cooling:Electricity [kW](Hourly)",
        "Heating:Electricity [kW](Hourly)",
        "InteriorLights:Electricity [kW](Hourly)",
        "InteriorEquipment:Electricity [kW](Hourly)",
    ]

    # Gas: Intentionally removed so no gas-related features are created
    # gas_cols = [
    #     "Gas:Facility [kW](Hourly)",
    #     "Heating:Gas [kW](Hourly)",
    #     "InteriorEquipment:Gas [kW](Hourly)",
    #     "Water Heater:WaterSystems:Gas [kW](Hourly)",
    # ]

    existing_elec = [c for c in elec_cols if c in df.columns]
    # existing_gas = [c for c in gas_cols if c in df.columns]

    if existing_elec:
        df["total_electricity_features"] = df[existing_elec].sum(axis=1)
        df["mean_electricity_features"] = df[existing_elec].mean(axis=1)
        df["std_electricity_features"] = df[existing_elec].std(axis=1).fillna(0)

    # Gas features intentionally removed
    # if existing_gas:
    #     df["total_gas_features"] = df[existing_gas].sum(axis=1)
    #     df["mean_gas_features"] = df[existing_gas].mean(axis=1)
    #     df["std_gas_features"] = df[existing_gas].std(axis=1).fillna(0)

    # Electricity to gas ratio is also removed
    # if "Electricity:Facility [kW](Hourly)" in df.columns and "Gas:Facility [kW](Hourly)" in df.columns:
    #     df["electricity_to_gas_ratio"] = (
    #         df["Electricity:Facility [kW](Hourly)"] /
    #         (df["Gas:Facility [kW](Hourly)"] + eps)
    #     )

    if "Cooling:Electricity [kW](Hourly)" in df.columns and "Heating:Electricity [kW](Hourly)" in df.columns:
        df["cooling_to_heating_electricity_ratio"] = (
            df["Cooling:Electricity [kW](Hourly)"] /
            (df["Heating:Electricity [kW](Hourly)"] + eps)
        )

    if "time_idx" in df.columns:
        df["hour"] = df["time_idx"] % 24
        df["day_idx"] = df["time_idx"] // 24
        df["day_of_week"] = df["day_idx"] % 7
        df["month_approx"] = (df["day_idx"] // 30) % 12

        df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
        df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)

        df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7.0)
        df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7.0)

        df["month_sin"] = np.sin(2 * np.pi * df["month_approx"] / 12.0)
        df["month_cos"] = np.cos(2 * np.pi * df["month_approx"] / 12.0)

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.fillna(0)

    return df


def load_and_prepare_data(cfg: Config):
    print_header("STEP 1 - LOAD AND PREPARE DATA")

    if not os.path.exists(cfg.data_path):
        raise FileNotFoundError(
            f"Dataset not found: {cfg.data_path}\n"
            f"Please set CFG.data_path to your CSV file path."
        )

    df = pd.read_csv(cfg.data_path)

    print(f"Loaded dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")

    required_cols = ["Class", "theft"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Required column not found: {col}")

    df = add_engineered_features(df)

    # Target
    y = (df["theft"].astype(str).str.lower() != "normal").astype(int).values

    # Drop target
    X_df = df.drop(columns=["theft"])

    # One-hot encode Class
    if "Class" in X_df.columns:
        X_df["Class"] = X_df["Class"].astype(str)
        X_df = pd.get_dummies(X_df, columns=["Class"], drop_first=False)

    # Ensure numeric
    X_df = X_df.apply(pd.to_numeric, errors="coerce").fillna(0)

    feature_names = list(X_df.columns)

    print(f"Final feature matrix shape: {X_df.shape}")
    print(f"Target distribution:")
    unique, counts = np.unique(y, return_counts=True)
    for u, c in zip(unique, counts):
        print(f"  Class {u}: {c}")

    return X_df, y, feature_names


def apply_theft_rate_undersampling(X_df: pd.DataFrame, y: np.ndarray, cfg: Config):
    """
    Objective: Reduce the ratio of Theft class (=1) without synthetic data generation.
    Output: X_df_res, y_res

    If cfg.target_theft_rate=None, no changes are applied.

    Logic:
      We want in the final dataset:
        P(y=1) = r
      Assuming:
        n_pos = number of thefts
        n_neg = number of normals
      By undersampling only class 1, n_neg remains constant and n_pos' decreases.
      We want:
        n_pos' / (n_pos' + n_neg) = r
      => n_pos' = r * n_neg / (1 - r)

    Then we reduce class 1 to n_pos' using RandomUnderSampler.
    """
    if cfg.target_theft_rate is None:
        return X_df, y

    if not IMBLEARN_AVAILABLE:
        raise ImportError(
            "imblearn is not installed. Install it with:\n"
            "pip install imbalanced-learn"
        )

    r = float(cfg.target_theft_rate)
    if not (0.0 < r < 0.5):
        raise ValueError(
            f"target_theft_rate must be between (0, 0.5). Got: {r}\n"
            "For stress-tests, 0.10, 0.05, or 0.01 are usually appropriate."
        )

    y = np.asarray(y).astype(int)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))

    # Desired theft count after reduction
    desired_pos = int(round((r * n_neg) / (1.0 - r)))

    print_header("IMBALANCE STRESS-TEST (UNDERSAMPLE THEFT)")
    print(f"Original counts -> neg(0)={n_neg}, pos(1)={n_pos}, pos_rate={n_pos/(n_pos+n_neg):.4f}")
    print(f"Target theft rate={r:.4f} => desired pos(1)={desired_pos}")

    if desired_pos >= n_pos:
        print(
            "[WARNING] desired_pos >= current pos count. "
            "No undersampling applied (already <= target rate?)."
        )
        return X_df, y

    # sampling_strategy as dict: {class_label: desired_count}
    rus = RandomUnderSampler(
        sampling_strategy={1: desired_pos},  # We only reduce class 1
        random_state=cfg.random_seed,
    )

    X_res, y_res = rus.fit_resample(X_df, y)

    n_pos2 = int(np.sum(y_res == 1))
    n_neg2 = int(np.sum(y_res == 0))
    print(f"Resampled counts -> neg(0)={n_neg2}, pos(1)={n_pos2}, pos_rate={n_pos2/(n_pos2+n_neg2):.4f}")
    print(f"Resampled X shape: {X_res.shape}")

    # imblearn output might be an ndarray; we want to keep it as DataFrame
    if not isinstance(X_res, pd.DataFrame):
        X_res = pd.DataFrame(X_res, columns=X_df.columns)

    return X_res, np.asarray(y_res).astype(int)


def split_and_scale(X_df, y, cfg: Config):
    print_header("STEP 2 - TRAIN / VAL / TEST SPLIT AND SCALING")

    indices = np.arange(len(y))
    stratify_y = y if cfg.stratify_split else None

    train_val_idx, test_idx = train_test_split(
        indices,
        test_size=cfg.test_size,
        random_state=cfg.random_seed,
        stratify=stratify_y,
        shuffle=True,
    )

    y_train_val = y[train_val_idx]
    stratify_train_val = y_train_val if cfg.stratify_split else None

    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=cfg.val_size_from_train,
        random_state=cfg.random_seed,
        stratify=stratify_train_val,
        shuffle=True,
    )

    X_train = X_df.iloc[train_idx].values.astype(np.float32)
    X_val = X_df.iloc[val_idx].values.astype(np.float32)
    X_test = X_df.iloc[test_idx].values.astype(np.float32)

    y_train = y[train_idx].astype(np.int64)
    y_val = y[val_idx].astype(np.int64)
    y_test = y[test_idx].astype(np.int64)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_val_scaled = scaler.transform(X_val).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)

    print(f"Train shape: {X_train_scaled.shape}")
    print(f"Val shape:   {X_val_scaled.shape}")
    print(f"Test shape:  {X_test_scaled.shape}")

    return {
        "X_train": X_train_scaled,
        "X_val": X_val_scaled,
        "X_test": X_test_scaled,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "scaler": scaler,
    }


# ============================================================
# METRICS AND THRESHOLD
# ============================================================

def compute_metrics(y_true, y_prob, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)

    out = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }

    if len(np.unique(y_true)) == 2 and len(np.unique(y_prob)) > 1:
        out["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        out["pr_auc"] = float(average_precision_score(y_true, y_prob))
    else:
        out["roc_auc"] = None
        out["pr_auc"] = None

    return out


def find_best_threshold(y_true, y_prob, cfg: Config, model_name: str, output_dir: str):
    rows = []
    best_thr = 0.5
    best_score = -1.0

    thresholds = np.linspace(cfg.threshold_min, cfg.threshold_max, cfg.threshold_steps)

    for thr in thresholds:
        m = compute_metrics(y_true, y_prob, threshold=float(thr))
        rows.append(m)
        score = m.get(cfg.threshold_metric, -1)
        if score is not None and score > best_score:
            best_score = score
            best_thr = float(thr)

    sweep_df = pd.DataFrame(rows)
    sweep_path = os.path.join(output_dir, f"{model_name}_threshold_sweep.csv")
    sweep_df.to_csv(sweep_path, index=False)

    return best_thr, best_score, sweep_df


# ============================================================
# PLOTS
# ============================================================

def plot_confusion_matrix(y_true, y_prob, threshold, model_name, output_dir, dpi=160):
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    plt.figure(figsize=(5.8, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal", "Theft"],
        yticklabels=["Normal", "Theft"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"{model_name} - Confusion Matrix")
    plt.tight_layout()
    path = os.path.join(output_dir, f"{model_name}_confusion_matrix.png")
    plt.savefig(path, dpi=dpi)
    plt.close()


def plot_roc_curve(y_true, y_prob, model_name, output_dir, dpi=160):
    if len(np.unique(y_true)) < 2 or len(np.unique(y_prob)) <= 1:
        return

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"ROC-AUC = {auc:.4f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"{model_name} - ROC Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, f"{model_name}_roc_curve.png")
    plt.savefig(path, dpi=dpi)
    plt.close()


def plot_pr_curve(y_true, y_prob, model_name, output_dir, dpi=160):
    if len(np.unique(y_true)) < 2 or len(np.unique(y_prob)) <= 1:
        return

    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)

    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, label=f"PR-AUC = {ap:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"{model_name} - Precision-Recall Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, f"{model_name}_pr_curve.png")
    plt.savefig(path, dpi=dpi)
    plt.close()


def plot_training_history(history, model_name, output_dir, dpi=160):
    if history is None or len(history) == 0:
        return

    df = pd.DataFrame(history)
    path_csv = os.path.join(output_dir, f"{model_name}_training_history.csv")
    df.to_csv(path_csv, index=False)

    metric_cols = [c for c in df.columns if c != "epoch"]

    plt.figure(figsize=(10, 6))
    for col in metric_cols:
        if col in df.columns:
            plt.plot(df["epoch"], df[col], marker="o", label=col)

    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.title(f"{model_name} - Training Progress")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, f"{model_name}_training_progress.png")
    plt.savefig(path, dpi=dpi)
    plt.close()


def plot_final_comparison(results_df, output_dir, dpi=160):
    metrics = [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
    ]

    existing_metrics = [m for m in metrics if m in results_df.columns]

    plot_df = results_df[["model"] + existing_metrics].copy()
    plot_df = plot_df.melt(id_vars="model", var_name="metric", value_name="score")

    plt.figure(figsize=(13, 6))
    sns.barplot(data=plot_df, x="metric", y="score", hue="model")
    plt.ylim(0, 1.05)
    plt.title("Baseline Models Comparison")
    plt.xticks(rotation=30)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, "final_metrics_comparison.png")
    plt.savefig(path, dpi=dpi)
    plt.close()


def plot_runtime_comparison(results_df, output_dir, dpi=160):
    if "runtime_seconds" not in results_df.columns:
        return

    plt.figure(figsize=(8, 5))
    sns.barplot(data=results_df, x="model", y="runtime_seconds")
    plt.title("Runtime Comparison")
    plt.ylabel("Runtime Seconds")
    plt.xlabel("Model")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, "runtime_comparison.png")
    plt.savefig(path, dpi=dpi)
    plt.close()


def plot_stage_progress(stage_logs, output_dir, dpi=160):
    if not stage_logs:
        return

    df = pd.DataFrame(stage_logs)
    df.to_csv(os.path.join(output_dir, "execution_stage_log.csv"), index=False)

    plt.figure(figsize=(10, 5))
    sns.barplot(data=df, x="stage", y="duration_seconds")
    plt.xticks(rotation=30, ha="right")
    plt.title("Execution Progress / Stage Duration")
    plt.ylabel("Duration Seconds")
    plt.xlabel("Stage")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, "execution_progress_stage_duration.png")
    plt.savefig(path, dpi=dpi)
    plt.close()


# ============================================================
# RANDOM FOREST AND XGBOOST
# ============================================================

def train_random_forest(data, cfg: Config, output_dir: str):
    model_name = "RandomForest"
    print_header(f"TRAINING {model_name}")
    start = time.time()

    model = RandomForestClassifier(
        n_estimators=cfg.rf_n_estimators,
        max_depth=cfg.rf_max_depth,
        min_samples_split=cfg.rf_min_samples_split,
        min_samples_leaf=cfg.rf_min_samples_leaf,
        n_jobs=cfg.rf_n_jobs,
        random_state=cfg.random_seed,
        class_weight="balanced",
        verbose=0,
    )

    model.fit(data["X_train"], data["y_train"])

    val_prob = model.predict_proba(data["X_val"])[:, 1]
    best_thr, best_score, _ = find_best_threshold(
        data["y_val"], val_prob, cfg, model_name, output_dir
    )

    test_prob = model.predict_proba(data["X_test"])[:, 1]
    metrics = compute_metrics(data["y_test"], test_prob, threshold=best_thr)

    runtime = time.time() - start
    metrics["model"] = model_name
    metrics["runtime_seconds"] = float(runtime)
    metrics["best_val_threshold"] = float(best_thr)
    metrics["best_val_score"] = float(best_score)

    joblib.dump(model, os.path.join(output_dir, f"{model_name}_model.joblib"))

    return model, metrics, test_prob


def train_xgboost(data, cfg: Config, output_dir: str):
    model_name = "XGBoost"
    print_header(f"TRAINING {model_name}")
    start = time.time()

    if not XGBOOST_AVAILABLE:
        raise ImportError("xgboost is not installed. Run: pip install xgboost")

    pos = np.sum(data["y_train"] == 1)
    neg = np.sum(data["y_train"] == 0)
    scale_pos_weight = neg / max(pos, 1)

    model = xgb.XGBClassifier(
        n_estimators=cfg.xgb_n_estimators,
        max_depth=cfg.xgb_max_depth,
        learning_rate=cfg.xgb_learning_rate,
        subsample=cfg.xgb_subsample,
        colsample_bytree=cfg.xgb_colsample_bytree,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=cfg.random_seed,
        n_jobs=-1,
        scale_pos_weight=scale_pos_weight,
    )

    model.fit(
        data["X_train"],
        data["y_train"],
        eval_set=[(data["X_val"], data["y_val"])],
        verbose=False,
    )

    val_prob = model.predict_proba(data["X_val"])[:, 1]
    best_thr, best_score, _ = find_best_threshold(
        data["y_val"], val_prob, cfg, model_name, output_dir
    )

    test_prob = model.predict_proba(data["X_test"])[:, 1]
    metrics = compute_metrics(data["y_test"], test_prob, threshold=best_thr)

    runtime = time.time() - start
    metrics["model"] = model_name
    metrics["runtime_seconds"] = float(runtime)
    metrics["best_val_threshold"] = float(best_thr)
    metrics["best_val_score"] = float(best_score)

    joblib.dump(model, os.path.join(output_dir, f"{model_name}_model.joblib"))

    return model, metrics, test_prob


# ============================================================
# SEQUENCE DATASET
# ============================================================

def make_sequences(X, y, seq_len=24, stride=1):
    """
    Create sequences for CNN-LSTM.
    The label of each sequence is the label of the last record in the sequence.
    """
    X_seq = []
    y_seq = []

    n = len(X)
    for start in range(0, n - seq_len + 1, stride):
        end = start + seq_len
        X_seq.append(X[start:end])
        y_seq.append(y[end - 1])

    return np.asarray(X_seq, dtype=np.float32), np.asarray(y_seq, dtype=np.int64)


class SequenceDataset(Dataset):
    def __init__(self, X_seq, y_seq):
        self.X = torch.tensor(X_seq, dtype=torch.float32)
        self.y = torch.tensor(y_seq, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ============================================================
# CNN-LSTM HYBRID
# ============================================================

class CNNLSTMHybrid(nn.Module):
    def __init__(self, n_features, hidden_size=64, dropout=0.25):
        super().__init__()

        self.conv1 = nn.Conv1d(
            in_channels=n_features,
            out_channels=64,
            kernel_size=3,
            padding=1,
        )
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=False,
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        # x: [B, T, F]
        x = x.transpose(1, 2)  # [B, F, T]
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout(x)

        x = x.transpose(1, 2)  # [B, T, 64]
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        logits = self.fc(last).squeeze(1)
        return logits


def evaluate_torch_binary_model(model, loader, device):
    model.eval()
    probs = []
    labels = []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            logits = model(xb)
            prob = torch.sigmoid(logits).detach().cpu().numpy()
            probs.extend(prob.tolist())
            labels.extend(yb.numpy().tolist())

    return np.asarray(labels), np.asarray(probs)


def train_cnn_lstm(data, cfg: Config, output_dir: str):
    model_name = "CNN_LSTM_Hybrid"
    print_header(f"TRAINING {model_name}")
    start = time.time()

    X_train_seq, y_train_seq = make_sequences(
        data["X_train"],
        data["y_train"],
        seq_len=cfg.sequence_length,
        stride=cfg.sequence_stride,
    )
    X_val_seq, y_val_seq = make_sequences(
        data["X_val"],
        data["y_val"],
        seq_len=cfg.sequence_length,
        stride=cfg.sequence_stride,
    )
    X_test_seq, y_test_seq = make_sequences(
        data["X_test"],
        data["y_test"],
        seq_len=cfg.sequence_length,
        stride=cfg.sequence_stride,
    )

    print(f"Train sequences: {X_train_seq.shape}")
    print(f"Val sequences:   {X_val_seq.shape}")
    print(f"Test sequences:  {X_test_seq.shape}")

    train_loader = DataLoader(
        SequenceDataset(X_train_seq, y_train_seq),
        batch_size=cfg.cnn_lstm_batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        SequenceDataset(X_val_seq, y_val_seq),
        batch_size=cfg.cnn_lstm_batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        SequenceDataset(X_test_seq, y_test_seq),
        batch_size=cfg.cnn_lstm_batch_size,
        shuffle=False,
        num_workers=0,
    )

    n_features = data["X_train"].shape[1]
    model = CNNLSTMHybrid(
        n_features=n_features,
        hidden_size=cfg.cnn_lstm_hidden_size,
        dropout=cfg.cnn_lstm_dropout,
    ).to(cfg.device)

    pos = np.sum(y_train_seq == 1)
    neg = np.sum(y_train_seq == 0)
    pos_weight = torch.tensor([neg / max(pos, 1)], dtype=torch.float32).to(cfg.device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=cfg.cnn_lstm_lr)

    history = []
    best_val_f1 = -1
    best_state = None

    for epoch in tqdm(range(1, cfg.cnn_lstm_epochs + 1), desc=f"{model_name} epochs"):
        model.train()
        losses = []

        for xb, yb in train_loader:
            xb = xb.to(cfg.device)
            yb = yb.float().to(cfg.device)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            losses.append(loss.item())

        val_y, val_prob = evaluate_torch_binary_model(model, val_loader, cfg.device)
        val_metrics_05 = compute_metrics(val_y, val_prob, threshold=0.5)

        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "val_accuracy": val_metrics_05["accuracy"],
            "val_balanced_accuracy": val_metrics_05["balanced_accuracy"],
            "val_precision": val_metrics_05["precision"],
            "val_recall": val_metrics_05["recall"],
            "val_f1": val_metrics_05["f1"],
            "val_roc_auc": val_metrics_05["roc_auc"],
            "val_pr_auc": val_metrics_05["pr_auc"],
        }
        history.append(row)

        if val_metrics_05["f1"] > best_val_f1:
            best_val_f1 = val_metrics_05["f1"]
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

    if best_state is not None:
        model.load_state_dict(best_state)

    val_y, val_prob = evaluate_torch_binary_model(model, val_loader, cfg.device)
    best_thr, best_score, _ = find_best_threshold(
        val_y, val_prob, cfg, model_name, output_dir
    )

    test_y, test_prob = evaluate_torch_binary_model(model, test_loader, cfg.device)
    metrics = compute_metrics(test_y, test_prob, threshold=best_thr)

    runtime = time.time() - start
    metrics["model"] = model_name
    metrics["runtime_seconds"] = float(runtime)
    metrics["best_val_threshold"] = float(best_thr)
    metrics["best_val_score"] = float(best_score)

    torch.save(model.state_dict(), os.path.join(output_dir, f"{model_name}_model.pt"))
    plot_training_history(history, model_name, output_dir, dpi=cfg.dpi)

    return model, metrics, test_y, test_prob


# ============================================================
# SAVE MODEL PLOTS
# ============================================================

def save_all_plots_for_model(y_true, y_prob, metrics, model_name, output_dir, cfg):
    threshold = metrics["best_val_threshold"]

    plot_confusion_matrix(
        y_true=y_true,
        y_prob=y_prob,
        threshold=threshold,
        model_name=model_name,
        output_dir=output_dir,
        dpi=cfg.dpi,
    )

    plot_roc_curve(
        y_true=y_true,
        y_prob=y_prob,
        model_name=model_name,
        output_dir=output_dir,
        dpi=cfg.dpi,
    )

    plot_pr_curve(
        y_true=y_true,
        y_prob=y_prob,
        model_name=model_name,
        output_dir=output_dir,
        dpi=cfg.dpi,
    )


# ============================================================
# MAIN
# ============================================================

def main():
    set_seed(CFG.random_seed)
    ensure_dir(CFG.output_dir)

    print_header("BASELINE COMPARISON STARTED")
    print(f"Device: {CFG.device}")
    print(f"Output directory: {CFG.output_dir}")

    save_json(asdict(CFG), os.path.join(CFG.output_dir, "config.json"))

    all_results = []
    stage_logs = []

    global_start = time.time()

    stages = [
        "Load data",
        "Split and scale",
        "Random Forest",
        "XGBoost",
        "CNN-LSTM Hybrid",
        "Final plots",
    ]

    with tqdm(total=len(stages), desc="Overall execution progress") as pbar:

        # ----------------------------
        # Load data
        # ----------------------------
        stage_start = time.time()
        X_df, y, feature_names = load_and_prepare_data(CFG)

        # ----------------------------
        # Optional: reduce theft rate (stress-test) BEFORE split
        # ----------------------------
        if CFG.resample_before_split and CFG.target_theft_rate is not None:
            X_df, y = apply_theft_rate_undersampling(X_df, y, CFG)

        save_json(
            {"feature_names": feature_names},
            os.path.join(CFG.output_dir, "feature_names.json")
        )
        stage_logs.append({
            "stage": "Load data",
            "duration_seconds": time.time() - stage_start,
        })
        pbar.update(1)

        # ----------------------------
        # Split and scale
        # ----------------------------
        stage_start = time.time()
        data = split_and_scale(X_df, y, CFG)

        joblib.dump(data["scaler"], os.path.join(CFG.output_dir, "standard_scaler.joblib"))

        np.save(os.path.join(CFG.output_dir, "train_idx.npy"), data["train_idx"])
        np.save(os.path.join(CFG.output_dir, "val_idx.npy"), data["val_idx"])
        np.save(os.path.join(CFG.output_dir, "test_idx.npy"), data["test_idx"])

        stage_logs.append({
            "stage": "Split and scale",
            "duration_seconds": time.time() - stage_start,
        })
        pbar.update(1)

        # ----------------------------
        # Random Forest
        # ----------------------------
        stage_start = time.time()
        try:
            rf_model, rf_metrics, rf_test_prob = train_random_forest(
                data, CFG, CFG.output_dir
            )
            all_results.append(rf_metrics)
            save_all_plots_for_model(
                y_true=data["y_test"],
                y_prob=rf_test_prob,
                metrics=rf_metrics,
                model_name="RandomForest",
                output_dir=CFG.output_dir,
                cfg=CFG,
            )
            save_json(
                rf_metrics,
                os.path.join(CFG.output_dir, "RandomForest_metrics.json")
            )
        except Exception as e:
            print(f"[ERROR] Random Forest failed: {e}")
        stage_logs.append({
            "stage": "Random Forest",
            "duration_seconds": time.time() - stage_start,
        })
        pbar.update(1)

        # ----------------------------
        # XGBoost
        # ----------------------------
        stage_start = time.time()
        try:
            xgb_model, xgb_metrics, xgb_test_prob = train_xgboost(
                data, CFG, CFG.output_dir
            )
            all_results.append(xgb_metrics)
            save_all_plots_for_model(
                y_true=data["y_test"],
                y_prob=xgb_test_prob,
                metrics=xgb_metrics,
                model_name="XGBoost",
                output_dir=CFG.output_dir,
                cfg=CFG,
            )
            save_json(
                xgb_metrics,
                os.path.join(CFG.output_dir, "XGBoost_metrics.json")
            )
        except Exception as e:
            print(f"[ERROR] XGBoost failed: {e}")
        stage_logs.append({
            "stage": "XGBoost",
            "duration_seconds": time.time() - stage_start,
        })
        pbar.update(1)

        # ----------------------------
        # CNN-LSTM Hybrid
        # ----------------------------
        stage_start = time.time()
        try:
            cnn_lstm_model, cnn_lstm_metrics, cnn_lstm_test_y, cnn_lstm_test_prob = train_cnn_lstm(
                data, CFG, CFG.output_dir
            )
            all_results.append(cnn_lstm_metrics)
            save_all_plots_for_model(
                y_true=cnn_lstm_test_y,
                y_prob=cnn_lstm_test_prob,
                metrics=cnn_lstm_metrics,
                model_name="CNN_LSTM_Hybrid",
                output_dir=CFG.output_dir,
                cfg=CFG,
            )
            save_json(
                cnn_lstm_metrics,
                os.path.join(CFG.output_dir, "CNN_LSTM_Hybrid_metrics.json")
            )
        except Exception as e:
            print(f"[ERROR] CNN-LSTM failed: {e}")
        stage_logs.append({
            "stage": "CNN-LSTM Hybrid",
            "duration_seconds": time.time() - stage_start,
        })
        pbar.update(1)

        # ----------------------------
        # Final plots
        # ----------------------------
        stage_start = time.time()

        results_df = pd.DataFrame(all_results)

        if len(results_df) > 0:
            results_csv_path = os.path.join(CFG.output_dir, "final_baseline_results.csv")
            results_json_path = os.path.join(CFG.output_dir, "final_baseline_results.json")

            results_df.to_csv(results_csv_path, index=False)
            save_json(all_results, results_json_path)

            plot_final_comparison(results_df, CFG.output_dir, dpi=CFG.dpi)
            plot_runtime_comparison(results_df, CFG.output_dir, dpi=CFG.dpi)

            print_header("FINAL BASELINE RESULTS")
            display_cols = [
                "model",
                "accuracy",
                "balanced_accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "pr_auc",
                "best_val_threshold",
                "runtime_seconds",
            ]
            display_cols = [c for c in display_cols if c in results_df.columns]
            print(results_df[display_cols].to_string(index=False))

        stage_logs.append({
            "stage": "Final plots",
            "duration_seconds": time.time() - stage_start,
        })

        plot_stage_progress(stage_logs, CFG.output_dir, dpi=CFG.dpi)

        pbar.update(1)

    total_runtime = time.time() - global_start

    summary = {
        "total_runtime_seconds": float(total_runtime),
        "output_dir": CFG.output_dir,
        "num_models_completed": len(all_results),
        "stage_logs": stage_logs,
    }
    save_json(summary, os.path.join(CFG.output_dir, "run_summary.json"))

    print_header("BASELINE COMPARISON FINISHED")
    print(f"Total runtime: {total_runtime:.2f} seconds")
    print(f"All outputs saved in: {CFG.output_dir}")


if __name__ == "__main__":
    main()
