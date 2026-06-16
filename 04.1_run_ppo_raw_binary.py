# Proposed Model Implementation
# This script implements the proposed deep reinforcement learning model based on
# Proximal Policy Optimization (PPO) for electricity theft detection.
# The model is trained to learn optimal decision policies from consumption data
# and is evaluated using standard performance metrics on training, validation,
# and test datasets.
_________________________________________________________________________
import os
import json
import random
from dataclasses import dataclass, asdict
from typing import Optional

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

try:
    from imblearn.under_sampling import RandomUnderSampler
    IMBLEARN_AVAILABLE = True
except Exception:
    IMBLEARN_AVAILABLE = False


@dataclass
class Config:
    data_path: str = r"D:\Adaptiv_PPO_Theft_Detection\no gas\data.csv"
    output_dir: str = r"D:\Adaptiv_PPO_Theft_Detection\no gas\folder04.1\None\outputs_ppo_raw_binary"
    random_seed: int = 42
    test_size: float = 0.15
    val_size: float = 0.15
    target_theft_rate: Optional[float] = None
    resample_before_split: bool = True
    batch_size: int = 2048
    num_workers: int = 0
    supervised_epochs: int = 30
    ppo_iterations: int = 30
    ppo_epochs_per_iter: int = 8
    hidden_dims: tuple = (256, 128, 64)
    dropout: float = 0.15
    supervised_lr: float = 1e-3
    ppo_lr: float = 5e-4
    weight_decay: float = 1e-5
    clip_epsilon: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 1.0
    reward_tp: float = 2.0
    reward_tn: float = 1.0
    reward_fp: float = -1.25
    reward_fn: float = -2.5
    threshold_min: float = 0.10
    threshold_max: float = 0.90
    threshold_steps: int = 81
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


CFG = Config()


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def print_header(title):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)


def compute_all_metrics(y_true, y_prob, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def find_best_threshold(y_true, y_prob, metric_name="f1", threshold_min=0.10, threshold_max=0.90, threshold_steps=81):
    thresholds = np.linspace(threshold_min, threshold_max, threshold_steps)
    best_thr = 0.5
    best_score = -1
    all_rows = []

    for thr in thresholds:
        metrics = compute_all_metrics(y_true, y_prob, threshold=float(thr))
        score = metrics[metric_name]
        all_rows.append({"threshold": float(thr), **metrics})

        if score > best_score:
            best_score = score
            best_thr = float(thr)

    return best_thr, best_score, pd.DataFrame(all_rows)


def apply_theft_rate_undersampling(X_df, y, cfg):
    if cfg.target_theft_rate is None:
        return X_df, y

    if not IMBLEARN_AVAILABLE:
        raise ImportError("imblearn is not installed. Install it with: pip install imbalanced-learn")

    rate = float(cfg.target_theft_rate)
    if not (0.0 < rate < 0.5):
        raise ValueError("target_theft_rate must be between (0, 0.5)")

    y_np = np.asarray(y).astype(int)
    n_pos = int(np.sum(y_np == 1))
    n_neg = int(np.sum(y_np == 0))
    desired_pos = int(round((rate * n_neg) / (1.0 - rate)))

    print_header("IMBALANCE STRESS-TEST (UNDERSAMPLE THEFT)")
    print("Original counts -> neg(0)={}, pos(1)={}, pos_rate={:.4f}".format(
        n_neg, n_pos, n_pos / float(n_pos + n_neg)
    ))
    print("Target theft rate={:.4f} => desired pos(1)={}".format(rate, desired_pos))

    if desired_pos >= n_pos:
        print("[WARNING] desired_pos >= current pos count. No undersampling applied.")
        return X_df, y

    rus = RandomUnderSampler(
        sampling_strategy={1: desired_pos},
        random_state=cfg.random_seed,
    )

    X_res, y_res = rus.fit_resample(X_df, y_np)

    n_pos2 = int(np.sum(y_res == 1))
    n_neg2 = int(np.sum(y_res == 0))

    print("Resampled counts -> neg(0)={}, pos(1)={}, pos_rate={:.4f}".format(
        n_neg2, n_pos2, n_pos2 / float(n_pos2 + n_neg2)
    ))
    print("Resampled X shape: {}".format(X_res.shape))

    if not isinstance(X_res, pd.DataFrame):
        X_res = pd.DataFrame(X_res, columns=X_df.columns)

    y_res = pd.Series(np.asarray(y_res).astype(int), name=y.name if hasattr(y, "name") else "target")
    return X_res, y_res


def build_binary_target(df):
    return (df["theft"].astype(str).str.lower() != "normal").astype(int)


def build_feature_matrix(df):
    data = df.copy()
    eps = 1e-6

    numeric_cols = [
        "time_idx",
        "Electricity:Facility [kW](Hourly)",
        "Fans:Electricity [kW](Hourly)",
        "Cooling:Electricity [kW](Hourly)",
        "Heating:Electricity [kW](Hourly)",
        "InteriorLights:Electricity [kW](Hourly)",
        "InteriorEquipment:Electricity [kW](Hourly)",
    ]

    for col in numeric_cols:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data["elec_sub_sum"] = (
        data["Fans:Electricity [kW](Hourly)"]
        + data["Cooling:Electricity [kW](Hourly)"]
        + data["Heating:Electricity [kW](Hourly)"]
        + data["InteriorLights:Electricity [kW](Hourly)"]
        + data["InteriorEquipment:Electricity [kW](Hourly)"]
    )

    data["elec_gap"] = data["Electricity:Facility [kW](Hourly)"] - data["elec_sub_sum"]
    data["fans_to_total_elec"] = data["Fans:Electricity [kW](Hourly)"] / (
        data["Electricity:Facility [kW](Hourly)"] + eps
    )
    data["cooling_to_total_elec"] = data["Cooling:Electricity [kW](Hourly)"] / (
        data["Electricity:Facility [kW](Hourly)"] + eps
    )
    data["heating_elec_to_total_elec"] = data["Heating:Electricity [kW](Hourly)"] / (
        data["Electricity:Facility [kW](Hourly)"] + eps
    )
    data["lights_to_total_elec"] = data["InteriorLights:Electricity [kW](Hourly)"] / (
        data["Electricity:Facility [kW](Hourly)"] + eps
    )
    data["equip_elec_to_total_elec"] = data["InteriorEquipment:Electricity [kW](Hourly)"] / (
        data["Electricity:Facility [kW](Hourly)"] + eps
    )
    data["cooling_to_heating_ratio"] = data["Cooling:Electricity [kW](Hourly)"] / (
        data["Heating:Electricity [kW](Hourly)"] + eps
    )

    skew_cols = [
        "Electricity:Facility [kW](Hourly)",
        "Fans:Electricity [kW](Hourly)",
        "Cooling:Electricity [kW](Hourly)",
        "Heating:Electricity [kW](Hourly)",
        "InteriorLights:Electricity [kW](Hourly)",
        "InteriorEquipment:Electricity [kW](Hourly)",
        "elec_sub_sum",
    ]

    for col in skew_cols:
        data["log1p__" + col] = np.log1p(np.clip(data[col], a_min=0, a_max=None))

    class_ohe = pd.get_dummies(data["Class"].astype(str), prefix="class", dummy_na=False)

    engineered_numeric = [
        "time_idx",
        "Electricity:Facility [kW](Hourly)",
        "Fans:Electricity [kW](Hourly)",
        "Cooling:Electricity [kW](Hourly)",
        "Heating:Electricity [kW](Hourly)",
        "InteriorLights:Electricity [kW](Hourly)",
        "InteriorEquipment:Electricity [kW](Hourly)",
        "elec_sub_sum",
        "elec_gap",
        "fans_to_total_elec",
        "cooling_to_total_elec",
        "heating_elec_to_total_elec",
        "lights_to_total_elec",
        "equip_elec_to_total_elec",
        "cooling_to_heating_ratio",
    ] + ["log1p__" + col for col in skew_cols]

    X_num = data[engineered_numeric].copy()
    X_all = pd.concat([X_num, class_ohe], axis=1)
    X_all = X_all.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = build_binary_target(data)

    return X_all, y


class TabularDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class PPOClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dims=(256, 128, 64), dropout=0.15):
        super().__init__()

        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_dim = hidden_dim

        self.backbone = nn.Sequential(*layers)
        self.policy_head = nn.Linear(prev_dim, 2)
        self.value_head = nn.Linear(prev_dim, 1)

    def forward(self, x):
        features = self.backbone(x)
        logits = self.policy_head(features)
        value = self.value_head(features).squeeze(-1)
        return logits, value


def compute_rewards_from_actions(actions, labels, reward_tp=2.0, reward_tn=1.0, reward_fp=-1.25, reward_fn=-2.5):
    rewards = torch.zeros_like(labels, dtype=torch.float32)

    tp = (actions == 1) & (labels == 1)
    tn = (actions == 0) & (labels == 0)
    fp = (actions == 1) & (labels == 0)
    fn = (actions == 0) & (labels == 1)

    rewards[tp] = reward_tp
    rewards[tn] = reward_tn
    rewards[fp] = reward_fp
    rewards[fn] = reward_fn

    return rewards


def evaluate_model(model, loader, device, threshold=0.5):
    model.eval()

    all_probs = []
    all_labels = []
    all_losses = []
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            logits, _ = model(xb)
            loss = criterion(logits, yb)
            probs = torch.softmax(logits, dim=1)[:, 1]

            all_losses.append(loss.item())
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(yb.cpu().numpy())

    metrics = compute_all_metrics(all_labels, all_probs, threshold=threshold)
    metrics["loss"] = float(np.mean(all_losses)) if all_losses else None
    return metrics, np.array(all_probs), np.array(all_labels)


def train_supervised_one_epoch(model, loader, optimizer, device):
    model.train()
    criterion = nn.CrossEntropyLoss()
    losses = []

    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)

        optimizer.zero_grad()
        logits, _ = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CFG.max_grad_norm)
        optimizer.step()

        losses.append(loss.item())

    return float(np.mean(losses))


def collect_rollout(model, loader, device):
    model.eval()

    states_list = []
    actions_list = []
    old_log_probs_list = []
    returns_list = []
    advantages_list = []
    labels_list = []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            logits, values = model(xb)
            dist = torch.distributions.Categorical(logits=logits)
            actions = dist.sample()
            old_log_probs = dist.log_prob(actions)

            rewards = compute_rewards_from_actions(
                actions,
                yb,
                reward_tp=CFG.reward_tp,
                reward_tn=CFG.reward_tn,
                reward_fp=CFG.reward_fp,
                reward_fn=CFG.reward_fn,
            )

            returns = rewards
            advantages = returns - values

            states_list.append(xb.detach().cpu())
            actions_list.append(actions.detach().cpu())
            old_log_probs_list.append(old_log_probs.detach().cpu())
            returns_list.append(returns.detach().cpu())
            advantages_list.append(advantages.detach().cpu())
            labels_list.append(yb.detach().cpu())

    states = torch.cat(states_list, dim=0)
    actions = torch.cat(actions_list, dim=0)
    old_log_probs = torch.cat(old_log_probs_list, dim=0)
    returns = torch.cat(returns_list, dim=0)
    advantages = torch.cat(advantages_list, dim=0)
    labels = torch.cat(labels_list, dim=0)

    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    return states, actions, old_log_probs, returns, advantages, labels


def ppo_update(model, optimizer, states, actions, old_log_probs, returns, advantages, device):
    model.train()

    n_samples = states.shape[0]
    indices = np.arange(n_samples)
    batch_size = CFG.batch_size

    total_loss_list = []
    policy_loss_list = []
    value_loss_list = []
    entropy_list = []

    for _ in range(CFG.ppo_epochs_per_iter):
        np.random.shuffle(indices)

        for start in range(0, n_samples, batch_size):
            end = start + batch_size
            idx = indices[start:end]

            xb = states[idx].to(device)
            ab = actions[idx].to(device)
            old_logpb = old_log_probs[idx].to(device)
            retb = returns[idx].to(device)
            advb = advantages[idx].to(device)

            logits, values = model(xb)
            dist = torch.distributions.Categorical(logits=logits)
            new_log_probs = dist.log_prob(ab)
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_log_probs - old_logpb)
            surr1 = ratio * advb
            surr2 = torch.clamp(ratio, 1.0 - CFG.clip_epsilon, 1.0 + CFG.clip_epsilon) * advb
            policy_loss = -torch.min(surr1, surr2).mean()

            value_loss = nn.functional.mse_loss(values, retb)
            loss = policy_loss + CFG.value_coef * value_loss - CFG.entropy_coef * entropy

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CFG.max_grad_norm)
            optimizer.step()

            total_loss_list.append(loss.item())
            policy_loss_list.append(policy_loss.item())
            value_loss_list.append(value_loss.item())
            entropy_list.append(entropy.item())

    return {
        "total_loss": float(np.mean(total_loss_list)),
        "policy_loss": float(np.mean(policy_loss_list)),
        "value_loss": float(np.mean(value_loss_list)),
        "entropy": float(np.mean(entropy_list)),
    }


def _savefig(path, dpi=300):
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()


def plot_confusion_matrix_fig(y_true, y_prob, threshold, out_path, title="Confusion Matrix", show_counts=False):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= float(threshold)).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    plt.figure(figsize=(5.2, 4.6))
    if show_counts:
        annot = cm
        fmt = "d"
    else:
        cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-12)
        annot = np.round(cm_norm, 3)
        fmt = ".3f"

    sns.heatmap(
        annot,
        cmap="Blues",
        annot=True,
        fmt=fmt,
        cbar=False,
        xticklabels=["Normal (0)", "Theft (1)"],
        yticklabels=["Normal (0)", "Theft (1)"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"{title}\nthreshold={threshold:.3f}")
    _savefig(out_path)


def plot_roc_curve_fig(y_true, y_prob, out_path, title="ROC Curve"):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, linewidth=2, label=f"ROC-AUC = {auc:.4f}")
    plt.plot([0, 1], [0, 1], "--", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    _savefig(out_path)


def plot_pr_curve_fig(y_true, y_prob, out_path, title="Precision–Recall Curve"):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)

    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)

    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, linewidth=2, label=f"PR-AUC(AP) = {ap:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(title)
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    _savefig(out_path)


def plot_threshold_sweep_curve(sweep_df, out_path, metric="f1", title=None):
    if title is None:
        title = f"Threshold Sweep ({metric.upper()} vs Threshold)"

    plt.figure(figsize=(6.5, 4.8))
    plt.plot(sweep_df["threshold"].values, sweep_df[metric].values, linewidth=2)

    best_idx = int(np.argmax(sweep_df[metric].values))
    best_thr = float(sweep_df.loc[best_idx, "threshold"])
    best_val = float(sweep_df.loc[best_idx, metric])

    plt.scatter([best_thr], [best_val], s=50)
    plt.xlabel("Threshold")
    plt.ylabel(metric.upper())
    plt.title(f"{title}\nBest thr={best_thr:.3f}, {metric}={best_val:.4f}")
    plt.grid(True, alpha=0.3)
    _savefig(out_path)


def plot_training_history_csv(history_df, out_path, x_col, title):
    df = history_df.copy()
    if x_col not in df.columns:
        raise ValueError(f"{x_col} not found in history dataframe columns: {df.columns.tolist()}")

    y_cols = [col for col in df.columns if col != x_col]
    if len(y_cols) == 0:
        return

    plt.figure(figsize=(8.5, 5))
    for col in y_cols:
        if pd.api.types.is_numeric_dtype(df[col]):
            plt.plot(df[x_col].values, df[col].values, label=col, linewidth=1.8)

    plt.xlabel(x_col)
    plt.ylabel("value")
    plt.title(title)
    plt.legend(ncol=2, fontsize=9)
    plt.grid(True, alpha=0.25)
    _savefig(out_path)


def save_all_thesis_plots(cfg, best_thr, train_labels, train_probs, val_labels, val_probs, test_labels, test_probs, sweep_df, warmup_history_df, ppo_history_df):
    out_dir = cfg.output_dir

    plot_confusion_matrix_fig(
        train_labels,
        train_probs,
        best_thr,
        os.path.join(out_dir, "final_confusion_matrix_train.png"),
        title="Confusion Matrix (Train)",
        show_counts=False,
    )
    plot_confusion_matrix_fig(
        val_labels,
        val_probs,
        best_thr,
        os.path.join(out_dir, "final_confusion_matrix_val.png"),
        title="Confusion Matrix (Validation)",
        show_counts=False,
    )
    plot_confusion_matrix_fig(
        test_labels,
        test_probs,
        best_thr,
        os.path.join(out_dir, "final_confusion_matrix_test.png"),
        title="Confusion Matrix (Test)",
        show_counts=False,
    )
    plot_confusion_matrix_fig(
        test_labels,
        test_probs,
        best_thr,
        os.path.join(out_dir, "final_confusion_matrix_test_counts.png"),
        title="Confusion Matrix (Test) - Counts",
        show_counts=True,
    )

    plot_roc_curve_fig(
        test_labels,
        test_probs,
        os.path.join(out_dir, "final_roc_curve_test.png"),
        title="ROC Curve (Test)",
    )
    plot_pr_curve_fig(
        test_labels,
        test_probs,
        os.path.join(out_dir, "final_pr_curve_test.png"),
        title="Precision–Recall Curve (Test)",
    )
    plot_threshold_sweep_curve(
        sweep_df,
        os.path.join(out_dir, "threshold_sweep_val_f1.png"),
        metric="f1",
        title="Validation Threshold Sweep",
    )

    if warmup_history_df is not None and len(warmup_history_df) > 0:
        plot_training_history_csv(
            warmup_history_df,
            os.path.join(out_dir, "warmup_training_progress.png"),
            x_col="epoch",
            title="Warm-up Training Progress",
        )

    if ppo_history_df is not None and len(ppo_history_df) > 0:
        plot_training_history_csv(
            ppo_history_df,
            os.path.join(out_dir, "ppo_training_progress.png"),
            x_col="iteration",
            title="PPO Training Progress",
        )


def main():
    set_seed(CFG.random_seed)
    ensure_dir(CFG.output_dir)

    print_header("STEP 1 - LOAD DATA")
    print("Reading dataset from: {}".format(CFG.data_path))
    df = pd.read_csv(CFG.data_path)
    print("Dataset shape: {}".format(df.shape))

    required_cols = [
        "time_idx",
        "Electricity:Facility [kW](Hourly)",
        "Fans:Electricity [kW](Hourly)",
        "Cooling:Electricity [kW](Hourly)",
        "Heating:Electricity [kW](Hourly)",
        "InteriorLights:Electricity [kW](Hourly)",
        "InteriorEquipment:Electricity [kW](Hourly)",
        "Class",
        "theft",
    ]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError("Missing required columns: {}".format(missing))

    print_header("STEP 2 - BUILD FEATURES / TARGET")
    X_df, y = build_feature_matrix(df)
    print("Feature matrix shape: {}".format(X_df.shape))
    print("Target shape: {}".format(y.shape))
    print("Target distribution:")
    print(y.value_counts(normalize=True).rename("ratio"))

    if CFG.resample_before_split and CFG.target_theft_rate is not None:
        X_df, y = apply_theft_rate_undersampling(X_df, y, CFG)
        print("Target distribution after resampling:")
        print(y.value_counts(normalize=True).rename("ratio"))

    feature_names = list(X_df.columns)

    print_header("STEP 3 - TRAIN/VAL/TEST SPLIT")
    X_temp, X_test, y_temp, y_test = train_test_split(
        X_df,
        y,
        test_size=CFG.test_size,
        random_state=CFG.random_seed,
        stratify=y,
    )

    relative_val_size = CFG.val_size / (1.0 - CFG.test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_val_size,
        random_state=CFG.random_seed,
        stratify=y_temp,
    )

    print("Train shape: {}, {}".format(X_train.shape, y_train.shape))
    print("Val shape:   {}, {}".format(X_val.shape, y_val.shape))
    print("Test shape:  {}, {}".format(X_test.shape, y_test.shape))

    print_header("STEP 4 - NORMALIZATION")
    numeric_like_cols = X_train.columns.tolist()
    scaler = StandardScaler()

    X_train_np = scaler.fit_transform(X_train[numeric_like_cols])
    X_val_np = scaler.transform(X_val[numeric_like_cols])
    X_test_np = scaler.transform(X_test[numeric_like_cols])

    y_train_np = y_train.values.astype(int)
    y_val_np = y_val.values.astype(int)
    y_test_np = y_test.values.astype(int)

    joblib.dump(scaler, os.path.join(CFG.output_dir, "standard_scaler.pkl"))
    print("Normalization done successfully.")

    print_header("STEP 5 - DATALOADERS")
    train_ds = TabularDataset(X_train_np, y_train_np)
    val_ds = TabularDataset(X_val_np, y_val_np)
    test_ds = TabularDataset(X_test_np, y_test_np)

    train_loader = DataLoader(train_ds, batch_size=CFG.batch_size, shuffle=True, num_workers=CFG.num_workers)
    val_loader = DataLoader(val_ds, batch_size=CFG.batch_size, shuffle=False, num_workers=CFG.num_workers)
    test_loader = DataLoader(test_ds, batch_size=CFG.batch_size, shuffle=False, num_workers=CFG.num_workers)

    print_header("STEP 6 - BUILD MODEL")
    input_dim = X_train_np.shape[1]
    model = PPOClassifier(
        input_dim=input_dim,
        hidden_dims=CFG.hidden_dims,
        dropout=CFG.dropout,
    ).to(CFG.device)

    print(model)
    print("Device: {}".format(CFG.device))
    print("Input dim: {}".format(input_dim))

    print_header("STEP 7 - SUPERVISED WARM-UP")
    sup_optimizer = optim.Adam(
        model.parameters(),
        lr=CFG.supervised_lr,
        weight_decay=CFG.weight_decay,
    )

    best_val_f1 = -1
    best_state_path = os.path.join(CFG.output_dir, "best_model_warmup.pt")
    warmup_history = []

    for epoch in range(1, CFG.supervised_epochs + 1):
        train_loss = train_supervised_one_epoch(model, train_loader, sup_optimizer, CFG.device)
        val_metrics, _, _ = evaluate_model(model, val_loader, CFG.device, threshold=0.5)
        test_metrics, _, _ = evaluate_model(model, test_loader, CFG.device, threshold=0.5)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_f1": val_metrics["f1"],
            "val_bacc": val_metrics["balanced_accuracy"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_roc_auc": val_metrics["roc_auc"],
            "val_pr_auc": val_metrics["pr_auc"],
            "test_f1": test_metrics["f1"],
            "test_bacc": test_metrics["balanced_accuracy"],
            "test_roc_auc": test_metrics["roc_auc"],
            "test_pr_auc": test_metrics["pr_auc"],
        }
        warmup_history.append(row)

        print(
            "[Warm-up Epoch {:02d}/{}] train_loss={:.4f} | val_f1={:.4f} | val_bacc={:.4f} | "
            "val_prec={:.4f} | val_rec={:.4f} | val_roc_auc={:.4f} | val_pr_auc={:.4f}".format(
                epoch,
                CFG.supervised_epochs,
                train_loss,
                val_metrics["f1"],
                val_metrics["balanced_accuracy"],
                val_metrics["precision"],
                val_metrics["recall"],
                val_metrics["roc_auc"],
                val_metrics["pr_auc"],
            )
        )

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            torch.save(model.state_dict(), best_state_path)

    pd.DataFrame(warmup_history).to_csv(os.path.join(CFG.output_dir, "warmup_history.csv"), index=False)
    model.load_state_dict(torch.load(best_state_path, map_location=CFG.device))

    print_header("STEP 8 - PPO TRAINING")
    ppo_optimizer = optim.Adam(
        model.parameters(),
        lr=CFG.ppo_lr,
        weight_decay=CFG.weight_decay,
    )

    best_val_f1_ppo = -1
    best_ppo_path = os.path.join(CFG.output_dir, "best_model_ppo.pt")
    ppo_history = []

    for iteration in range(1, CFG.ppo_iterations + 1):
        states, actions, old_log_probs, returns, advantages, labels = collect_rollout(
            model,
            train_loader,
            CFG.device,
        )

        logs = ppo_update(
            model=model,
            optimizer=ppo_optimizer,
            states=states,
            actions=actions,
            old_log_probs=old_log_probs,
            returns=returns,
            advantages=advantages,
            device=CFG.device,
        )

        val_metrics, _, _ = evaluate_model(model, val_loader, CFG.device, threshold=0.5)
        test_metrics, _, _ = evaluate_model(model, test_loader, CFG.device, threshold=0.5)

        row = {
            "iteration": iteration,
            "total_loss": logs["total_loss"],
            "policy_loss": logs["policy_loss"],
            "value_loss": logs["value_loss"],
            "entropy": logs["entropy"],
            "val_f1": val_metrics["f1"],
            "val_bacc": val_metrics["balanced_accuracy"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_roc_auc": val_metrics["roc_auc"],
            "val_pr_auc": val_metrics["pr_auc"],
            "test_f1": test_metrics["f1"],
            "test_bacc": test_metrics["balanced_accuracy"],
            "test_roc_auc": test_metrics["roc_auc"],
            "test_pr_auc": test_metrics["pr_auc"],
        }
        ppo_history.append(row)

        print(
            "[PPO Iter {:02d}/{}] total_loss={:.4f} | policy_loss={:.4f} | value_loss={:.4f} | entropy={:.4f} | "
            "val_f1={:.4f} | val_bacc={:.4f} | val_prec={:.4f} | val_rec={:.4f} | val_roc_auc={:.4f} | val_pr_auc={:.4f}".format(
                iteration,
                CFG.ppo_iterations,
                logs["total_loss"],
                logs["policy_loss"],
                logs["value_loss"],
                logs["entropy"],
                val_metrics["f1"],
                val_metrics["balanced_accuracy"],
                val_metrics["precision"],
                val_metrics["recall"],
                val_metrics["roc_auc"],
                val_metrics["pr_auc"],
            )
        )

        if val_metrics["f1"] > best_val_f1_ppo:
            best_val_f1_ppo = val_metrics["f1"]
            torch.save(model.state_dict(), best_ppo_path)

    pd.DataFrame(ppo_history).to_csv(os.path.join(CFG.output_dir, "ppo_history.csv"), index=False)
    model.load_state_dict(torch.load(best_ppo_path, map_location=CFG.device))

    print_header("STEP 9 - THRESHOLD SWEEP ON VALIDATION")
    _, val_probs, val_labels = evaluate_model(model, val_loader, CFG.device, threshold=0.5)

    best_thr, best_thr_score, sweep_df = find_best_threshold(
        y_true=val_labels,
        y_prob=val_probs,
        metric_name="f1",
        threshold_min=CFG.threshold_min,
        threshold_max=CFG.threshold_max,
        threshold_steps=CFG.threshold_steps,
    )

    sweep_df.to_csv(os.path.join(CFG.output_dir, "threshold_sweep_val.csv"), index=False)

    print("Best threshold based on validation F1: {:.4f}".format(best_thr))
    print("Best validation F1 at selected threshold: {:.4f}".format(best_thr_score))

    print_header("STEP 10 - FINAL EVALUATION")
    train_metrics, train_probs, train_labels = evaluate_model(model, train_loader, CFG.device, threshold=best_thr)
    val_metrics, val_probs, val_labels = evaluate_model(model, val_loader, CFG.device, threshold=best_thr)
    test_metrics, test_probs, test_labels = evaluate_model(model, test_loader, CFG.device, threshold=best_thr)

    print("\n[Train Metrics]")
    for key, value in train_metrics.items():
        print("{}: {}".format(key, value))

    print("\n[Validation Metrics]")
    for key, value in val_metrics.items():
        print("{}: {}".format(key, value))

    print("\n[Test Metrics]")
    for key, value in test_metrics.items():
        print("{}: {}".format(key, value))

    print_header("STEP 11 - SAVE RESULTS")
    torch.save(model.state_dict(), os.path.join(CFG.output_dir, "final_best_ppo_model.pt"))

    feature_info = {
        "feature_names": feature_names,
        "num_features": len(feature_names),
        "config": asdict(CFG),
    }
    with open(os.path.join(CFG.output_dir, "feature_info.json"), "w", encoding="utf-8") as f:
        json.dump(feature_info, f, ensure_ascii=False, indent=2)

    final_results = {
        "best_threshold": best_thr,
        "best_val_f1_at_threshold": best_thr_score,
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "config": asdict(CFG),
    }
    with open(os.path.join(CFG.output_dir, "final_results.json"), "w", encoding="utf-8") as f:
        json.dump(final_results, f, ensure_ascii=False, indent=2)

    print("All outputs saved to: {}".format(CFG.output_dir))
    print_header("STEP 12 - SAVE THESIS PLOTS")

    warmup_df = pd.DataFrame(warmup_history) if len(warmup_history) > 0 else None
    ppo_df = pd.DataFrame(ppo_history) if len(ppo_history) > 0 else None

    save_all_thesis_plots(
        cfg=CFG,
        best_thr=best_thr,
        train_labels=train_labels,
        train_probs=train_probs,
        val_labels=val_labels,
        val_probs=val_probs,
        test_labels=test_labels,
        test_probs=test_probs,
        sweep_df=sweep_df,
        warmup_history_df=warmup_df,
        ppo_history_df=ppo_df,
    )

    print("Plots saved to: {}".format(CFG.output_dir))
    print("\nDONE.")


if __name__ == "__main__":
    main()

