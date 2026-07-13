"""
31_benchmark_30_features_soft_circ_with_pytorch.py

Legge i parquet già creati da 30_extract_30_features_soft_circ.py
e confronta modelli classici + rete PyTorch MLP.

Questo script NON riesegue la feature extraction.
"""

import os
import random

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


# =========================================================
# CONFIG
# =========================================================

RUN_SHORT = True
RUN_LONG = True

# Deve corrispondere al range usato nello script 30.
CIRC_MIN_K = 4
CIRC_MAX_K = 12

SHORT_PARQUET = f"dataset_short_30_features_soft_circ_k{CIRC_MIN_K}_{CIRC_MAX_K}.parquet"
LONG_PARQUET = f"dataset_long_30_features_soft_circ_k{CIRC_MIN_K}_{CIRC_MAX_K}.parquet"

TEST_SIZE = 0.20
RANDOM_STATE = 42

SAVE_RESULTS = True
RESULTS_CSV = f"benchmark_30_features_soft_circ_k{CIRC_MIN_K}_{CIRC_MAX_K}_with_pytorch.csv"

# PyTorch config
PT_HIDDEN_1 = 50
PT_HIDDEN_2 = 20
PT_LR = 0.001
PT_BATCH_SIZE = 256
PT_MAX_EPOCHS = 200
PT_PATIENCE = 15
PT_VAL_SIZE = 0.20


# =========================================================
# FEATURE LIST
# =========================================================

TAUS = [1, 2, 3, 4, 5]

BASE_FEATURES = [
    "entropy",
    "gc_content",
    "gc_skew",
    "homopolymers",
    "circular_propensity",
]

MI_FEATURES = [f"mi_tau{tau}" for tau in TAUS]

RMI_FEATURES = [
    f"rmi_{base}_tau{tau}"
    for tau in TAUS
    for base in "ACGT"
]

ALL_FEATURES = BASE_FEATURES + MI_FEATURES + RMI_FEATURES


# =========================================================
# REPRODUCIBILITY
# =========================================================

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Su GPU rende i risultati più riproducibili, ma può rallentare.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =========================================================
# PYTORCH MODEL
# =========================================================

class TorchMLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, PT_HIDDEN_1),
            nn.ReLU(),
            nn.Linear(PT_HIDDEN_1, PT_HIDDEN_2),
            nn.ReLU(),
            nn.Linear(PT_HIDDEN_2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


def train_pytorch_model(X_train, X_test, y_train, y_test) -> dict:
    set_seed(RANDOM_STATE)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Addestramento PyTorch MLP su device: {device}")

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train,
        y_train,
        test_size=PT_VAL_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )

    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    X_tr_tensor = torch.tensor(X_tr_scaled, dtype=torch.float32)
    y_tr_tensor = torch.tensor(y_tr, dtype=torch.float32)

    X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32).to(device)
    y_val_tensor = torch.tensor(y_val, dtype=torch.float32).to(device)

    X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32).to(device)

    train_dataset = torch.utils.data.TensorDataset(X_tr_tensor, y_tr_tensor)
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=PT_BATCH_SIZE,
        shuffle=True,
    )

    model = TorchMLP(input_dim=X_train.shape[1]).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=PT_LR)

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    patience_counter = 0

    for epoch in range(1, PT_MAX_EPOCHS + 1):
        model.train()

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_tensor)
            val_loss = criterion(val_logits, y_val_tensor).item()

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= PT_PATIENCE:
            print(f"PyTorch early stopping at epoch {epoch} (best epoch: {best_epoch})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        logits = model(X_test_tensor)
        y_prob = torch.sigmoid(logits).cpu().numpy()

    y_pred = (y_prob >= 0.5).astype(int)

    return {
        "Modello": "PyTorch MLP",
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "F1": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4),
        "Extra": f"best_epoch={best_epoch}, best_val_loss={best_val_loss:.6f}",
    }


# =========================================================
# BENCHMARK MODELS
# =========================================================

def benchmark_models(X_train, X_test, y_train, y_test) -> pd.DataFrame:
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
        "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=RANDOM_STATE),
        "XGBoost": XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
        ),
        "MLP (Scikit-Learn)": MLPClassifier(
            hidden_layer_sizes=(50, 20),
            max_iter=500,
            random_state=RANDOM_STATE,
        ),
        "KNN": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
    }

    rows = []

    for name, model in models.items():
        print(f"Addestramento {name}...")

        use_scaled = name in ["Logistic Regression", "MLP (Scikit-Learn)", "KNN"]
        X_tr = X_train_scaled if use_scaled else X_train
        X_te = X_test_scaled if use_scaled else X_test

        model.fit(X_tr, y_train)

        y_pred = model.predict(X_te)
        y_prob = model.predict_proba(X_te)[:, 1]

        rows.append({
            "Modello": name,
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
            "F1": round(f1_score(y_test, y_pred, zero_division=0), 4),
            "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4),
            "Extra": "",
        })

    rows.append(train_pytorch_model(X_train, X_test, y_train, y_test))

    return pd.DataFrame(rows).sort_values(by="ROC-AUC", ascending=False)


# =========================================================
# RUN DATASET
# =========================================================

def run_dataset(parquet_file: str, dataset_name: str) -> pd.DataFrame:
    print("\n" + "=" * 80)
    print(f"DATASET: {dataset_name}")
    print("=" * 80)

    if not os.path.exists(parquet_file):
        raise FileNotFoundError(
            f"File non trovato: {parquet_file}\n"
            "Prima esegui 30_extract_30_features_soft_circ.py "
            "con lo stesso range CIRC_MIN_K/CIRC_MAX_K."
        )

    df = pd.read_parquet(parquet_file)

    missing = [col for col in ALL_FEATURES + ["label"] if col not in df.columns]
    if missing:
        raise ValueError(f"Nel parquet mancano queste colonne: {missing}")

    X = df[ALL_FEATURES].values
    y = df["label"].values.astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print(f"Numero campioni: {len(df)}")
    print(f"Numero feature: {len(ALL_FEATURES)}")
    print(f"Train samples: {len(X_train)}")
    print(f"Test samples : {len(X_test)}")

    results = benchmark_models(X_train, X_test, y_train, y_test)

    print("\n--- RISULTATI COMPARATIVI ---")
    print(results[["Modello", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "Extra"]].to_string(index=False))

    return results


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":
    set_seed(RANDOM_STATE)

    print("=== BENCHMARK 30 FEATURE CON CIRCULAR PROPENSITY SOFT + PYTORCH ===")
    print(f"Circular propensity soft k-range: {CIRC_MIN_K}-{CIRC_MAX_K}")

    all_results = []

    if RUN_SHORT:
        short_results = run_dataset(SHORT_PARQUET, "SHORT")
        short_results.insert(0, "Dataset", "SHORT")
        all_results.append(short_results)

    if RUN_LONG:
        long_results = run_dataset(LONG_PARQUET, "LONG")
        long_results.insert(0, "Dataset", "LONG")
        all_results.append(long_results)

    if SAVE_RESULTS and all_results:
        out = pd.concat(all_results, ignore_index=True)
        out.to_csv(RESULTS_CSV, index=False)
        print(f"\nRisultati salvati in: {RESULTS_CSV}")
