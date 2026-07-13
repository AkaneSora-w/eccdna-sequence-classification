"""
33_soft_circ_anchor_benchmark_30_features_grouped.py

Ultimo esperimento:
- seleziona ancore Long usando circular_propensity_soft con k=4-12;
- rappresenta ogni ancora con 30 feature:
    5 feature biofisiche + 5 Mutual Information + 20 Resolved Mutual Information;
- addestra modelli classici con validazione grouped per sequenza madre.

Differenza rispetto agli script precedenti:
- 27_gc_anchor_benchmark_30_features_grouped.py:
    usa 30 feature, ma le ancore sono GC-based.
- 32_compare_soft_circ_anchor_windows.py:
    usa ancore circular propensity soft, ma solo 5 feature.
- Questo script:
    usa ancore circular propensity soft + 30 feature MI/rMI.
"""

import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler


# =========================================================
# CONFIG
# =========================================================

SHORT_RAW = "dataset_atlas_short_hg19_clean.parquet"
LONG_RAW = "dataset_atlas_long_hg19_clean.parquet"

RANDOM_STATE = 42
ANCHOR_SAMPLE_SIZE = 3000

# Circular propensity soft: range migliore emerso sulle sequenze complete.
CIRC_MIN_K = 4
CIRC_MAX_K = 12

# MI/rMI
TAUS = [1, 2, 3, 4, 5]

# Criterio di selezione delle ancore:
# - mean_pos: usa T_CIRC = media dei positivi SHORT.
# - mean_std_range: usa [mean_pos - std_pos, mean_pos + std_pos].
ANCHOR_SELECTION_MODE = "mean_pos"

# Validazione:
# - grouped: split per sequenza madre, più rigoroso.
# - random: split casuale sulle ancore, meno rigoroso.
VALIDATION_MODE = "grouped"

TEST_SIZE = 0.20
MIN_ANCHORS_FOR_TRAINING = 50

SAVE_CSV = True
SAVE_ANCHOR_DATASETS = False

SUMMARY_CSV = "soft_circ_anchor_30_features_summary.csv"
DETAIL_CSV = "soft_circ_anchor_30_features_model_results.csv"

# Configurazioni consigliate per questo esperimento finale.
# best_25_5_100 = migliore trovata con 5 feature.
# baseline_50_10_100 = baseline dello script 24/32.
#
# Nota: aggiungere configurazioni molto piccole può essere molto costoso,
# perché genera decine di migliaia di ancore e il calcolo MI/rMI su ogni ancora è lento.
# ANCHOR_CONFIGS = [
#     {"name": "best_25_5_100", "init_window": 25, "step": 5, "min_anchor_len": 100},
#     {"name": "baseline_50_10_100", "init_window": 50, "step": 10, "min_anchor_len": 100},
# ]

# Per rieseguire anche configurazioni intermedie, puoi sostituire ANCHOR_CONFIGS con:
ANCHOR_CONFIGS = [
    {"name": "mid_20_5_100", "init_window": 20, "step": 5, "min_anchor_len": 100},
    {"name": "best_25_5_100", "init_window": 25, "step": 5, "min_anchor_len": 100},
    {"name": "mid_30_5_100", "init_window": 30, "step": 5, "min_anchor_len": 100},
    {"name": "baseline_50_10_100", "init_window": 50, "step": 10, "min_anchor_len": 100},
]


# =========================================================
# FEATURE LIST
# =========================================================

BASE_FEATURES = [
    "gc_content",
    "entropy",
    "circular_propensity",
    "gc_skew",
    "homopolymers",
]

MI_FEATURES = [f"mi_tau{tau}" for tau in TAUS]

RMI_FEATURES = [
    f"rmi_{base}_tau{tau}"
    for tau in TAUS
    for base in "ACGT"
]

FEATURE_NAMES = BASE_FEATURES + MI_FEATURES + RMI_FEATURES


# =========================================================
# UTILS
# =========================================================

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)


def clean_sequence(seq: str) -> str:
    if not isinstance(seq, str):
        return ""
    return seq.upper()


def gc_content(seq: str) -> float:
    seq = clean_sequence(seq)
    return (seq.count("G") + seq.count("C")) / len(seq) if seq else 0.0


def shannon_entropy(seq: str) -> float:
    seq = clean_sequence(seq)
    if not seq or len(seq) < 2:
        return 0.0

    counts = Counter(seq)
    probs = [c / len(seq) for c in counts.values()]
    return -sum(p * math.log2(p) for p in probs if p > 0)


def gc_skew(seq: str) -> float:
    seq = clean_sequence(seq)
    g = seq.count("G")
    c = seq.count("C")
    return (g - c) / (g + c) if (g + c) > 0 else 0.0


def homopolymers(seq: str, k: int = 4) -> float:
    seq = clean_sequence(seq)
    if not seq:
        return 0.0

    count = sum(seq.count(base * k) for base in ["A", "C", "G", "T"])
    return count / len(seq)


def circular_propensity_soft(seq: str, min_k: int = CIRC_MIN_K, max_k: int = CIRC_MAX_K) -> float:
    """
    Circular propensity soft:
    confronta prefisso e suffisso della sequenza per k in [min_k, max_k].
    Per ogni k calcola la frazione di basi uguali e restituisce il massimo score.
    """
    seq = clean_sequence(seq)
    if not seq:
        return 0.0

    length = len(seq)
    if length < 2 * min_k:
        return 0.0

    upper_k = min(max_k, length // 2)
    best_score = 0.0

    for k in range(min_k, upper_k + 1):
        head = seq[:k]
        tail = seq[-k:]
        matches = sum(1 for a, b in zip(head, tail) if a == b)
        score = matches / k
        if score > best_score:
            best_score = score

    return best_score


# =========================================================
# MI / RMI
# =========================================================

def safe_log2(x: float) -> float:
    return math.log2(x) if x > 0 else 0.0


def pairs_xy(seq: str, tau: int, drop_non_acgt: bool = True):
    seq = clean_sequence(seq)
    pairs = []

    for i in range(len(seq) - tau):
        x = seq[i]
        y = seq[i + tau]

        if drop_non_acgt and (x not in "ACGT" or y not in "ACGT"):
            continue

        pairs.append((x, y))

    return pairs


def mutual_information(seq: str, tau: int, alpha: float = 0.5, mm_correction: bool = True) -> float:
    """
    Mutual Information tra nucleotide in posizione i e nucleotide in posizione i+tau.
    Usa add-alpha smoothing e, opzionalmente, correzione Miller-Madow.
    """
    pairs = pairs_xy(seq, tau=tau)
    n = len(pairs)

    if n == 0:
        return 0.0

    bases = "ACGT"
    pair_counts = Counter(pairs)
    x_counts = Counter(x for x, _ in pairs)
    y_counts = Counter(y for _, y in pairs)

    n_xy = n + alpha * 16
    n_x = n + alpha * 4
    n_y = n + alpha * 4

    mi = 0.0

    for x in bases:
        for y in bases:
            p_xy = (pair_counts.get((x, y), 0) + alpha) / n_xy
            p_x = (x_counts.get(x, 0) + alpha) / n_x
            p_y = (y_counts.get(y, 0) + alpha) / n_y

            mi += p_xy * safe_log2(p_xy / (p_x * p_y))

    if mm_correction:
        bias = ((4 - 1) * (4 - 1)) / (2 * n * math.log(2))
        mi -= bias

    return max(0.0, mi)


def resolved_mutual_information(seq: str, tau: int, alpha: float = 0.5) -> dict:
    """
    Resolved Mutual Information:
    scompone il contributo MI rispetto alla base iniziale A/C/G/T.
    Restituisce un dizionario con chiavi A, C, G, T.
    """
    pairs = pairs_xy(seq, tau=tau)
    n = len(pairs)

    out = {base: 0.0 for base in "ACGT"}
    if n == 0:
        return out

    bases = "ACGT"
    pair_counts = Counter(pairs)
    x_counts = Counter(x for x, _ in pairs)
    y_counts = Counter(y for _, y in pairs)

    n_xy = n + alpha * 16
    n_x = n + alpha * 4
    n_y = n + alpha * 4

    for x in bases:
        for y in bases:
            p_xy = (pair_counts.get((x, y), 0) + alpha) / n_xy
            p_x = (x_counts.get(x, 0) + alpha) / n_x
            p_y = (y_counts.get(y, 0) + alpha) / n_y

            out[x] += p_xy * safe_log2(p_xy / (p_x * p_y))

    return out


def extract_all_features_30(seq: str):
    """
    Estrae il vettore a 30 dimensioni:
    5 biofisiche + 5 MI + 20 rMI.
    """
    seq = clean_sequence(seq)

    feats = [
        gc_content(seq),
        shannon_entropy(seq),
        circular_propensity_soft(seq),
        gc_skew(seq),
        homopolymers(seq),
    ]

    for tau in TAUS:
        feats.append(mutual_information(seq, tau=tau))

    for tau in TAUS:
        rmi = resolved_mutual_information(seq, tau=tau)
        for base in "ACGT":
            feats.append(rmi[base])

    return feats


# =========================================================
# THRESHOLD FROM SHORT
# =========================================================

def compute_soft_circ_stats_from_short(short_file: str):
    print(f"\nCaricamento dataset SHORT: {short_file}")

    if not Path(short_file).exists():
        raise FileNotFoundError(f"File non trovato: {short_file}")

    df = pd.read_parquet(short_file)
    df = df[df["sequence"].notna()].copy()
    df["sequence"] = df["sequence"].apply(clean_sequence)
    df = df[df["sequence"].str.len() > 10].copy()

    df["circular_propensity"] = df["sequence"].apply(circular_propensity_soft)

    stats = {}
    for label in [0, 1]:
        subset = df[df["label"] == label]["circular_propensity"]
        prefix = "neg" if label == 0 else "pos"

        stats[f"mean_{prefix}"] = subset.mean()
        stats[f"std_{prefix}"] = subset.std()
        stats[f"min_{prefix}"] = subset.min()
        stats[f"max_{prefix}"] = subset.max()
        stats[f"p10_{prefix}"] = subset.quantile(0.10)
        stats[f"p90_{prefix}"] = subset.quantile(0.90)

    print("\n--- STATISTICHE CIRCULAR_PROPENSITY_SOFT SHORT ---")
    for key, value in stats.items():
        print(f"{key}: {value:.6f}")

    return stats


def get_anchor_selection(stats: dict):
    if ANCHOR_SELECTION_MODE == "mean_pos":
        return {"mode": "threshold", "threshold": float(stats["mean_pos"])}

    if ANCHOR_SELECTION_MODE == "mean_std_range":
        circ_min = max(0.0, float(stats["mean_pos"] - stats["std_pos"]))
        circ_max = min(1.0, float(stats["mean_pos"] + stats["std_pos"]))
        return {"mode": "range", "circ_min": circ_min, "circ_max": circ_max}

    raise ValueError(f"ANCHOR_SELECTION_MODE non supportato: {ANCHOR_SELECTION_MODE}")


def anchor_condition(value: float, selection: dict) -> bool:
    if selection["mode"] == "threshold":
        return value >= selection["threshold"]

    if selection["mode"] == "range":
        return selection["circ_min"] <= value <= selection["circ_max"]

    raise ValueError(f"Modalità non supportata: {selection['mode']}")


# =========================================================
# ANCHOR SEARCH
# =========================================================

def find_soft_circ_anchors_with_coords(
    long_sequence: str,
    selection: dict,
    init_window: int,
    step: int,
    min_anchor_len: int,
):
    anchors_info = []

    seq = clean_sequence(long_sequence)
    if not seq:
        return anchors_info

    seq_len = len(seq)
    i = 0

    while i + init_window <= seq_len:
        current_start = i
        current_end = i + init_window

        base_seq = seq[current_start:current_end]
        base_circ = circular_propensity_soft(base_seq)

        if anchor_condition(base_circ, selection):
            while current_end + step <= seq_len:
                test_end = current_end + step
                test_seq = seq[current_start:test_end]
                test_circ = circular_propensity_soft(test_seq)

                if anchor_condition(test_circ, selection):
                    current_end = test_end
                else:
                    break

            anchor_seq = seq[current_start:current_end]

            if len(anchor_seq) >= min_anchor_len:
                anchors_info.append({
                    "seq": anchor_seq,
                    "start": current_start,
                    "end": current_end,
                    "length": len(anchor_seq),
                    "circular_propensity": circular_propensity_soft(anchor_seq),
                })

            i = current_end
        else:
            i += step

    return anchors_info


def build_anchor_dataset(df_long: pd.DataFrame, selection: dict, config: dict):
    rows = []

    df = df_long[df_long["sequence"].notna()].copy()
    df["sequence"] = df["sequence"].apply(clean_sequence)
    df = df[df["sequence"].str.len() > 10].copy()

    sample_n = min(ANCHOR_SAMPLE_SIZE, len(df))
    df_sample = df.sample(sample_n, random_state=RANDOM_STATE)

    print(
        f"\nEstrazione ancore da {sample_n} sequenze | "
        f"config={config['name']} | "
        f"init_window={config['init_window']} | "
        f"step={config['step']} | "
        f"min_anchor_len={config['min_anchor_len']}"
    )

    for parent_seq_id, (_, row) in enumerate(df_sample.iterrows()):
        seq = row["sequence"]
        label = int(row["label"])

        anchors = find_soft_circ_anchors_with_coords(
            long_sequence=seq,
            selection=selection,
            init_window=config["init_window"],
            step=config["step"],
            min_anchor_len=config["min_anchor_len"],
        )

        for a in anchors:
            feat_vector = extract_all_features_30(a["seq"])

            row_dict = {
                "config": config["name"],
                "parent_seq_id": parent_seq_id,
                "label": label,
                "anchor_start": a["start"],
                "anchor_end": a["end"],
                "anchor_length": a["length"],
                "anchor_soft_circ": a["circular_propensity"],
            }

            for fname, fval in zip(FEATURE_NAMES, feat_vector):
                row_dict[fname] = fval

            rows.append(row_dict)

    anchor_df = pd.DataFrame(rows)

    if SAVE_ANCHOR_DATASETS and not anchor_df.empty:
        safe_name = config["name"].replace("/", "_")
        out_file = f"soft_circ_anchor_30_features_{safe_name}.parquet"
        anchor_df.to_parquet(out_file, index=False)
        print(f"Dataset ancore salvato in: {out_file}")

    return anchor_df


# =========================================================
# SPLIT AND MODELS
# =========================================================

def make_train_test_split(anchor_df: pd.DataFrame):
    X = anchor_df[FEATURE_NAMES].values
    y = anchor_df["label"].values.astype(int)

    if VALIDATION_MODE == "random":
        return train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y,
        )

    if VALIDATION_MODE == "grouped":
        groups = anchor_df["parent_seq_id"].values
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        train_idx, test_idx = next(sgkf.split(X, y, groups))

        train_groups = groups[train_idx]
        test_groups = groups[test_idx]
        overlap = len(set(train_groups).intersection(set(test_groups)))

        print("\n--- CHECK SPLIT PER SEQUENZA MADRE ---")
        print(f"Train anchors: {len(train_idx)}")
        print(f"Test anchors : {len(test_idx)}")
        print(f"Train seq_id : {len(np.unique(train_groups))}")
        print(f"Test seq_id  : {len(np.unique(test_groups))}")
        print(f"Overlap gruppi train/test: {overlap}")

        return X[train_idx], X[test_idx], y[train_idx], y[test_idx]

    raise ValueError(f"VALIDATION_MODE non supportato: {VALIDATION_MODE}")


def compare_models(X_train, X_test, y_train, y_test):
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
        "MLP": MLPClassifier(hidden_layer_sizes=(50, 20), max_iter=500, random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM": SVC(probability=True, kernel="rbf", random_state=RANDOM_STATE),
    }

    rows = []

    for name, model in models.items():
        print(f"Addestramento {name}...")

        use_scaled = name in ["Logistic Regression", "MLP", "KNN", "SVM"]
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
        })

    return pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False)


# =========================================================
# RUN
# =========================================================

def run_config(df_long: pd.DataFrame, selection: dict, config: dict):
    anchor_df = build_anchor_dataset(df_long, selection, config)

    if anchor_df.empty:
        print("Nessuna ancora trovata per questa configurazione.")
        return None, None

    n_anchors = len(anchor_df)
    n_parent = anchor_df["parent_seq_id"].nunique()
    label_counts = anchor_df["label"].value_counts().to_dict()
    mean_len = anchor_df["anchor_length"].mean()
    mean_circ = anchor_df["anchor_soft_circ"].mean()

    print("\n--- DATASET ANCORE ---")
    print(f"Config: {config['name']}")
    print(f"Totale ancore: {n_anchors}")
    print(f"Sequenze madri con almeno un'ancora: {n_parent}")
    print(f"Distribuzione label ancore: {label_counts}")
    print(f"Lunghezza media ancora: {mean_len:.2f}")
    print(f"Soft circular propensity media ancora: {mean_circ:.4f}")
    print(f"Numero feature per ancora: {len(FEATURE_NAMES)}")

    if n_anchors < MIN_ANCHORS_FOR_TRAINING or anchor_df["label"].nunique() < 2:
        print("Training saltato: ancore insufficienti o una sola classe.")
        return anchor_df, None

    X_train, X_test, y_train, y_test = make_train_test_split(anchor_df)

    print("\nInizio addestramento comparativo...")
    results = compare_models(X_train, X_test, y_train, y_test)

    results.insert(0, "config", config["name"])
    results.insert(1, "init_window", config["init_window"])
    results.insert(2, "step", config["step"])
    results.insert(3, "min_anchor_len", config["min_anchor_len"])
    results.insert(4, "n_anchors", n_anchors)
    results.insert(5, "n_parent_sequences", n_parent)
    results.insert(6, "mean_anchor_len", round(mean_len, 2))
    results.insert(7, "mean_anchor_soft_circ", round(mean_circ, 4))
    results.insert(8, "n_features", len(FEATURE_NAMES))
    results.insert(9, "validation", VALIDATION_MODE)

    print("\n--- RISULTATI COMPARATIVI ---")
    print(results.to_string(index=False))

    return anchor_df, results


if __name__ == "__main__":
    set_seed(RANDOM_STATE)

    print("=== ANCORE CIRCULAR PROPENSITY SOFT + 30 FEATURE MI/RMI ===")
    print(f"Circular propensity soft k-range: {CIRC_MIN_K}-{CIRC_MAX_K}")
    print(f"Anchor selection mode: {ANCHOR_SELECTION_MODE}")
    print(f"Validation mode: {VALIDATION_MODE}")
    print(f"Numero feature: {len(FEATURE_NAMES)}")

    stats = compute_soft_circ_stats_from_short(SHORT_RAW)
    selection = get_anchor_selection(stats)

    print("\n--- CRITERIO DI SELEZIONE ANCORE ---")
    print(selection)

    print(f"\nCaricamento dataset LONG: {LONG_RAW}")
    if not Path(LONG_RAW).exists():
        raise FileNotFoundError(f"File non trovato: {LONG_RAW}")

    df_long = pd.read_parquet(LONG_RAW)

    all_results = []
    all_anchor_summaries = []

    for config in ANCHOR_CONFIGS:
        print("\n" + "=" * 60)
        print(f"CONFIGURAZIONE: {config['name']}")
        print("=" * 60)

        anchor_df, results = run_config(df_long, selection, config)

        if anchor_df is not None and not anchor_df.empty:
            all_anchor_summaries.append({
                "config": config["name"],
                "init_window": config["init_window"],
                "step": config["step"],
                "min_anchor_len": config["min_anchor_len"],
                "n_anchors": len(anchor_df),
                "n_parent_sequences": anchor_df["parent_seq_id"].nunique(),
                "anchors_label_0": int((anchor_df["label"] == 0).sum()),
                "anchors_label_1": int((anchor_df["label"] == 1).sum()),
                "mean_anchor_len": round(anchor_df["anchor_length"].mean(), 2),
                "mean_anchor_soft_circ": round(anchor_df["anchor_soft_circ"].mean(), 4),
                "n_features": len(FEATURE_NAMES),
                "validation": VALIDATION_MODE,
            })

        if results is not None:
            all_results.append(results)

    print("\n" + "=" * 60)
    print("--- RIEPILOGO FINALE CONFIGURAZIONI ---")
    print("=" * 60)

    summary_df = pd.DataFrame(all_anchor_summaries)
    if not summary_df.empty:
        print("\n--- Riepilogo ancore ---")
        print(summary_df.to_string(index=False))

        if SAVE_CSV:
            summary_df.to_csv(SUMMARY_CSV, index=False)
            print(f"\nRiepilogo ancore salvato in: {SUMMARY_CSV}")

    if all_results:
        detail_df = pd.concat(all_results, ignore_index=True)

        best_by_config = (
            detail_df.sort_values("ROC-AUC", ascending=False)
            .groupby("config", as_index=False)
            .first()
            .sort_values("ROC-AUC", ascending=False)
        )

        print("\n--- Miglior modello per configurazione ---")
        cols = [
            "config",
            "init_window",
            "step",
            "min_anchor_len",
            "Modello",
            "Accuracy",
            "Precision",
            "Recall",
            "F1",
            "ROC-AUC",
            "n_anchors",
            "n_parent_sequences",
            "n_features",
            "validation",
        ]
        print(best_by_config[cols].to_string(index=False))

        if SAVE_CSV:
            detail_df.to_csv(DETAIL_CSV, index=False)
            print(f"\nRisultati modelli salvati in: {DETAIL_CSV}")
    else:
        print("Nessun training eseguito.")
