import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    classification_report
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


# =========================================================
# CONFIG
# =========================================================

MODE = "soft"   # "soft" oppure "exact"

SHORT_RAW = "dataset_atlas_short_hg19_clean.parquet"
LONG_RAW = "dataset_atlas_long_hg19_clean.parquet"

N_ANCHOR_TEST_SEQ = 20
ANCHOR_SAMPLE_SIZE = 3000

# ricerca ancore
INIT_WINDOW = 50
STEP = 10
MIN_ANCHOR_LEN = 100

# training globale
TEST_SIZE = 0.2
RANDOM_STATE = 42

# se True usa threshold = mean_pos
# se False usa range [mean_pos - std_pos, mean_pos + std_pos]
ANCHOR_USE_THRESHOLD = True

# evita training assurdi su dataset troppo piccoli
MIN_ANCHORS_FOR_TRAINING = 50


# =========================================================
# FEATURE FUNCTIONS
# =========================================================

def gc_content(seq: str) -> float:
    return (seq.count("G") + seq.count("C")) / len(seq) if seq else 0.0


def shannon_entropy(seq: str) -> float:
    if not seq or len(seq) < 2:
        return 0.0
    counts = Counter(seq)
    probs = [c / len(seq) for c in counts.values()]
    return -sum(p * math.log2(p) for p in probs if p > 0)


def gc_skew(seq: str) -> float:
    g, c = seq.count("G"), seq.count("C")
    return (g - c) / (g + c) if (g + c) > 0 else 0.0


def homopolymers(seq: str, k: int = 4) -> float:
    if not seq:
        return 0.0
    count = sum(seq.count(base * k) for base in ["A", "C", "G", "T"])
    return count / len(seq)


def circular_propensity_exact(seq: str, min_k: int = 4, max_k: int = 12) -> float:
    """
    Match esatto tra prefisso e suffisso.
    """
    if not seq:
        return 0.0

    L = len(seq)
    if L < 2 * min_k:
        return 0.0

    upper_k = min(max_k, L // 2)

    max_match = 0
    for k in range(upper_k, min_k - 1, -1):
        if seq[:k] == seq[-k:]:
            max_match = k
            break

    if max_match == 0:
        return 0.0

    return (max_match - min_k + 1) / (max_k - min_k + 1)


def circular_propensity_soft(seq: str, min_k: int = 4, max_k: int = 12) -> float:
    """
    Similarità parziale testa-coda.
    """
    if not seq:
        return 0.0

    L = len(seq)
    if L < 2 * min_k:
        return 0.0

    upper_k = min(max_k, L // 2)
    best_score = 0.0

    for k in range(min_k, upper_k + 1):
        head = seq[:k]
        tail = seq[-k:]
        matches = sum(1 for a, b in zip(head, tail) if a == b)
        score = matches / k
        if score > best_score:
            best_score = score

    return best_score


def get_circular_propensity_fn(mode: str):
    if mode == "exact":
        return circular_propensity_exact
    elif mode == "soft":
        return circular_propensity_soft
    else:
        raise ValueError("MODE deve essere 'soft' oppure 'exact'")


CIRC_FN = get_circular_propensity_fn(MODE)


def extract_all_features(seq: str):
    return [
        gc_content(seq),
        shannon_entropy(seq),
        CIRC_FN(seq),
        gc_skew(seq),
        homopolymers(seq)
    ]


FEATURE_NAMES = [
    "gc_content",
    "entropy",
    "circular_propensity",
    "gc_skew",
    "homopolymers"
]


# =========================================================
# NAMING
# =========================================================

SUFFIX = f"{MODE}_circ_prop"

SHORT_FEATURES = f"dataset_short_with_{SUFFIX}.parquet"
LONG_FEATURES = f"dataset_long_with_{SUFFIX}.parquet"
SHORT_MODEL = f"xgb_model_short_{SUFFIX}.json"
LONG_MODEL = f"xgb_model_long_{SUFFIX}.json"


# =========================================================
# FEATURE EXTRACTION
# =========================================================

def extract_features(input_file: str, output_file: str):
    print(f"\nCaricamento {input_file}...")
    df = pd.read_parquet(input_file)

    df = df[df["sequence"].notna()].copy()
    df = df[df["sequence"].str.len() > 10].copy()

    print("Estrazione feature...")

    df["entropy"] = df["sequence"].apply(shannon_entropy)
    df["gc_content"] = df["sequence"].apply(gc_content)
    df["gc_skew"] = df["sequence"].apply(gc_skew)
    df["homopolymers"] = df["sequence"].apply(lambda x: homopolymers(x, k=4))
    df["circular_propensity"] = df["sequence"].apply(CIRC_FN)

    print("\nStatistiche per label:")
    report = df.groupby("label")[FEATURE_NAMES].mean()
    print(report)

    df.to_parquet(output_file, index=False)
    print(f"\nDataset salvato: {output_file}")


# =========================================================
# GLOBAL TRAINING
# =========================================================

def train_xgb(dataset_file: str, model_output: str, dataset_name: str):
    print("\n" + "=" * 30)
    print(f"Dataset: {dataset_name}")
    print("=" * 30)

    df = pd.read_parquet(dataset_file)

    X = df[FEATURE_NAMES]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("Train samples:", len(X_train))
    print("Test samples:", len(X_test))

    model = XGBClassifier(
        n_estimators=150,
        learning_rate=0.1,
        max_depth=5,
        subsample=0.8,
        eval_metric="logloss",
        random_state=42
    )

    print("\nAllenamento modello XGBoost...")
    model.fit(X_train, y_train)
    model.save_model(model_output)
    print(f"MODELLO SALVATO: {model_output}")

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    f1 = f1_score(y_test, y_pred)

    print("\n--- RISULTATI ---")
    print(f"Accuracy: {acc:.4f}")
    print(f"ROC-AUC:  {auc:.4f}")
    print(f"F1-score: {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    importance = pd.Series(model.feature_importances_, index=FEATURE_NAMES).sort_values(ascending=False)
    print("\nFeature Importance:")
    print(importance)

    return model, importance


# =========================================================
# STATS SHORT FOR CIRC PROP
# =========================================================

def compute_circprop_stats_from_short(short_file: str):
    print(f"\nCaricamento dataset SHORT: {short_file}")
    df = pd.read_parquet(short_file)

    df = df[df["sequence"].notna()].copy()
    df = df[df["sequence"].str.len() > 10].copy()

    df["circular_propensity"] = df["sequence"].apply(CIRC_FN)

    stats = {}
    for label in [0, 1]:
        subset = df[df["label"] == label]["circular_propensity"]
        prefix = "neg" if label == 0 else "pos"

        stats[f"min_{prefix}"] = subset.min()
        stats[f"mean_{prefix}"] = subset.mean()
        stats[f"max_{prefix}"] = subset.max()
        stats[f"std_{prefix}"] = subset.std()
        stats[f"q1_{prefix}"] = subset.quantile(0.25)
        stats[f"q3_{prefix}"] = subset.quantile(0.75)
        stats[f"p10_{prefix}"] = subset.quantile(0.10)
        stats[f"p90_{prefix}"] = subset.quantile(0.90)

    print("\n--- STATISTICHE CIRCULAR_PROPENSITY SHORT ---")
    for k, v in stats.items():
        print(f"{k}: {v:.6f}")

    return stats


# =========================================================
# ANCHOR SEARCH
# =========================================================

def find_biological_anchors_with_coords_circprop(
    long_sequence: str,
    use_threshold: bool,
    thresh_circ: float = None,
    circ_min: float = None,
    circ_max: float = None,
    init_window: int = 50,
    step: int = 10,
    min_anchor_len: int = 100
):
    anchors_info = []
    seq_len = len(long_sequence)

    i = 0
    while i + init_window <= seq_len:
        current_start = i
        current_end = i + init_window

        base_seq = long_sequence[current_start:current_end]
        base_circ = CIRC_FN(base_seq)

        if use_threshold:
            cond = base_circ >= thresh_circ
        else:
            cond = circ_min <= base_circ <= circ_max

        if cond:
            while current_end + step <= seq_len:
                test_end = current_end + step
                test_seq = long_sequence[current_start:test_end]
                test_circ = CIRC_FN(test_seq)

                if use_threshold:
                    test_cond = test_circ >= thresh_circ
                else:
                    test_cond = circ_min <= test_circ <= circ_max

                if test_cond:
                    current_end = test_end
                else:
                    break

            anchor_seq = long_sequence[current_start:current_end]
            if len(anchor_seq) >= min_anchor_len:
                anchors_info.append({
                    "seq": anchor_seq,
                    "start": current_start,
                    "end": current_end,
                    "length": len(anchor_seq),
                    "circular_propensity": CIRC_FN(anchor_seq),
                    "gc_content": gc_content(anchor_seq),
                    "gc_skew": gc_skew(anchor_seq)
                })

            i = current_end
        else:
            i += step

    return anchors_info


def qualitative_anchor_search(model_file: str, long_file: str, stats: dict):
    print("\n--- QUALITATIVE ANCHOR SEARCH ---")

    model = XGBClassifier()
    model.load_model(model_file)

    df = pd.read_parquet(long_file)

    circ_min = stats["mean_pos"] - stats["std_pos"]
    circ_max = stats["mean_pos"] + stats["std_pos"]
    circ_min = max(0.0, circ_min)
    circ_max = min(1.0, circ_max)
    t_circ = stats["mean_pos"]

    print(f"MODE: {MODE}")
    print(f"CIRC_MEAN_POS = {stats['mean_pos']:.6f}")
    print(f"CIRC_MEAN_NEG = {stats['mean_neg']:.6f}")
    print(f"CIRC_MIN = {circ_min:.6f}")
    print(f"CIRC_MAX = {circ_max:.6f}")
    print(f"T_CIRC = {t_circ:.6f}")

    total_anchors = 0

    for idx, row in df.head(N_ANCHOR_TEST_SEQ).iterrows():
        seq = row["sequence"]
        label = row["label"]

        anchors_data = find_biological_anchors_with_coords_circprop(
            long_sequence=seq,
            use_threshold=ANCHOR_USE_THRESHOLD,
            thresh_circ=t_circ,
            circ_min=circ_min,
            circ_max=circ_max,
            init_window=INIT_WINDOW,
            step=STEP,
            min_anchor_len=MIN_ANCHOR_LEN
        )

        print(f"\nSequenza {idx} (Reale: {'eccDNA' if label == 1 else 'Lineare'})")

        if not anchors_data:
            print("  Nessuna ancora trovata")
            continue

        print(f"  Ancore trovate: {len(anchors_data)}")
        total_anchors += len(anchors_data)

        for a in anchors_data:
            feats = extract_all_features(a["seq"])
            prob = model.predict_proba([feats])[0][1]
            print(
                f"  > Posizione [{a['start']}:{a['end']}] | "
                f"Lunghezza: {a['length']} bp | "
                f"CircProp: {a['circular_propensity']:.4f} | "
                f"GC: {a['gc_content']:.4f} | "
                f"GC_skew: {a['gc_skew']:.4f} | "
                f"Prob eccDNA: {prob:.4f}"
            )

    print(f"\nTotale ancore trovate nelle prime {N_ANCHOR_TEST_SEQ} sequenze: {total_anchors}")


# =========================================================
# ANCHOR TRAINING
# =========================================================

def build_anchor_dataset(df, stats: dict, sample_size: int):
    X_anchors = []
    y_anchors = []

    df_sample = df.sample(min(sample_size, len(df)), random_state=42)
    print(f"\nEstrazione ancore da {len(df_sample)} sequenze...")

    circ_min = stats["mean_pos"] - stats["std_pos"]
    circ_max = stats["mean_pos"] + stats["std_pos"]
    circ_min = max(0.0, circ_min)
    circ_max = min(1.0, circ_max)
    t_circ = stats["mean_pos"]

    for _, row in df_sample.iterrows():
        seq = row["sequence"]
        label = row["label"]

        anchors = find_biological_anchors_with_coords_circprop(
            long_sequence=seq,
            use_threshold=ANCHOR_USE_THRESHOLD,
            thresh_circ=t_circ,
            circ_min=circ_min,
            circ_max=circ_max,
            init_window=INIT_WINDOW,
            step=STEP,
            min_anchor_len=MIN_ANCHOR_LEN
        )

        for a in anchors:
            X_anchors.append(extract_all_features(a["seq"]))
            y_anchors.append(label)

    return np.array(X_anchors), np.array(y_anchors)


def compare_models(X_train, X_test, y_train, y_test):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "XGBoost": XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            eval_metric="logloss",
            random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ),
        "SVM": SVC(
            probability=True,
            kernel="rbf"
        ),
        "Neural Network": MLPClassifier(
            hidden_layer_sizes=(16, 8),
            max_iter=500,
            random_state=42
        )
    }

    rows = []

    for name, model in models.items():
        print(f"Addestramento {name}...")
        X_tr = X_train_scaled if name in ["SVM", "Neural Network"] else X_train
        X_te = X_test_scaled if name in ["SVM", "Neural Network"] else X_test

        model.fit(X_tr, y_train)
        y_pred = model.predict(X_te)
        y_prob = model.predict_proba(X_te)[:, 1]

        rows.append({
            "Modello": name,
            "AUC": round(roc_auc_score(y_test, y_prob), 4),
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "F1-Score": round(f1_score(y_test, y_pred, zero_division=0), 4),
            "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4)
        })

    res = pd.DataFrame(rows).sort_values("AUC", ascending=False)
    print("\n--- RISULTATI COMPARATIVI ---")
    print(res.to_string(index=False))
    return res


def anchor_training(long_file: str, stats: dict):
    print("\n--- ANCHOR TRAINING ---")
    df_long = pd.read_parquet(long_file)

    X, y = build_anchor_dataset(df_long, stats, ANCHOR_SAMPLE_SIZE)
    print(f"Dataset creato: {len(X)} ancore trovate.")

    if len(X) < MIN_ANCHORS_FOR_TRAINING:
        print(
            f"Troppo poche ancore per un training affidabile "
            f"(< {MIN_ANCHORS_FOR_TRAINING}). Esperimento saltato."
        )
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    compare_models(X_train, X_test, y_train, y_test)


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":
    print(f"=== TEST CIRCULAR PROPENSITY MODE: {MODE.upper()} ===")

    # 1. Feature extraction
    extract_features(SHORT_RAW, SHORT_FEATURES)
    extract_features(LONG_RAW, LONG_FEATURES)

    # 2. Global XGBoost
    train_xgb(SHORT_FEATURES, SHORT_MODEL, "SHORT")
    train_xgb(LONG_FEATURES, LONG_MODEL, "LONG")

    # 3. Stats on short
    stats = compute_circprop_stats_from_short(SHORT_RAW)

    # 4. Qualitative anchor search
    qualitative_anchor_search(SHORT_MODEL, LONG_RAW, stats)

    # 5. Anchor training
    anchor_training(LONG_RAW, stats)