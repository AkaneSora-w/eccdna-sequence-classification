import pandas as pd
import numpy as np
from collections import Counter
import math

from xgboost import XGBClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    balanced_accuracy_score
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


# ============================================================
# 1. FEATURE FUNCTIONS
# ============================================================

def gc_content(seq):
    seq = seq.upper()
    return (seq.count('G') + seq.count('C')) / len(seq) if seq else 0.0


def shannon_entropy(seq):
    seq = seq.upper()
    if not seq or len(seq) < 2:
        return 0.0
    counts = Counter(seq)
    probs = [c / len(seq) for c in counts.values()]
    return -sum(p * math.log2(p) for p in probs if p > 0)


def circular_propensity(seq):
    table = {
        'AA': 0.06, 'AC': 0.23, 'AG': 0.16, 'AT': 0.34,
        'CA': 0.07, 'CC': 0.07, 'CG': 0.48, 'CT': 0.16,
        'GA': 0.20, 'GC': 0.09, 'GG': 0.07, 'GT': 0.23,
        'TA': 0.50, 'TC': 0.20, 'TG': 0.07, 'TT': 0.06
    }
    seq = seq.upper()
    if len(seq) < 2:
        return 0.0
    return np.mean([table.get(seq[i:i+2], 0.0) for i in range(len(seq) - 1)])


def gc_skew(seq):
    seq = seq.upper()
    g, c = seq.count('G'), seq.count('C')
    return (g - c) / (g + c) if (g + c) > 0 else 0.0


def homopolymers(seq, k=4):
    seq = seq.upper()
    if not seq:
        return 0.0
    count = sum(seq.count(base * k) for base in ['A', 'C', 'G', 'T'])
    return count / len(seq)


def extract_all_features(seq):
    return [
        gc_content(seq),
        shannon_entropy(seq),
        circular_propensity(seq),
        gc_skew(seq),
        homopolymers(seq)
    ]


FEATURE_NAMES = [
    "gc_content",
    "shannon_entropy",
    "circular_propensity",
    "gc_skew",
    "homopolymers"
]


# ============================================================
# 2. ADAPTIVE ANCHOR SEARCH
# ============================================================

def find_biological_anchors_with_coords(
    long_sequence,
    thresh_gc,
    init_window=50,
    step=10,
    min_anchor_len=100
):
    anchors_info = []
    long_sequence = long_sequence.upper()
    seq_len = len(long_sequence)

    i = 0
    while i + init_window <= seq_len:
        current_start = i
        current_end = i + init_window
        base_seq = long_sequence[current_start:current_end]

        if gc_content(base_seq) >= thresh_gc:
            while current_end + step <= seq_len:
                test_end = current_end + step
                test_seq = long_sequence[current_start:test_end]

                if gc_content(test_seq) >= thresh_gc:
                    current_end = test_end
                else:
                    break

            anchor_seq = long_sequence[current_start:current_end]

            if len(anchor_seq) >= min_anchor_len:
                anchors_info.append({
                    "seq": anchor_seq,
                    "start": current_start,
                    "end": current_end,
                    "length": len(anchor_seq)
                })

            i = current_end
        else:
            i += step

    return anchors_info


# ============================================================
# 3. BUILD ANCHOR DATASET
# ============================================================

def build_anchor_dataframe(
    df,
    thresh_gc,
    sample_size=3000,
    init_window=50,
    step=10,
    min_anchor_len=100
):
    if sample_size is not None:
        df = df.sample(min(sample_size, len(df)), random_state=42).reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    rows = []

    print(f"Estrazione ancore da {len(df)} sequenze...")

    for seq_id, row in df.iterrows():
        seq = row["sequence"]
        label = row["label"]

        anchors = find_biological_anchors_with_coords(
            seq,
            thresh_gc=thresh_gc,
            init_window=init_window,
            step=step,
            min_anchor_len=min_anchor_len
        )

        for anchor_idx, a in enumerate(anchors):
            feats = extract_all_features(a["seq"])

            row_dict = {
                "seq_id": seq_id,
                "anchor_id": anchor_idx,
                "label": int(label),
                "anchor_len": a["length"]
            }

            for name, value in zip(FEATURE_NAMES, feats):
                row_dict[name] = value

            rows.append(row_dict)

    return pd.DataFrame(rows)


def prepare_X_y_groups(anchor_df):
    X = anchor_df[FEATURE_NAMES].copy()
    y = anchor_df["label"].values
    groups = anchor_df["seq_id"].values
    return X, y, groups


# ============================================================
# 4. MODEL BENCHMARK
# ============================================================

def compare_models(X_train, X_test, y_train, y_test):
    models = {
        "XGBoost": XGBClassifier(
            n_estimators=150,
            learning_rate=0.1,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        ),
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(
                probability=True,
                kernel="rbf",
                C=1.0,
                gamma="scale",
                random_state=42
            ))
        ]),
        "Neural Network": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(
                hidden_layer_sizes=(16, 8),
                max_iter=500,
                random_state=42
            ))
        ])
    }

    performance_table = []

    for name, model in models.items():
        print(f"\nAddestramento {name}...")
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        performance_table.append({
            "Modello": name,
            "AUC": round(roc_auc_score(y_test, y_prob), 4),
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "Balanced_Accuracy": round(balanced_accuracy_score(y_test, y_pred), 4),
            "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
            "F1-Score": round(f1_score(y_test, y_pred, zero_division=0), 4)
        })

    results_df = pd.DataFrame(performance_table).sort_values("AUC", ascending=False).reset_index(drop=True)

    print("\n--- RISULTATI COMPARATIVI ---")
    print(results_df.to_string(index=False))

    return results_df


# ============================================================
# 5. MAIN
# ============================================================

if __name__ == "__main__":
    DATA_PATH = "dataset_atlas_long_hg19_clean.parquet"
    T_GC = 0.5169

    SAMPLE_SIZE = 3000
    INIT_WINDOW = 50
    STEP = 10
    MIN_ANCHOR_LEN = 100

    print("Caricamento dataset LONG...")
    df = pd.read_parquet(DATA_PATH)

    print(f"Numero sequenze nel dataset: {len(df)}")
    print("Bilanciamento classi:")
    print(df["label"].value_counts(normalize=True).sort_index())

    anchor_df = build_anchor_dataframe(
        df=df,
        thresh_gc=T_GC,
        sample_size=SAMPLE_SIZE,
        init_window=INIT_WINDOW,
        step=STEP,
        min_anchor_len=MIN_ANCHOR_LEN
    )

    if anchor_df.empty:
        raise ValueError("Nessuna ancora trovata. Controlla threshold e parametri.")

    print(f"\nDataset creato: {len(anchor_df)} ancore trovate.")
    print(f"Numero di sequenze con almeno una ancora: {anchor_df['seq_id'].nunique()}")
    print("Distribuzione label sulle ancore:")
    print(anchor_df["label"].value_counts(normalize=True).sort_index())

    X, y, groups = prepare_X_y_groups(anchor_df)

    print(f"\nFeature usate: {FEATURE_NAMES}")

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    train_groups = set(groups[train_idx])
    test_groups = set(groups[test_idx])
    overlap = train_groups.intersection(test_groups)

    print("\n--- CHECK SPLIT ---")
    print(f"Train anchors: {len(X_train)}")
    print(f"Test anchors : {len(X_test)}")
    print(f"Train seq_id : {len(train_groups)}")
    print(f"Test seq_id  : {len(test_groups)}")
    print(f"Overlap gruppi train/test: {len(overlap)}")

    if len(overlap) != 0:
        raise RuntimeError("Leakage rilevato: alcuni seq_id sono presenti sia in train che in test.")

    print("\nInizio addestramento comparativo...")
    results_df = compare_models(X_train, X_test, y_train, y_test)

    print("\n--- CLASSIFICA FINALE DEI MODELLI ---")
    for _, row in results_df.iterrows():
        print(f"{row['Modello']}: AUC = {row['AUC']:.4f}")

    print("\nConfronto completato.")
