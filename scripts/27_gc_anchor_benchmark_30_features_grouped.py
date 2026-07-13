import pandas as pd
import numpy as np
import math
from collections import Counter

from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

TAUS = [1, 2, 3, 4, 5]

# =========================================================
# 1. FEATURE FUNCTIONS ORIGINALI
# =========================================================

def shannon_entropy(seq):
    if not seq or len(seq) < 2:
        return 0.0
    counts = Counter(seq)
    probs = [c / len(seq) for c in counts.values()]
    return -sum(p * math.log2(p) for p in probs)

def gc_content(seq):
    if not seq:
        return 0.0
    return (seq.count('G') + seq.count('C')) / len(seq)

def gc_skew(seq):
    g = seq.count('G')
    c = seq.count('C')
    return (g - c) / (g + c) if (g + c) > 0 else 0.0

def homopolymers(seq, k=4):
    if not seq:
        return 0.0
    count = 0
    for base in ['A', 'C', 'G', 'T']:
        count += seq.count(base * k)
    return count / len(seq)

def circular_propensity(seq):
    table = {
        'AA': 0.06, 'AC': 0.23, 'AG': 0.16, 'AT': 0.34,
        'CA': 0.07, 'CC': 0.07, 'CG': 0.48, 'CT': 0.16,
        'GA': 0.20, 'GC': 0.09, 'GG': 0.07, 'GT': 0.23,
        'TA': 0.50, 'TC': 0.20, 'TG': 0.07, 'TT': 0.06
    }
    if len(seq) < 2:
        return 0.0
    return np.mean([table.get(seq[i:i+2], 0.0) for i in range(len(seq) - 1)])


# =========================================================
# 2. MI / RMI
# =========================================================

def safe_log2(x):
    return math.log2(x) if x > 0 else 0.0

def _pairs_xy(seq, tau, drop_N=True):
    if not isinstance(seq, str):
        return []

    seq = seq.upper()
    pairs = []

    for i in range(len(seq) - tau):
        x = seq[i]
        y = seq[i + tau]

        if drop_N and (x not in "ACGT" or y not in "ACGT"):
            continue

        pairs.append((x, y))

    return pairs

def mutual_information(seq: str, tau: int, drop_N=True, alpha=0.5, mm_correction=True) -> float:
    pairs = _pairs_xy(seq, tau=tau, drop_N=drop_N)
    n = len(pairs)

    if n == 0:
        return 0.0

    bases = "ACGT"
    pair_counts = Counter(pairs)
    x_counts = Counter([p[0] for p in pairs])
    y_counts = Counter([p[1] for p in pairs])

    n_xy = n + alpha * 16
    n_x = n + alpha * 4
    n_y = n + alpha * 4

    mi = 0.0
    for x in bases:
        for y in bases:
            c_xy = pair_counts.get((x, y), 0)
            p_xy = (c_xy + alpha) / n_xy
            p_x = (x_counts.get(x, 0) + alpha) / n_x
            p_y = (y_counts.get(y, 0) + alpha) / n_y
            mi += p_xy * safe_log2(p_xy / (p_x * p_y))

    if mm_correction:
        bias = ((4 - 1) * (4 - 1)) / (2 * n * math.log(2))
        mi = mi - bias

    return max(0.0, mi)

def resolved_mutual_information(seq: str, tau: int, drop_N=True, alpha=0.5):
    pairs = _pairs_xy(seq, tau=tau, drop_N=drop_N)
    n = len(pairs)

    out = {b: 0.0 for b in "ACGT"}
    if n == 0:
        return out

    bases = "ACGT"
    pair_counts = Counter(pairs)
    x_counts = Counter([p[0] for p in pairs])
    y_counts = Counter([p[1] for p in pairs])

    n_xy = n + alpha * 16
    n_x = n + alpha * 4
    n_y = n + alpha * 4

    for x in bases:
        for y in bases:
            c_xy = pair_counts.get((x, y), 0)
            p_xy = (c_xy + alpha) / n_xy
            p_x = (x_counts.get(x, 0) + alpha) / n_x
            p_y = (y_counts.get(y, 0) + alpha) / n_y
            out[x] += p_xy * safe_log2(p_xy / (p_x * p_y))

    return out


# =========================================================
# 3. FEATURE VECTOR A 30 DIMENSIONI
# =========================================================

FEATURE_NAMES = [
    "gc_content",
    "entropy",
    "circular_propensity",
    "gc_skew",
    "homopolymers"
]

for tau in TAUS:
    FEATURE_NAMES.append(f"mi_tau{tau}")

for tau in TAUS:
    for base in "ACGT":
        FEATURE_NAMES.append(f"rmi_{base}_tau{tau}")

def extract_all_features_30(seq):
    feats = [
        gc_content(seq),
        shannon_entropy(seq),
        circular_propensity(seq),
        gc_skew(seq),
        homopolymers(seq)
    ]

    for tau in TAUS:
        feats.append(mutual_information(seq, tau=tau))

    for tau in TAUS:
        rmi = resolved_mutual_information(seq, tau=tau)
        for base in "ACGT":
            feats.append(rmi[base])

    return feats


# =========================================================
# 4. RICERCA ANCORE GC-BASED
# =========================================================

def find_biological_anchors_with_coords(long_sequence, thresh_gc, init_window=50, step=10, min_anchor_len=100):
    anchors_info = []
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


# =========================================================
# 5. COSTRUZIONE DATASET ANCORE + GROUP ID
# =========================================================

def build_anchor_dataset(df, thresh_gc, sample_size=3000, init_window=50, step=10, min_anchor_len=100):
    rows = []

    print(f"Estrazione ancore da {sample_size} sequenze...")
    df_sample = df.sample(sample_size, random_state=42)

    for parent_seq_id, (_, row) in enumerate(df_sample.iterrows()):
        seq = row["sequence"]
        label = row["label"]

        anchors = find_biological_anchors_with_coords(
            seq,
            thresh_gc=thresh_gc,
            init_window=init_window,
            step=step,
            min_anchor_len=min_anchor_len
        )

        for a in anchors:
            feat_vector = extract_all_features_30(a["seq"])

            row_dict = {
                "parent_seq_id": parent_seq_id,
                "label": label,
                "anchor_start": a["start"],
                "anchor_end": a["end"],
                "anchor_length": a["length"]
            }

            for fname, fval in zip(FEATURE_NAMES, feat_vector):
                row_dict[fname] = fval

            rows.append(row_dict)

    anchor_df = pd.DataFrame(rows)
    return anchor_df


# =========================================================
# 6. SPLIT PER GRUPPI
# =========================================================

def grouped_train_test_split(anchor_df):
    X = anchor_df[FEATURE_NAMES].values
    y = anchor_df["label"].values
    groups = anchor_df["parent_seq_id"].values

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(sgkf.split(X, y, groups))

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    train_groups = groups[train_idx]
    test_groups = groups[test_idx]

    print("\n--- CHECK SPLIT PER SEQUENZA MADRE ---")
    print(f"Train anchors: {len(train_idx)}")
    print(f"Test anchors : {len(test_idx)}")
    print(f"Train seq_id : {len(np.unique(train_groups))}")
    print(f"Test seq_id  : {len(np.unique(test_groups))}")
    print(f"Overlap gruppi train/test: {len(set(train_groups).intersection(set(test_groups)))}")

    return X_train, X_test, y_train, y_test


# =========================================================
# 7. BENCHMARK MODELLI
# =========================================================

def compare_models(X_train, X_test, y_train, y_test):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            eval_metric="logloss",
            random_state=42
        ),
        "MLP": MLPClassifier(hidden_layer_sizes=(50, 20), max_iter=500, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5)
    }

    rows = []

    for name, model in models.items():
        print(f"Addestramento {name}...")

        use_scaled = name in ["Logistic Regression", "MLP", "KNN"]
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
            "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4)
        })

    df_res = pd.DataFrame(rows).sort_values(by="ROC-AUC", ascending=False)
    print("\n--- RISULTATI COMPARATIVI ---")
    print(df_res.to_string(index=False))
    return df_res


# =========================================================
# 8. MAIN
# =========================================================

if __name__ == "__main__":
    df = pd.read_parquet("dataset_atlas_long_hg19_clean.parquet")

    T_GC = 0.5168
    MIN_ANCHOR_LEN = 100

    anchor_df = build_anchor_dataset(
        df,
        thresh_gc=T_GC,
        sample_size=3000,
        init_window=50,
        step=10,
        min_anchor_len=MIN_ANCHOR_LEN
    )

    print(f"\nDataset creato: {len(anchor_df)} ancore trovate.")
    print(f"Numero feature per ancora: {len(FEATURE_NAMES)}")
    print(f"Numero sequenze madri: {anchor_df['parent_seq_id'].nunique()}")

    #anchor_df.to_parquet("dataset_long_gc_anchors_30_features_grouped.parquet", index=False)
    #print("Dataset delle ancore salvato in: dataset_long_gc_anchors_30_features_grouped.parquet")

    X_train, X_test, y_train, y_test = grouped_train_test_split(anchor_df)

    print("\nInizio addestramento comparativo...")
    results = compare_models(X_train, X_test, y_train, y_test)

    print("\n--- CLASSIFICA FINALE DEI MODELLI ---")
    for _, row in results.iterrows():
        print(f"{row['Modello']}: AUC = {row['ROC-AUC']:.4f}")
