import pandas as pd
import numpy as np
from collections import Counter
import math

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


# =========================================================
# 1. FEATURE FUNCTIONS
# =========================================================

def gc_content(seq):
    return (seq.count('G') + seq.count('C')) / len(seq) if seq else 0.0


def shannon_entropy(seq):
    if not seq or len(seq) < 2:
        return 0.0
    counts = Counter(seq)
    probs = [c / len(seq) for c in counts.values()]
    return -sum(p * math.log2(p) for p in probs)


def gc_skew(seq):
    g, c = seq.count('G'), seq.count('C')
    return (g - c) / (g + c) if (g + c) > 0 else 0.0


def homopolymers(seq, k=4):
    if not seq:
        return 0.0
    count = sum(seq.count(base * k) for base in ['A', 'C', 'G', 'T'])
    return count / len(seq)


def circular_propensity(seq, min_k=4, max_k=12):
    """
    Circular propensity basata sulla micro-omologia tra testa e coda.

    Cerca il massimo k in [min_k, max_k] tale che:
        seq[:k] == seq[-k:]

    Restituisce uno score normalizzato in [0,1]:
    - 0.0 = nessun match
    - 1.0 = match massimo a k = max_k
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

"""
def circular_propensity(seq, min_k=4, max_k=12):
    
    Circular propensity soft:
    misura la similarità tra testa e coda della sequenza.

    Per ogni k in [min_k, max_k]:
    - confronta il prefisso di lunghezza k con il suffisso di lunghezza k
    - calcola la frazione di basi uguali

    Restituisce il massimo score osservato, in [0,1].
    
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
"""

def extract_all_features(seq):
    return [
        gc_content(seq),
        shannon_entropy(seq),
        circular_propensity(seq),
        gc_skew(seq),
        homopolymers(seq)
    ]


# =========================================================
# 2. CONFRONTO MODELLI
# =========================================================

def compare_models(X_train, X_test, y_train, y_test):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "XGBoost": XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            eval_metric='logloss',
            random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ),
        "SVM": SVC(
            probability=True,
            kernel='rbf',
            random_state=42
        ),
        "Neural Network": MLPClassifier(
            hidden_layer_sizes=(16, 8),
            max_iter=500,
            random_state=42
        )
    }

    performance_table = []

    for name, model in models.items():
        print(f"Addestramento {name}...")

        X_tr = X_train_scaled if name in ["SVM", "Neural Network"] else X_train
        X_te = X_test_scaled if name in ["SVM", "Neural Network"] else X_test

        model.fit(X_tr, y_train)

        y_pred = model.predict(X_te)
        probs = model.predict_proba(X_te)[:, 1]

        auc = roc_auc_score(y_test, probs)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        prec = precision_score(y_test, y_pred, zero_division=0)

        performance_table.append({
            "Modello": name,
            "AUC": round(auc, 4),
            "Accuracy": round(acc, 4),
            "F1-Score": round(f1, 4),
            "Precision (eccDNA)": round(prec, 4)
        })

    df_res = pd.DataFrame(performance_table)
    print("\n--- RISULTATI COMPARATIVI ---")
    print(df_res.to_string(index=False))

    return df_res


# =========================================================
# 3. STATS SU SHORT PER CIRCULAR PROPENSITY
# =========================================================

def compute_circprop_stats_from_short(short_file):
    print(f"Caricamento dataset SHORT: {short_file}")
    df = pd.read_parquet(short_file)

    df = df[df['sequence'].notna()].copy()
    df = df[df['sequence'].str.len() > 10].copy()

    df['circular_propensity'] = df['sequence'].apply(circular_propensity)

    stats = {}

    for label in [0, 1]:
        subset = df[df['label'] == label]['circular_propensity']
        prefix = 'neg' if label == 0 else 'pos'

        stats[f'min_{prefix}'] = subset.min()
        stats[f'mean_{prefix}'] = subset.mean()
        stats[f'max_{prefix}'] = subset.max()
        stats[f'std_{prefix}'] = subset.std()
        stats[f'q1_{prefix}'] = subset.quantile(0.25)
        stats[f'q3_{prefix}'] = subset.quantile(0.75)
        stats[f'p10_{prefix}'] = subset.quantile(0.10)
        stats[f'p90_{prefix}'] = subset.quantile(0.90)

    print("\n--- STATISTICHE CIRCULAR_PROPENSITY SHORT ---")
    for k, v in stats.items():
        print(f"{k}: {v:.6f}")

    return stats


def choose_circprop_range(stats, mode="mean_std_pos"):
    if mode == "percentile_pos":
        circ_min = stats['p10_pos']
        circ_max = stats['p90_pos']

    elif mode == "mean_std_pos":
        circ_min = stats['mean_pos'] - stats['std_pos']
        circ_max = stats['mean_pos'] + stats['std_pos']

    elif mode == "mean_std_pos_shrunk":
        circ_min = stats['mean_pos'] - 0.75 * stats['std_pos']
        circ_max = stats['mean_pos'] + 0.75 * stats['std_pos']

    else:
        raise ValueError(f"Mode non supportato: {mode}")

    if circ_min > circ_max:
        circ_min, circ_max = circ_max, circ_min

    return circ_min, circ_max


# =========================================================
# 4. RICERCA ANCORE USANDO CIRCULAR PROPENSITY
# =========================================================

def find_biological_anchors_with_coords_circprop(
    long_sequence,
    thresh_circ,
    init_window=50,
    step=10,
    min_anchor_len=100
):
    """
    Estrae finestre/ancre che hanno circular_propensity >= soglia.
    Poi le espande finché la condizione resta vera.
    """
    anchors_info = []
    seq_len = len(long_sequence)

    i = 0
    while i + init_window <= seq_len:
        current_start = i
        current_end = i + init_window
        base_seq = long_sequence[current_start:current_end]

        if circular_propensity(base_seq) >= thresh_circ:
            while current_end + step <= seq_len:
                test_end = current_end + step
                test_seq = long_sequence[current_start:test_end]

                if circular_propensity(test_seq) >= thresh_circ:
                    current_end = test_end
                else:
                    break

            anchor_seq = long_sequence[current_start:current_end]

            if len(anchor_seq) >= min_anchor_len:
                anchors_info.append({
                    'seq': anchor_seq,
                    'start': current_start,
                    'end': current_end,
                    'length': len(anchor_seq),
                    'circular_propensity': circular_propensity(anchor_seq),
                    'gc_content': gc_content(anchor_seq),
                    'gc_skew': gc_skew(anchor_seq)
                })

            i = current_end
        else:
            i += step

    return anchors_info


# =========================================================
# 5. COSTRUZIONE DATASET DELLE ANCORE
# =========================================================

def build_anchor_dataset(df, thresh_circ, sample_size=2000,
                         init_window=50, step=10, min_anchor_len=100):
    """
    Scansiona il dataset Long, estrae le ancore e crea un nuovo dataset X, y.
    """
    X_anchors = []
    y_anchors = []

    print(f"Estrazione ancore da {sample_size} sequenze...")
    df_sample = df.sample(sample_size, random_state=42)

    for _, row in df_sample.iterrows():
        seq = row['sequence']
        label = row['label']

        anchors = find_biological_anchors_with_coords_circprop(
            long_sequence=seq,
            thresh_circ=thresh_circ,
            init_window=init_window,
            step=step,
            min_anchor_len=min_anchor_len
        )

        for a in anchors:
            features = extract_all_features(a['seq'])
            X_anchors.append(features)
            y_anchors.append(label)

    return np.array(X_anchors), np.array(y_anchors)


# =========================================================
# 6. MAIN
# =========================================================

if __name__ == "__main__":
    SHORT_FILE = "dataset_atlas_short_hg19_clean.parquet"
    LONG_FILE = "dataset_atlas_long_hg19_clean.parquet"

    CIRCPROP_MODE = "mean_std_pos"   # "percentile_pos", "mean_std_pos", "mean_std_pos_shrunk"
    INIT_WINDOW = 50
    STEP = 10
    MIN_ANCHOR_LEN = 100
    SAMPLE_SIZE = 3000

    # 1. Caricamento dati
    df_long = pd.read_parquet(LONG_FILE)

    # 2. Calcolo soglia da SHORT
    stats = compute_circprop_stats_from_short(SHORT_FILE)
    circ_min, circ_max = choose_circprop_range(stats, mode=CIRCPROP_MODE)

    print("\n--- RANGE CIRCULAR_PROPENSITY DERIVATO DALLO SHORT ---")
    print(f"Modalità: {CIRCPROP_MODE}")
    print(f"CIRC_MIN = {circ_min:.6f}")
    print(f"CIRC_MAX = {circ_max:.6f}")
    print(f"CIRC_MEAN_POS = {stats['mean_pos']:.6f}")
    print(f"CIRC_MEAN_NEG = {stats['mean_neg']:.6f}")

    # Qui scegliamo una soglia semplice: la media dei positivi SHORT
    T_CIRC = stats['mean_pos']
    print(f"\nSoglia usata per cercare ancore: T_CIRC = {T_CIRC:.6f}")

    # 3. Creazione dataset delle ancore
    X, y = build_anchor_dataset(
        df_long,
        thresh_circ=T_CIRC,
        sample_size=SAMPLE_SIZE,
        init_window=INIT_WINDOW,
        step=STEP,
        min_anchor_len=MIN_ANCHOR_LEN
    )

    print(f"\nDataset creato: {len(X)} ancore trovate.")

    if len(X) == 0:
        print("Nessuna ancora trovata. Prova ad abbassare la soglia o modificare i parametri.")
        raise SystemExit

    # 4. Split Train/Test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # 5. Confronto modelli
    print("\nInizio addestramento comparativo...")
    results = compare_models(X_train, X_test, y_train, y_test)

    # 6. Classifica finale
    print("\n--- CLASSIFICA FINALE DEI MODELLI ---")
    results_sorted = results.sort_values(by="AUC", ascending=False)

    for _, row in results_sorted.iterrows():
        print(f"{row['Modello']}: AUC = {row['AUC']:.4f}")

    print("\nConfronto completato.")
