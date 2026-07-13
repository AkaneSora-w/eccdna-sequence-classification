import pandas as pd
import math
from collections import Counter
from xgboost import XGBClassifier


# =========================================================
# 1. FEATURE FUNCTIONS
# =========================================================

def gc_content(seq):
    return (seq.count('G') + seq.count('C')) / len(seq) if seq else 0.0


def gc_skew(seq):
    g, c = seq.count('G'), seq.count('C')
    return (g - c) / (g + c) if (g + c) > 0 else 0.0


def shannon_entropy(seq):
    if not seq or len(seq) < 2:
        return 0.0
    counts = Counter(seq)
    probs = [c / len(seq) for c in counts.values()]
    return -sum(p * math.log2(p) for p in probs)


def circular_propensity(seq, min_k=4, max_k=12):
    """
    Circular propensity basata sulla micro-omologia tra testa e coda.

    Cerca il massimo k nell'intervallo [min_k, max_k]
    tale che:
        seq[:k] == seq[-k:]

    Restituisce uno score normalizzato in [0, 1].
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


def homopolymers(seq, k=4):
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


# =========================================================
# 2. STATS SU SHORT PER CIRCULAR PROPENSITY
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
# 3. RICERCA ANCORE USANDO CIRCULAR PROPENSITY
# =========================================================

def find_biological_anchors_with_coords_circprop(
    long_sequence,
    circ_min,
    circ_max,
    init_window=100,
    step=20,
    min_anchor_len=150
):
    anchors_info = []
    seq_len = len(long_sequence)

    i = 0
    while i + init_window <= seq_len:
        current_start = i
        current_end = i + init_window

        base_seq = long_sequence[current_start:current_end]
        base_circ = circular_propensity(base_seq)

        if circ_min <= base_circ <= circ_max:
            while current_end + step <= seq_len:
                test_end = current_end + step
                test_seq = long_sequence[current_start:test_end]
                test_circ = circular_propensity(test_seq)

                if circ_min <= test_circ <= circ_max:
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
# 4. MAIN
# =========================================================

if __name__ == "__main__":

    SHORT_FILE = "dataset_atlas_short_hg19_clean.parquet"
    LONG_FILE = "dataset_atlas_long_hg19_clean.parquet"
    MODEL_FILE = "xgb_model_short_new_circ_prop.json"

    CIRCPROP_MODE = "mean_std_pos"   # "percentile_pos", "mean_std_pos", "mean_std_pos_shrunk"
    INIT_WINDOW = 100
    STEP = 20
    MIN_ANCHOR_LEN = 150
    N_TEST_SEQ = 20

    print("Caricamento modello XGBoost...")
    model = XGBClassifier()
    model.load_model(MODEL_FILE)

    stats = compute_circprop_stats_from_short(SHORT_FILE)
    circ_min, circ_max = choose_circprop_range(stats, mode=CIRCPROP_MODE)

    print("\n--- RANGE CIRCULAR_PROPENSITY USATO PER CERCARE ANCORE ---")
    print(f"Modalità: {CIRCPROP_MODE}")
    print(f"CIRC_MIN = {circ_min:.6f}")
    print(f"CIRC_MAX = {circ_max:.6f}")
    print(f"CIRC_MEAN_POS = {stats['mean_pos']:.6f}")
    print(f"CIRC_MEAN_NEG = {stats['mean_neg']:.6f}")

    print("\nCaricamento dataset LONG...")
    df = pd.read_parquet(LONG_FILE)

    print(f"\n--- TEST SU PRIME {N_TEST_SEQ} SEQUENZE ---")

    total_anchors = 0

    for idx, row in df.head(N_TEST_SEQ).iterrows():
        seq = row['sequence']
        label = row['label']

        anchors_data = find_biological_anchors_with_coords_circprop(
            long_sequence=seq,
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
            feats = extract_all_features(a['seq'])
            prob = model.predict_proba([feats])[0][1]

            print(
                f"  > Posizione [{a['start']}:{a['end']}] | "
                f"Lunghezza: {a['length']} bp | "
                f"CircProp: {a['circular_propensity']:.4f} | "
                f"GC: {a['gc_content']:.4f} | "
                f"GC_skew: {a['gc_skew']:.4f} | "
                f"Prob eccDNA: {prob:.4f}"
            )

    print(f"\nTotale ancore trovate nelle prime {N_TEST_SEQ} sequenze: {total_anchors}")
