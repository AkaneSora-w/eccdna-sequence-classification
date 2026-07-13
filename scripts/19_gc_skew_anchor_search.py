import pandas as pd
import numpy as np
import math
from collections import Counter
from xgboost import XGBClassifier


# =========================================================
# 1. FEATURE FUNCTIONS
# =========================================================

def gc_content(seq):
    return (seq.count('G') + seq.count('C')) / len(seq) if seq else 0


def gc_skew(seq):
    g, c = seq.count('G'), seq.count('C')
    return (g - c) / (g + c) if (g + c) > 0 else 0


def shannon_entropy(seq):
    if not seq or len(seq) < 2:
        return 0
    counts = Counter(seq)
    probs = [c / len(seq) for c in counts.values()]
    return -sum(p * math.log2(p) for p in probs)


def circular_propensity(seq):
    table = {
        'AA': 0.06, 'AC': 0.23, 'AG': 0.16, 'AT': 0.34,
        'CA': 0.07, 'CC': 0.07, 'CG': 0.48, 'CT': 0.16,
        'GA': 0.20, 'GC': 0.09, 'GG': 0.07, 'GT': 0.23,
        'TA': 0.50, 'TC': 0.20, 'TG': 0.07, 'TT': 0.06
    }
    if len(seq) < 2:
        return 0
    return np.mean([table.get(seq[i:i+2], 0) for i in range(len(seq) - 1)])


def homopolymers(seq, k=4):
    if not seq:
        return 0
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
# 2. STATS SU SHORT PER GC_SKEW
# =========================================================

def compute_skew_stats_from_short(short_file):
    print(f"Caricamento dataset SHORT: {short_file}")
    df = pd.read_parquet(short_file)

    df = df[df['sequence'].notna()].copy()
    df = df[df['sequence'].str.len() > 10].copy()

    df['gc_skew'] = df['sequence'].apply(gc_skew)

    stats = {}

    for label in [0, 1]:
        subset = df[df['label'] == label]['gc_skew']
        prefix = 'neg' if label == 0 else 'pos'

        stats[f'min_{prefix}'] = subset.min()
        stats[f'mean_{prefix}'] = subset.mean()
        stats[f'max_{prefix}'] = subset.max()
        stats[f'std_{prefix}'] = subset.std()
        stats[f'q1_{prefix}'] = subset.quantile(0.25)
        stats[f'q3_{prefix}'] = subset.quantile(0.75)
        stats[f'p10_{prefix}'] = subset.quantile(0.10)
        stats[f'p90_{prefix}'] = subset.quantile(0.90)

    print("\n--- STATISTICHE GC_SKEW SHORT ---")
    for k, v in stats.items():
        print(f"{k}: {v:.6f}")

    return stats


def choose_skew_range(stats, mode="mean_std_pos"):
    if mode == "percentile_pos":
        skew_min = stats['p10_pos']
        skew_max = stats['p90_pos']

    elif mode == "mean_std_pos":
        skew_min = stats['mean_pos'] - stats['std_pos']
        skew_max = stats['mean_pos'] + stats['std_pos']

    elif mode == "mean_std_pos_shrunk":
        skew_min = stats['mean_pos'] - 0.75 * stats['std_pos']
        skew_max = stats['mean_pos'] + 0.75 * stats['std_pos']

    else:
        raise ValueError(f"Mode non supportato: {mode}")

    if skew_min > skew_max:
        skew_min, skew_max = skew_max, skew_min

    return skew_min, skew_max


# =========================================================
# 3. RICERCA ANCORE USANDO GC_SKEW
# =========================================================

def find_biological_anchors_with_coords_skew(
    long_sequence,
    skew_min,
    skew_max,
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
        base_skew = gc_skew(base_seq)

        if skew_min <= base_skew <= skew_max:
            while current_end + step <= seq_len:
                test_end = current_end + step
                test_seq = long_sequence[current_start:test_end]
                test_skew = gc_skew(test_seq)

                if skew_min <= test_skew <= skew_max:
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
                    'gc_skew': gc_skew(anchor_seq),
                    'gc_content': gc_content(anchor_seq)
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
    MODEL_FILE = "xgb_model_short.json"

    SKEW_MODE = "mean_std_pos"   # "percentile_pos", "mean_std_pos", "mean_std_pos_shrunk"
    INIT_WINDOW = 100
    STEP = 20
    MIN_ANCHOR_LEN = 150
    N_TEST_SEQ = 20

    print("Caricamento modello XGBoost...")
    model = XGBClassifier()
    model.load_model(MODEL_FILE)

    stats = compute_skew_stats_from_short(SHORT_FILE)
    skew_min, skew_max = choose_skew_range(stats, mode=SKEW_MODE)

    print("\n--- RANGE GC_SKEW USATO PER CERCARE ANCORE ---")
    print(f"Modalità: {SKEW_MODE}")
    print(f"SKEW_MIN = {skew_min:.6f}")
    print(f"SKEW_MAX = {skew_max:.6f}")
    print(f"SKEW_MEAN_POS = {stats['mean_pos']:.6f}")
    print(f"SKEW_MEAN_NEG = {stats['mean_neg']:.6f}")

    print("\nCaricamento dataset LONG...")
    df = pd.read_parquet(LONG_FILE)

    print(f"\n--- TEST SU PRIME {N_TEST_SEQ} SEQUENZE ---")

    total_anchors = 0

    for idx, row in df.head(N_TEST_SEQ).iterrows():
        seq = row['sequence']
        label = row['label']

        anchors_data = find_biological_anchors_with_coords_skew(
            long_sequence=seq,
            skew_min=skew_min,
            skew_max=skew_max,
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
                f"GC_skew: {a['gc_skew']:.4f} | "
                f"GC: {a['gc_content']:.4f} | "
                f"Prob eccDNA: {prob:.4f}"
            )

    print(f"\nTotale ancore trovate nelle prime {N_TEST_SEQ} sequenze: {total_anchors}")
