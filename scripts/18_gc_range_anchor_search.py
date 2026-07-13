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


def gc_skew(seq):
    g, c = seq.count('G'), seq.count('C')
    return (g - c) / (g + c) if (g + c) > 0 else 0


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
# 2. GC THRESHOLD "INTELLIGENTI"
# =========================================================

def compute_gc_stats_from_short(short_file):
    print(f"Caricamento dataset SHORT: {short_file}")
    df = pd.read_parquet(short_file)

    df = df[df['sequence'].notna()].copy()
    df = df[df['sequence'].str.len() > 10].copy()

    df['gc_content'] = df['sequence'].apply(gc_content)

    stats = {}

    for label in [0, 1]:
        subset = df[df['label'] == label]['gc_content']

        prefix = 'neg' if label == 0 else 'pos'

        stats[f'min_{prefix}'] = subset.min()
        stats[f'mean_{prefix}'] = subset.mean()
        stats[f'max_{prefix}'] = subset.max()
        stats[f'std_{prefix}'] = subset.std()

        stats[f'q1_{prefix}'] = subset.quantile(0.25)
        stats[f'q3_{prefix}'] = subset.quantile(0.75)
        stats[f'p05_{prefix}'] = subset.quantile(0.05)
        stats[f'p10_{prefix}'] = subset.quantile(0.10)
        stats[f'p90_{prefix}'] = subset.quantile(0.90)
        stats[f'p95_{prefix}'] = subset.quantile(0.95)

        iqr = stats[f'q3_{prefix}'] - stats[f'q1_{prefix}']
        stats[f'iqr_{prefix}'] = iqr

        # min/max intelligenti basati su IQR
        stats[f'smart_min_iqr_{prefix}'] = max(0.0, stats[f'q1_{prefix}'] - 1.5 * iqr)
        stats[f'smart_max_iqr_{prefix}'] = min(1.0, stats[f'q3_{prefix}'] + 1.5 * iqr)

        # min/max intelligenti basati su percentili
        stats[f'smart_min_pct_{prefix}'] = stats[f'p10_{prefix}']
        stats[f'smart_max_pct_{prefix}'] = stats[f'p90_{prefix}']

    print("\n--- STATISTICHE GC SHORT ---")
    for k, v in stats.items():
        print(f"{k}: {v:.6f}")

    return stats


def choose_gc_range(stats, mode="percentile_pos"):
    """
    mode:
      - 'percentile_pos' : usa p10-p90 dei positivi
      - 'iqr_pos'        : usa range IQR dei positivi
      - 'mean_std_pos'   : usa mean ± std dei positivi
    """
    if mode == "percentile_pos":
        gc_min = stats['smart_min_pct_pos']
        gc_max = stats['smart_max_pct_pos']

    elif mode == "iqr_pos":
        gc_min = stats['smart_min_iqr_pos']
        gc_max = stats['smart_max_iqr_pos']

    elif mode == "mean_std_pos":
        gc_min = max(0.0, stats['mean_pos'] - stats['std_pos'])
        gc_max = min(1.0, stats['mean_pos'] + stats['std_pos'])

    else:
        raise ValueError(f"Mode non supportato: {mode}")

    return gc_min, gc_max


# =========================================================
# 3. RICERCA ANCORE CON RANGE [GC_MIN, GC_MAX]
# =========================================================

def find_biological_anchors_with_coords(
    long_sequence,
    gc_min,
    gc_max,
    init_window=50,
    step=10,
    min_anchor_len=100
):
    anchors_info = []
    seq_len = len(long_sequence)

    i = 0
    while i + init_window <= seq_len:
        current_start = i
        current_end = i + init_window

        base_seq = long_sequence[current_start:current_end]
        base_gc = gc_content(base_seq)

        if gc_min <= base_gc <= gc_max:
            # espansione
            while current_end + step <= seq_len:
                test_end = current_end + step
                test_seq = long_sequence[current_start:test_end]
                test_gc = gc_content(test_seq)

                if gc_min <= test_gc <= gc_max:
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
                    'gc_content': gc_content(anchor_seq)
                })

            i = current_end
        else:
            i += step

    return anchors_info


# =========================================================
# 4. UTILE: CATEGORIZZAZIONE GC DELL'ANCORA
# =========================================================

def describe_gc_zone(gc_value, stats):
    if stats['smart_min_pct_neg'] <= gc_value <= stats['smart_max_pct_neg']:
        neg_zone = True
    else:
        neg_zone = False

    if stats['smart_min_pct_pos'] <= gc_value <= stats['smart_max_pct_pos']:
        pos_zone = True
    else:
        pos_zone = False

    if pos_zone and not neg_zone:
        return "range_pos"
    elif neg_zone and not pos_zone:
        return "range_neg"
    elif pos_zone and neg_zone:
        return "overlap_pos_neg"
    elif gc_value < stats['smart_min_pct_neg']:
        return "below_neg"
    elif gc_value > stats['smart_max_pct_pos']:
        return "above_pos"
    else:
        return "intermediate"


# =========================================================
# 5. MAIN
# =========================================================

if __name__ == "__main__":

    SHORT_FILE = "dataset_atlas_short_hg19_clean.parquet"
    LONG_FILE = "dataset_atlas_long_hg19_clean.parquet"
    MODEL_FILE = "xgb_model_short.json"

    GC_MODE = "mean_std_pos"   # "percentile_pos", "iqr_pos", "mean_std_pos"
    INIT_WINDOW = 50
    STEP = 10
    MIN_ANCHOR_LEN = 100
    N_TEST_SEQ = 20

    print("Caricamento modello XGBoost...")
    model = XGBClassifier()
    model.load_model(MODEL_FILE)

    stats = compute_gc_stats_from_short(SHORT_FILE)

    gc_min, gc_max = choose_gc_range(stats, mode=GC_MODE)

    print("\n--- RANGE GC USATO PER CERCARE ANCORE ---")
    print(f"Modalità: {GC_MODE}")
    print(f"GC_MIN = {gc_min:.6f}")
    print(f"GC_MAX = {gc_max:.6f}")
    print(f"GC_MEAN_POS = {stats['mean_pos']:.6f}")
    print(f"GC_MEAN_NEG = {stats['mean_neg']:.6f}")

    print("\nCaricamento dataset LONG...")
    df = pd.read_parquet(LONG_FILE)

    print(f"\n--- TEST SU PRIME {N_TEST_SEQ} SEQUENZE ---")

    total_anchors = 0

    for idx, row in df.head(N_TEST_SEQ).iterrows():
        seq = row['sequence']
        label = row['label']

        anchors_data = find_biological_anchors_with_coords(
            long_sequence=seq,
            gc_min=gc_min,
            gc_max=gc_max,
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
            zone = describe_gc_zone(a['gc_content'], stats)

            print(
                f"  > Posizione [{a['start']}:{a['end']}] | "
                f"Lunghezza: {a['length']} bp | "
                f"GC: {a['gc_content']:.4f} | "
                f"Zona: {zone} | "
                f"Prob eccDNA: {prob:.4f}"
            )

    print(f"\nTotale ancore trovate nelle prime {N_TEST_SEQ} sequenze: {total_anchors}")
