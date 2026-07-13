import pandas as pd

def verifica_lunghezze_dataset(file_path, nome_dataset):
    df = pd.read_parquet(file_path)

    print(f"\n=== {nome_dataset} ===")
    print(f"File: {file_path}")
    print(f"Numero righe: {len(df)}")

    lengths_seq = None
    lengths_coord = None

    if 'sequence' in df.columns:
        lengths_seq = df['sequence'].dropna().astype(str).str.len()

    if 'Start' in df.columns and 'End' in df.columns:
        lengths_coord = (df['End'] - df['Start']).dropna()

    if lengths_seq is not None:
        lengths = lengths_seq
        metodo = "sequence.str.len()"
    elif lengths_coord is not None:
        lengths = lengths_coord
        metodo = "End - Start"
    else:
        print("Errore: nessuna informazione utile per calcolare la lunghezza.")
        return

    print(f"Metodo usato: {metodo}")
    print(f"Lunghezza minima : {int(lengths.min())} bp")
    print(f"Lunghezza massima: {int(lengths.max())} bp")
    print(f"Lunghezza media  : {lengths.mean():.1f} bp")
    print(f"Lunghezza mediana: {lengths.median():.1f} bp")

    if lengths_seq is not None and lengths_coord is not None:
        confronto = (lengths_seq.reset_index(drop=True) == lengths_coord.reset_index(drop=True))
        percentuale_match = confronto.mean() * 100
        print(f"Coerenza sequence vs coordinate: {percentuale_match:.2f}%")

# Esempio di utilizzo
verifica_lunghezze_dataset("dataset_atlas_short_hg19_clean.parquet", "DATASET SHORT")
verifica_lunghezze_dataset("dataset_atlas_long_hg19_clean.parquet", "DATASET LONG")
