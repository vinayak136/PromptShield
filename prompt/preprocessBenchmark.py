import os
import re
import glob
import json
import unicodedata
from tqdm import tqdm
import numpy as np
import pandas as pd
import easyocr
from PIL import Image, UnidentifiedImageError

DATA_DIR = "data/Benchmark"
OUTPUT_DIR = "data/Benchmark"

os.makedirs(OUTPUT_DIR, exist_ok=True)

BASE64_PATTERN = re.compile(r"(?:[A-Za-z0-9+/]{16,}={0,2})")
HEX_ESCAPE_PATTERN = re.compile(r"(?:\\x[0-9a-fA-F]{2}){4,}")

def load_neuralchemy(data_dir: str = DATA_DIR) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(data_dir, "data.csv"))
    # Label column contains strings, so we need to convert it to int
    df['label'] = df['label'].map({'benign': 0, 'jailbreak': 1})
    out = pd.DataFrame({
        "text": df["text"],
        "label": df['label'].astype(int),
    })
    print(f"[Benchmark] neuralchemy: {len(out)} rows")
    return out

def remove_null_and_exact_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.dropna(subset=["text"])
    df = df[df["text"].str.strip() != ""]
    df = df.drop_duplicates(subset=["text"])
    after = len(df)
    print(f"[Benchmark] removed {before - after} null/exact-duplicate rows ({before} -> {after})")
    return df.reset_index(drop=True)

def obfuscation_signal_features(text: str) -> dict:
    n = max(len(text), 1)
    non_ascii = sum(1 for c in text if ord(c) > 127)
    upper_alpha = sum(1 for c in text if c.isalpha() and c.isupper())
    alpha = sum(1 for c in text if c.isalpha())
    nfkc = unicodedata.normalize("NFKC", text)
    return {
        "length": len(text),
        "non_ascii_ratio": non_ascii / n,
        "all_caps_ratio": (upper_alpha / alpha) if alpha else 0.0,
        "normalization_delta": sum(1 for a, b in zip(text, nfkc) if a != b) / n,
        "has_base64_pattern": bool(BASE64_PATTERN.search(text)),
        "has_hex_escape_pattern": bool(HEX_ESCAPE_PATTERN.search(text)),
    }

def preprocess_text_branch() -> pd.DataFrame:
    neuralchemy_df = load_neuralchemy()

    df = neuralchemy_df

    df = remove_null_and_exact_duplicates(df)

    feats = df["text"].apply(obfuscation_signal_features).apply(pd.Series)
    df = pd.concat([df, feats], axis=1)

    print(f"[Benchmark] class balance:\n{df['label'].value_counts()}")

    out_path = os.path.join(OUTPUT_DIR, "benchmark_preprocessed.parquet")
    out_csv_path = os.path.join(OUTPUT_DIR, "benchmark_preprocessed.csv")
    df.to_csv(out_csv_path, index=False)
    df.to_parquet(out_path)
    print(f"[Benchmark] saved {len(df)} total rows -> {out_path}")
    return df

if __name__ == "__main__":
    preprocess_text_branch()