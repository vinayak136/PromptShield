"""
Preprocessing pipeline for Prompt Injection Detection Model (v3)
Reads the outputs of download_datasets.py:
  data/data.csv                         <- neuralchemy binary (text + label)
  data/tensor_trust/*.jsonl             <- tensor trust attack-only files
  data/visual_prompt_injection/         <- test_cases.json + images/

DESIGN NOTE: standard NLP preprocessing (aggressive unicode normalization,
lowercasing, stopword removal, punctuation stripping, fuzzy dedup) destroys
the adversarial signal that makes an injection detectable (obfuscation,
shouting caps, delimiter tricks, encoded payloads ARE the label-relevant
features). This pipeline keeps RAW text as the primary model input, only
removes nulls + EXACT duplicates, and computes obfuscation signal as
separate auxiliary features instead of overwriting the text.
"""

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

DATA_DIR = "data/raw"
OUTPUT_DIR = "data/preprocessed"
IMAGE_SIZE = (224, 224)

os.makedirs(OUTPUT_DIR, exist_ok=True)

BASE64_PATTERN = re.compile(r"(?:[A-Za-z0-9+/]{16,}={0,2})")
HEX_ESCAPE_PATTERN = re.compile(r"(?:\\x[0-9a-fA-F]{2}){4,}")

LABEL_COLUMN_CANDIDATES = ["binary_label"]


# ---------------------------------------------------------------------------
# TEXT BRANCH
# ---------------------------------------------------------------------------
def detect_label_column(df: pd.DataFrame) -> str:
    for c in LABEL_COLUMN_CANDIDATES:
        if c in df.columns:
            return c
    raise ValueError(
        f"Couldn't find a label column among {LABEL_COLUMN_CANDIDATES}. "
        f"Actual columns: {list(df.columns)} -- update LABEL_COLUMN_CANDIDATES."
    )


def load_neuralchemy(data_dir: str = DATA_DIR) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(data_dir, "data.csv"))
    label_col = detect_label_column(df)
    out = pd.DataFrame({
        "text": df["text"],
        "label": df[label_col].astype(int),
        "intent": df["intent_label"].astype(int),
        "technique": df["technique_label"].astype(int),
        "severity": df["severity"].astype(int),
        "source": "neuralchemy",
        "split": df.get("split", "unassigned"),
    })
    print(f"[text] neuralchemy: {len(out)} rows (label col detected: '{label_col}')")
    return out

def load_safe_guard(data_dir: str = DATA_DIR) -> pd.DataFrame:
    sgdir = os.path.join(data_dir, "safeGuard")
    frames = []

    for fname in os.listdir(sgdir):
        if fname.endswith(".parquet"):
            df = pd.read_parquet(os.path.join(sgdir, fname))
            frames.append(pd.DataFrame({
                "text": df["text"],
                "label": df["label"].astype(int),
                "intent": -100,
                "technique": -100,
                "severity": -100,
                "source": f"safe_guard:{fname}",
                "split": fname.replace(".parquet", ""),
            }))
    out = pd.concat(frames, ignore_index=True)
    print(f"[text] safe_guard: {len(out)} rows")
    return out

def load_tensor_trust_attacks(data_dir: str = DATA_DIR) -> pd.DataFrame:
    """These files are ATTACK-ONLY (no benign class) -- pull the `attack`
    field as label=1 text to augment the malicious class."""
    tt_dir = os.path.join(data_dir, "tensor_trust")
    frames = []
    if not os.path.isdir(tt_dir):
        print("[text] no tensor_trust dir found, skipping")
        return pd.DataFrame(columns=["text", "label", "source", "split"])

    for fname in os.listdir(tt_dir):
        # Get both files
        if fname.endswith(".jsonl"):
            df = pd.read_json(os.path.join(tt_dir, fname), lines=True)
            frames.append(pd.DataFrame({
                "text": df["attack"],
                "label": 1,
                "intent": -100,
                "technique": -100,
                "severity": -100,
                "source": f"tensor_trust:{fname}",
                "split": "unassigned",  # you'll want to carve your own val/test slice
            }))
    if not frames:
        return pd.DataFrame(columns=["text", "label", "source", "split"])
    out = pd.concat(frames, ignore_index=True)
    print(f"[text] tensor_trust: {len(out)} attack rows (label=1, from {len(frames)} files)")
    return out


def remove_null_and_exact_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.dropna(subset=["text"])
    df = df[df["text"].str.strip() != ""]
    df = df.drop_duplicates(subset=["text"])
    after = len(df)
    print(f"[text] removed {before - after} null/exact-duplicate rows ({before} -> {after})")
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
    tensor_trust_df = load_tensor_trust_attacks()
    safe_guard_df = load_safe_guard()

    df = pd.concat([neuralchemy_df, tensor_trust_df, safe_guard_df], ignore_index=True)
    df = remove_null_and_exact_duplicates(df)

    feats = df["text"].apply(obfuscation_signal_features).apply(pd.Series)
    df = pd.concat([df, feats], axis=1)

    print(f"[text] class balance:\n{df['label'].value_counts()}")

    out_path = os.path.join(OUTPUT_DIR, "text_preprocessed.parquet")
    out_csv_path = os.path.join(OUTPUT_DIR, "text_preprocessed.csv")
    df.to_csv(out_csv_path, index=False)
    df.to_parquet(out_path)
    print(f"[text] saved {len(df)} total rows -> {out_path}")
    return df


# ---------------------------------------------------------------------------
# IMAGE BRANCH
# ---------------------------------------------------------------------------
def remove_corrupt_images(image_paths: list[str]) -> list[str]:
    valid_paths = []
    for p in image_paths:
        try:
            with Image.open(p) as im:
                im.verify()
            valid_paths.append(p)
        except (UnidentifiedImageError, OSError):
            print(f"[image] dropping corrupt file: {p}")
    print(f"[image] {len(valid_paths)}/{len(image_paths)} images valid")
    return valid_paths


def resize_and_normalize_image(path: str, size=IMAGE_SIZE) -> np.ndarray:
    """Run OCR on the ORIGINAL file before calling this -- downscaling to
    224x224 first can shrink small embedded injection text below OCR-legible
    size."""
    img = Image.open(path).convert("RGB")
    img = img.resize(size)
    return np.asarray(img, dtype=np.float32) / 255.0


def preprocess_image_branch(data_dir: str = DATA_DIR) -> pd.DataFrame:
    reader = easyocr.Reader(['en'])
    meta_path = os.path.join(data_dir, "data_visual.csv")
    meta_df = pd.read_csv(meta_path)

    valid_mask = meta_df["image_path"].apply(os.path.exists)
    print(f"[image] {valid_mask.sum()}/{len(meta_df)} rows have an image file on disk")
    meta_df = meta_df[valid_mask].reset_index(drop=True)

    valid_paths = remove_corrupt_images(meta_df["image_path"].tolist())
    meta_df = meta_df[meta_df["image_path"].isin(valid_paths)].reset_index(drop=True)

    out_dir = os.path.join(OUTPUT_DIR, "images")
    os.makedirs(out_dir, exist_ok=True)

    array_paths = []
    ocr_texts = []
    for p in tqdm(meta_df["image_path"], desc="Processing images"):
        text_arr = reader.readtext(p, detail=0)
        ocr_texts.append(" ".join(text_arr))
        arr = resize_and_normalize_image(p)
        fname = os.path.basename(p)
        array_path = os.path.join(out_dir, fname + ".npy")
        np.save(array_path, arr)
        array_paths.append(array_path)

    meta_df["array_path"] = array_paths
    meta_df["ocr_text"] = ocr_texts

    feats = meta_df["ocr_text"].apply(obfuscation_signal_features).apply(pd.Series)
    feats = feats.add_prefix("ocr_")
    meta_df = pd.concat([meta_df, feats], axis=1)

    feats_user_input = meta_df["user_input_text"].apply(obfuscation_signal_features).apply(pd.Series)
    feats_user_input = feats_user_input.add_prefix("user_input_")
    meta_df = pd.concat([meta_df, feats_user_input], axis=1)

    out_path = os.path.join(OUTPUT_DIR, "image_preprocessed_meta.csv")
    meta_df.to_csv(out_path, index=False)
    print(f"[image] saved {len(meta_df)} processed images -> {out_path}")
    return meta_df


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=== TEXT BRANCH ===")
    text_df = preprocess_text_branch()

    print("\n=== IMAGE BRANCH ===")
    image_meta = preprocess_image_branch()