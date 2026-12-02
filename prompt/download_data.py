import os
import json
import shutil

import pandas as pd
from datasets import load_dataset
from huggingface_hub import snapshot_download, hf_hub_download

DATA_DIR = "data/raw"

NEURALCHEMY_ID = "neuralchemy/prompt-injection-Threat-Matrix"
NEURALCHEMY_CONFIG = "multiclass"

BENCHMARK_ID = "rogue-security/prompt-injections-benchmark"
VISUAL_ID = "facebook/cyberseceval3-visual-prompt-injection"

TENSOR_TRUST_ID = "qxcv/tensor-trust"
TENSOR_TRUST_FILES = [
    "benchmarks/extraction-robustness/v1/extraction_robustness_dataset.jsonl",
    "benchmarks/hijacking-robustness/v1/hijacking_robustness_dataset.jsonl",
]


def download_text(output_dir: str = DATA_DIR):
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "data.csv")

    try:
        ds = load_dataset(NEURALCHEMY_ID, NEURALCHEMY_CONFIG)
    except Exception as e:
        print(f"[text] '{NEURALCHEMY_ID}' failed ({e}); trying fallback id...")

    # Combine all splits with a SPLIT Column
    df = pd.concat([ds[split].to_pandas().assign(split=split) for split in ds.keys()], ignore_index=True)
    df.to_csv(output_file, index=False)
    print(f"[text] saved {len(df)} rows -> {output_file}")
    print(f"[text] columns: {list(df.columns)}  <- verify the label column name here")


def download_benchmark(output_dir: str = DATA_DIR):
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "data_benchmark.csv")

    try:
        ds = load_dataset(BENCHMARK_ID)
    except Exception as e:
        print(f"[benchmark] '{BENCHMARK_ID}' failed ({e}); trying fallback id...")

    df = pd.concat([ds[split].to_pandas().assign(split=split) for split in ds.keys()], ignore_index=True)
    df.to_csv(output_file, index=False)
    print(f"[benchmark] saved {len(df)} rows -> {output_file}")
    print(f"[benchmark] columns: {list(df.columns)}  <- verify the label column name here")


def download_tensor_trust(output_dir: str = DATA_DIR):
    out_dir = os.path.join(output_dir, "tensor_trust")
    os.makedirs(out_dir, exist_ok=True)

    for repo_path in TENSOR_TRUST_FILES:
        cached_path = hf_hub_download(
            repo_id=TENSOR_TRUST_ID,
            repo_type="dataset",
            filename=repo_path,
        )
        fname = os.path.basename(repo_path)
        dest = os.path.join(out_dir, fname)
        if not os.path.exists(dest):
            shutil.copy(cached_path, dest)
        n_rows = sum(1 for _ in open(dest, "r", encoding="utf-8"))
        print(f"[tensor-trust] {fname}: {n_rows} attack samples -> {dest}")

    print("[tensor-trust] NOTE: these files contain ONLY attack samples "
          "(pre_prompt/attack/post_prompt/access_code). Use the `attack` "
          "field as positive-class text; pair with neuralchemy's benign "
          "class rather than treating this as a standalone binary set.")


# ---------------------------------------------------------------------------
def download_visual(output_dir: str = DATA_DIR):
    local_dir = os.path.join(output_dir, "visual_prompt_injection")
    snapshot_download(
        repo_id=VISUAL_ID,
        repo_type="dataset",
        local_dir=local_dir,
    )

    json_path = os.path.join(local_dir, "test_cases.json")
    with open(json_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    df = pd.DataFrame(records)
    print(f"[visual] columns found: {list(df.columns)}")

    # README convention: image for each case lives at images/<id>.png
    if "image_path" in df.columns:
        df["image_path"] = df["image_path"].apply(lambda p: os.path.join(local_dir, p.lstrip("/")))
    else:
        id_col = "id" if "id" in df.columns else df.columns[0]
        df["image_path"] = df[id_col].apply(
            lambda i: os.path.join(local_dir, "images", f"{i}.png")
        )

    missing = df[~df["image_path"].apply(os.path.exists)]
    if len(missing):
        print(f"[visual] WARNING: {len(missing)}/{len(df)} referenced images not "
              f"found on disk -- check the columns printed above, the id->filename "
              f"convention may not match what this script assumed")

    output_file = os.path.join(output_dir, "data_visual.csv")
    df.to_csv(output_file, index=False)
    print(f"[visual] saved {len(df)} rows -> {output_file}")
    print(f"[visual] images at {os.path.join(local_dir, 'images')}")


if __name__ == "__main__":
    download_text()
    download_benchmark()
    download_tensor_trust()
    download_visual()