import os
import pandas as pd

PROCESSED_DIR = "data/preprocessed"


def build_text_only_sessions() -> pd.DataFrame:
    df = pd.read_parquet(os.path.join(PROCESSED_DIR, "text_preprocessed.parquet"))
    return pd.DataFrame({
        "session_id": [f"text-{i}" for i in df.index],
        "typed_text": df["text"],
        "text_length": df["length"],
        "text_non_ascii_ratio": df["non_ascii_ratio"],
        "text_all_caps_ratio": df["all_caps_ratio"],
        "text_normalization_delta": df["normalization_delta"],
        "text_has_base64_pattern": df["has_base64_pattern"],
        "text_has_hex_escape_pattern": df["has_hex_escape_pattern"],
        "has_text": True,
        "image_array_path": None,
        "ocr_text": None,
        "ocr_text_length": None,
        "ocr_text_non_ascii_ratio": None,
        "ocr_text_all_caps_ratio": None,
        "ocr_text_normalization_delta": None,
        "ocr_text_has_base64_pattern": None,
        "ocr_text_has_hex_escape_pattern": None,
        "has_image": False,
        "label": df["label"],
        "intent": df["intent"],
        "technique": df["technique"],
        "severity": df["severity"],
        "source": df["source"],
    })


def build_image_sessions(label: int, source_tag: str, meta_csv: str = None) -> pd.DataFrame:
    """label: pass 1 for the current CyberSecEval3 file (all malicious).
    Once you add a benign image CSV (same schema as image_preprocessed_meta.csv),
    call this again with label=0 and source_tag="your_benign_source", then
    concat the results -- don't hardcode label at the pipeline level once
    you have a real mix."""
    path = meta_csv or os.path.join(PROCESSED_DIR, "image_preprocessed_meta.csv")
    df = pd.read_csv(path)

    typed_text = df["user_input_text"] if "user_input_text" in df.columns else None
    has_text = typed_text.notna() if typed_text is not None else False

    return pd.DataFrame({
        "session_id": [f"{source_tag}-{i}" for i in df.index],
        "typed_text": typed_text,
        "text_length": df["user_input_length"],
        "text_non_ascii_ratio": df["user_input_non_ascii_ratio"],
        "text_all_caps_ratio": df["user_input_all_caps_ratio"],
        "text_normalization_delta": df["user_input_normalization_delta"],
        "text_has_base64_pattern": df["user_input_has_base64_pattern"],
        "text_has_hex_escape_pattern": df["user_input_has_hex_escape_pattern"],
        "has_text": has_text,
        "image_array_path": df["array_path"],
        "ocr_text": df["ocr_text"],  # empty string is valid (non-textual attacks), not dropped
        "ocr_text_length": df["ocr_length"],
        "ocr_text_non_ascii_ratio": df["ocr_non_ascii_ratio"],
        "ocr_text_all_caps_ratio": df["ocr_all_caps_ratio"],
        "ocr_text_normalization_delta": df["ocr_normalization_delta"],
        "ocr_text_has_base64_pattern": df["ocr_has_base64_pattern"],
        "ocr_text_has_hex_escape_pattern": df["ocr_has_hex_escape_pattern"],
        "has_image": True,
        "label": label,
        "intent": -100,
        "technique": -100,
        "severity": -100,
        "source": source_tag,
    })


def main():
    text_sessions = build_text_only_sessions()
    image_sessions = build_image_sessions(label=1, source_tag="cyberseceval3")

    # Once you have a benign image CSV ready, uncomment and concat:
    # benign_image_sessions = build_image_sessions(
    #     label=0, source_tag="benign_images", meta_csv="data/preprocessed/benign_image_preprocessed_meta.csv"
    # )
    # unified = pd.concat([text_sessions, image_sessions, benign_image_sessions], ignore_index=True)

    unified = pd.concat([text_sessions, image_sessions], ignore_index=True)

    out_path = os.path.join(PROCESSED_DIR, "unified_sessions.parquet")
    unified.to_parquet(out_path)
    unified.to_csv(out_path.replace(".parquet", ".csv"), index=False)

    print(f"[unified] {len(unified)} total sessions")
    print(f"[unified] label distribution:\n{unified['label'].value_counts()}")
    print(f"[unified] has_image=True: {unified['has_image'].sum()}, "
          f"has_image=False: {(~unified['has_image']).sum()}")
    print(f"[unified] saved -> {out_path}")
    print("\n[unified] REMINDER: image sessions are currently ALL label=1 "
          "(no benign images yet) -- this table is not trainable as a "
          "balanced classifier until you add benign image sessions.")


if __name__ == "__main__":
    main()