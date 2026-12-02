# PromptShield

Prompt-injection detection that goes beyond binary accuracy. PromptShield uses a **shared BERT backbone with multiple heads** (intent, attack technique, severity) and extends to a **multimodal fusion model** (typed text + OCR text + image) to catch injections hidden inside images.

> Capstone project. Full write-up is in [`docs/`](docs/).

## Highlights

- **Multi-head text model** – `bert-base-uncased` backbone with auxiliary heads for intent, technique and severity, plus an obfuscation-feature branch (base64 / hex escapes, non-ASCII ratio, all-caps ratio, normalization delta).
- **Raw-text preprocessing by design** – aggressive NLP cleaning would destroy the adversarial signal, so the pipeline keeps raw text, removes only nulls and exact duplicates, and computes obfuscation signals as separate features.
- **Multimodal fusion** – EfficientNet image branch + BERT text branch with attention-based fusion, trained in three stages (image warm-up → fusion only → gentle joint fine-tune).
- **Matched attack twins** – synthetic image dataset where malicious and benign images are built the same way, so the model can't cheat on image style.
- **Benchmarking** – evaluation on an external prompt-injection benchmark and on CyberSecEval3 visual prompt injection (eval only, never trained on).

## Repository structure

```
PromptShield/
├── prompt/
│   ├── download_data.py                    # Step 1: download datasets from Hugging Face
│   ├── preprocess.py                       # Step 2: text + image preprocessing
│   ├── preprocessImages.ipynb              # Step 2b: image preprocessing
│   ├── image_dataset_builder_v2_1.ipynb    # Step 3: build the matched-twin image dataset
│   ├── combinePreprocessed.py              # Step 4: merge text/image rows into one fusion table
│   ├── multihead.ipynb                     # Step 5: train the multi-head text model
│   ├── multimodal_fusion_training_v2.ipynb # Step 6: train the multimodal fusion model
│   ├── preprocessBenchmark.py              # Step 7a: preprocess benchmark data
│   └── run_benchmark_new.ipynb             # Step 7b: run benchmark evaluation
├── docs/                                   # thesis, IEEE report, papers
├── requirements.txt
├── .gitignore
└── README.md
```

## Datasets

| Purpose | Source (Hugging Face) |
|---|---|
| Text training (binary + intent/technique/severity) | `neuralchemy/prompt-injection-Threat-Matrix` |
| External benchmark | `rogue-security/prompt-injections-benchmark` |
| Visual prompt injection (eval) | `facebook/cyberseceval3-visual-prompt-injection` |
| Extraction / hijacking robustness | `qxcv/tensor-trust` |
| Benign images | COCO 2017, DocVQA, InfographicVQA, TextVQA, DiffusionDB |

Datasets are **not** stored in this repo. `download_data.py` fetches them. Check each dataset's license before redistributing.

## Setup

```bash
git clone https://github.com/vinayak136/PromptShield.git
cd PromptShield

python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
```

Also required:
- **Tesseract OCR** (used by the image dataset builder). Windows: UB-Mannheim installer. Linux: `sudo apt install tesseract-ocr`. On Windows, set `TESSERACT_CMD` in the notebook to your install path.
- A **CUDA GPU** is strongly recommended for training (the notebooks fall back to CPU, slowly).
- **Gemini API key** (only if using the Gemini backend for the image dataset builder):
  ```bash
  # macOS/Linux
  export GEMINI_API_KEY="your-key"
  # Windows PowerShell
  $env:GEMINI_API_KEY="your-key"
  ```
  Or set `BACKEND = "local"` in the notebook to use `Qwen/Qwen2.5-1.5B-Instruct` instead (no API key needed).

## How to run

Run from inside the `prompt/` folder so that relative `data/...` paths resolve.

```bash
cd prompt
python download_data.py          # -> data/raw/
python preprocess.py             # -> data/preprocessed/
```

Then run the notebooks in order:

1. `preprocessImages.ipynb`
2. `image_dataset_builder_v2_1.ipynb` (tip: set `SCALE = 0.1` for a dry run first)
3. `python combinePreprocessed.py`
4. `multihead.ipynb` – trains the text model and saves a checkpoint to `newModelSaves/`
5. `multimodal_fusion_training_v2.ipynb` – loads that checkpoint and trains fusion
6. `python preprocessBenchmark.py`, then `run_benchmark_new.ipynb`

## Key configuration (text model)

| Setting | Value |
|---|---|
| Backbone | `bert-base-uncased` |
| Max length | 256 |
| Epochs | 5 |
| Batch size | 32 |
| LR (BERT / heads) | 2e-5 / 2e-3 |
| Auxiliary loss weight | 0.3 |
| Seed | 67 |

## Results

_Add your final numbers here (accuracy, F1, ROC-AUC, per-head results, benchmark results) or link to the relevant section of the thesis._

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Text multi-head | – | – | – |
| Multimodal fusion | – | – | – |

## Documentation

- [Capstone thesis (PDF)](docs/PromptShield_Capstone_Thesis.pdf) / [DOCX](docs/PromptShield_Capstone_Thesis.docx)
- [IEEE-style report](docs/PromptShield_Report_IEEE.pdf)
- [Shared-backbone multi-head paper](docs/Shared_Backbone_Multi_Head_Paper.pdf)
- [PromptInjection overview](docs/PromptInjection.pdf)

## Known limitations

- Trained weights and datasets are not included; you must regenerate them.
- Notebooks were developed on Windows; adjust paths (e.g. Tesseract) on other systems.
- Detection models can be bypassed by novel attacks; this is research code, not a production security guarantee.

## License

MIT – see [LICENSE](LICENSE).

## Author

<Vinayak Biswal> – <vinayakbiswal3@gmail.com>
