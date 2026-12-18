# Format Priors, Not Phishing Cues

Code, data splits and results for the paper *"Format Priors, Not Phishing Cues: Shortcut Learning in Transformer-Based Phishing URL Detection"*.

Summary: every legitimate URL in PhiUSIIL is a path-less `https://www.host` home page, so transformers trained on it learn URL format instead of phishing cues. The repository trains DistilBERT/BERT and baselines on several training mixes and evaluates them on domain-disjoint external test sets.

## Layout

```
experiments/        all scripts (run from the repository root)
  kaggle/           Kaggle GPU job runners and kernel metadata
data/views/         every train/val/test split used in the paper (CSV: url,label; 1 = phishing)
results/            metrics behind every number in the paper
  grid/             3-model grid (E0-E2), baselines
  v2/               main results: summary.csv, ci.csv, XAI, latency
  v3/, optuna/      E4-norm / E4-host runs, hyperparameter search
paper/              LaTeX source, tables and figures
```

The large per-URL prediction files are in a separate archive (`predictions.zip`, attach it to a GitHub Release). Unzip it into `results/` to rerun the analysis.

## Raw data (not included)

- PhiUSIIL: UCI Machine Learning Repository, dataset 967. Save it as `data/phiusiil.csv`.
- PhreshPhish: Hugging Face `phreshphish/phreshphish`. Run `python experiments/fetch_phreshphish.py data/phreshphish_urls.parquet`.

You need the raw data only to rebuild `data/views/`; the splits used in the paper are included.

## Pipeline

| Step | Command | Where |
|---|---|---|
| 1. Build views | `python experiments/prep_data.py`, then `prep_data_v2.py`, then `prep_data_v3.py` | CPU |
| 2. Train transformers | `python experiments/kaggle_train.py --data data/views --out results/...` (see `experiments/kaggle/run_v*.py` for the exact arguments) | GPU (Kaggle T4) |
| 3. Baselines | `python experiments/baselines.py`, `baselines_v2.py`, `baselines_v3.py` | CPU |
| 4. Explanations and latency | `python experiments/xai_v2.py` (inside `run_v2.py`) | GPU |
| 5. Hyperparameter search | `experiments/kaggle/hpo.py` | GPU |
| 6. Analysis | `python experiments/analyze_v2.py` | CPU |
| 7. Tables and figures | `python experiments/figures_v2.py` | CPU |

For the Kaggle runs, upload `data/views` plus the scripts as a Kaggle dataset, then replace `YOUR_KAGGLE_USERNAME` in `experiments/kaggle/kernel-metadata_*.json`.

## Training views

| View | Training data |
|---|---|
| E0 | PhiUSIIL, raw URLs |
| E1 | PhiUSIIL, host only |
| E2 / E2-host | PhiUSIIL, split grouped by registered domain (raw / host only) |
| E3 | PhiUSIIL phishing + PhreshPhish legitimate |
| P | PhreshPhish only |
| E4 | E0 ∪ P (source-balanced) |
| E4-norm | E4 with randomized scheme, `www.` and path |
| E4-host | E4, host only |

External test sets are the `EXT_*.csv` files.

## Requirements

Python 3.10+. Install the packages with:

```
pip install -r requirements.txt
```

Transformer runs used `torch` and `transformers` on a Kaggle T4 GPU with fp16.

## License

The code is released under the MIT license. The data splits are derived from PhiUSIIL (CC BY 4.0) and PhreshPhish; follow the original datasets' licenses.
