# Multimodal Sentiment Analysis
## Missing-Modality-Aware Adaptive Feature Importance

[![tests](https://img.shields.io/badge/tests-22%20passing-brightgreen)]()
[![python](https://img.shields.io/badge/python-3.11%2B-blue)]()
[![license](https://img.shields.io/badge/license-MIT-lightgrey)]()

A reproducible research project investigating whether a lightweight
**Adaptive Feature Importance (AFI)** module can improve multimodal tweet
sentiment prediction — and degrade more gracefully — when one modality
(image or text) is missing at inference time.

**Dataset:** [MVSA-Single](https://www.kaggle.com/datasets/vincemarcs/mvsasingle) — 4,869 Twitter image–text pairs with *separate* text and image sentiment annotations.

---

## The research problem

Multimodal sentiment models assume both modalities are present at inference.
In practice, one may be absent. We ask:

> Can a feature-wise importance gate conditioned on an explicit
> modality-availability mask maintain performance when a modality is
> missing, without hurting full-modality accuracy?

Two models are compared under identical conditions:

| | Model A — Baseline | Model B — Proposed (AFI) |
|---|---|---|
| Pipeline | `concat(F_img, F_txt) → MLP → logits` | `concat → AFI(F, mask) → MLP → logits` |
| Parameters | 230,403 | 690,819 |

---

## Results (measured, not fabricated)

Label strategy: `consistent` · test split n=260 · macro-F1 is the primary metric.

| Model | Condition | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---|---|---|
| Baseline | full | .7038 | .6369 | .6901 |
| Baseline | image missing | .7192 | .6903 | .7244 |
| Baseline | text missing | .6346 | .5611 | .6128 |
| **Proposed** | full | **.7115** | **.6547** | .7025 |
| Proposed | image missing | .7038 | .6676 | .7077 |
| Proposed | text missing | .5808 | .5187 | .5704 |
| Prop. w/o mask | full | .6923 | .6422 | .6864 |
| Prop. w/o mask | image missing | .7192 | .6885 | .7220 |
| Prop. w/o mask | text missing | .5692 | .5261 | .5696 |

**Honest takeaway:** AFI slightly improves full-modality performance but
underperforms the baseline under missing-modality conditions *on the test
split*. On the validation split the ordering reverses (proposed wins all
three conditions) — with n=260 the difference is within noise. Gate analysis
shows the model learns a strong text preference (mean image-block gate ≈0.40
vs text-block ≈0.90), which is rational given weak generic image features —
but leaves little signal when text is absent. See `docs/research_notes.md`
for the full decision log and `outputs/metrics/comparison_consistent.json`
for every measured number.

---

## Architecture

```
 Image ──[ResNet-18, frozen, 512-d]──► F_img ─┐
                                             ├─ concat (896-d) ─┬─► MLP ─► logits     (Baseline)
 Text ──[all-MiniLM-L6-v2, frozen]──► F_txt ─┘                  └─► AFI(F, m) ─► MLP ─► logits  (Proposed)
```

**AFI equations** (`src/models/adaptive_feature_importance.py`):

```
G     = MLP_gate([F ; m])        # m = [m_img, m_txt] ∈ {0,1}²
A     = sigmoid(G)               # per-feature importance ∈ (0,1)
F_adp = A ⊙ F                    # gated fused representation
```

**Missing modality** = zero feature vector + mask flag `0`. Encoders are
never invoked for absent inputs. Training uses modality dropout
(p = 0.15 per modality); evaluation uses deterministic conditions:
`full`, `image_missing`, `text_missing`.

---

## The label caveat (important)

MVSA-Single has **no official joint label** — each pair carries separate
text and image annotations, and they agree only **53.3%** of the time.
The target label is therefore *constructed*, and the strategy is
configurable via `config.yaml → data.label_strategy`:

| strategy | rule | samples | rationale |
|---|---|---|---|
| `consistent` *(default)* | keep pairs where text & image labels agree | 2,592 | only unambiguous joint signal |
| `xu_mao` | Xu & Mao (2017) pooling rule | 4,511 | most widely used protocol |
| `text` | text label is target | 4,869 | max data, weakest multimodal claim |

We explicitly do **not** majority-vote, average, or silently take one
modality's label. See `docs/eda_report.md` for the full audit.

---

## Quickstart

```bash
pip install -r requirements.txt
```

Place the dataset at `dataset/MVSA_Single/` (see `data/README.md`), then:

```bash
# 1 · Audit + EDA  →  data/processed/, docs/eda_report.md, outputs/figures/
python -m src.data.data_audit
python -m src.data.eda

# 2 · Train        →  features extracted once & cached; ~1 min/model on CPU
python -m src.training.train --model all          # baseline + proposed
python -m src.training.train --model proposed_nomask   # mask ablation

# 3 · Evaluate     →  outputs/metrics/comparison_*.json + figures
python -m src.evaluation.run

# 4 · Tests
pytest tests/                                     # 22 tests
```

### Interactive demo (website)

```bash
uvicorn app.server:app --host 0.0.0.0 --port 8000
# open http://localhost:8000
```

Live inference with image upload, all three modality conditions, class
probabilities, and an AFI gate explorer — plus the full measured results
dashboard. (A Streamlit version also exists: `streamlit run app/streamlit_app.py`.)

### Single prediction (CLI)

```bash
python -m src.inference.cli \
  --checkpoint outputs/checkpoints/consistent_proposed_best.pt \
  --image photo.jpg --text "lovely day!"
```

---

## Project structure

```
config.yaml              all hyperparameters, paths, label strategy
requirements.txt

src/data/                audit · label parsing/strategies · splits ·
                         feature caching · dataset · EDA
src/models/              image/text encoders · baseline · AFI · proposed
src/training/            trainer (early stopping, class weights) · train CLI
src/evaluation/          metrics · per-condition eval · ablation report
src/inference/           Predictor + CLI

app/                     FastAPI backend + static website (primary demo)
                         streamlit_app.py (alternative demo)
tests/                   pytest suite
docs/                    research_notes.md · eda_report.md
data/processed/          audit tables, splits, cached features  [gitignored]
outputs/                 checkpoints, logs, metrics, figures     [gitignored]
dataset/                 raw MVSA-Single                          [gitignored]
```

---

## Reproducibility

- Fixed seed (42) everywhere; deterministic cuDNN settings.
- Stratified 80/10/10 split saved to `data/processed/splits_{strategy}.json`
  — **identical for every model and ablation** (no leakage, no re-splitting).
- Frozen encoder features extracted once over all usable IDs and cached;
  every run reuses the same tensors.
- Checkpoints selected by validation macro-F1; test data never touched in
  training or model selection.
- Every metrics file records the run name, condition, split, and n.

## Limitations

- Frozen *generic* encoders — not sentiment-fine-tuned; image features are
  weakly sentiment-informative (images skew positive in this dataset).
- `consistent` discards ~47% of pairs; classes are imbalanced (positive-heavy).
- CPU-only: only the fusion head trains; encoder fine-tuning not exercised.
- n=260 test split → small-sample variance is material; treat ±0.03 F1 as noise.
- AFI is our *proposed implementation* — no global-novelty claim is made.

## Documentation

| File | Contents |
|---|---|
| `docs/research_notes.md` | every research-critical decision + rationale |
| `docs/eda_report.md` | dataset audit, distributions, label-combination table |
| `outputs/metrics/comparison_*.json` | all measured results |
| `outputs/figures/` | EDA plots, training curves, comparison charts |
