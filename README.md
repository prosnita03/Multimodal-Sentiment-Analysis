# Multimodal Sentiment Analysis with Missing-Modality-Aware Adaptive Feature Importance

A reproducible research project on **MVSA-Single**: can a lightweight
*Adaptive Feature Importance* (AFI) module improve 3-class sentiment
prediction when one modality (image or text) is missing at inference time,
while preserving full-modality performance?

## Research problem

Multimodal sentiment analysis fuses image and text. In deployment, one
modality may be absent. We compare:

- **Model A — Baseline:** `concat(F_img, F_txt) → MLP → sentiment`
- **Model B — Proposed:** `concat(F_img, F_txt) → AFI(F, mask) → MLP → sentiment`

where the AFI module learns per-feature importance weights conditioned on an
explicit modality-availability mask.

## Dataset & the label caveat (read this first)

MVSA-Single contains **4,869 image–text tweet pairs**, each annotated with
**two separate labels** — one for the text, one for the image
(`negative / neutral / positive`). **There is no official joint label.**
Label agreement is only **53.3%**; images skew positive regardless of text
sentiment (see `docs/eda_report.md`).

We therefore made the target-label strategy **configurable**
(`config.yaml → data.label_strategy`) and documented the options in
`docs/research_notes.md`:

| strategy | rule | samples |
|---|---|---|
| `consistent` (default) | keep pairs where text & image labels agree | 2,592 |
| `xu_mao` | Xu & Mao (2017) pooling rule (neutral+polar→polar, conflicts dropped) | 4,511 |
| `text` | text label is target | 4,869 |

The pipeline is identical for all strategies; only the label table changes.

## Architecture

```
Image --[ResNet-18, frozen, 512-d]--> F_img ─┐
                                            ├─ concat (896-d) ─┬─> MLP ─> logits   (Baseline)
Text  --[all-MiniLM-L6-v2, frozen, 384-d]--> F_txt ┘                └─> AFI(F,mask) ─> MLP ─> logits (Proposed)
```

AFI equations:

```
G     = MLP_gate([F ; m])        # m = [m_img, m_txt] ∈ {0,1}²
A     = sigmoid(G)               # per-feature importance ∈ (0,1)
F_adp = A ⊙ F
```

Missing modality = **zero feature vector** + mask flag `0`; encoders are
never run on absent inputs. Training uses modality dropout (p=0.15 per
modality, configurable); evaluation uses deterministic conditions:
`full`, `image_missing`, `text_missing`.

## Project layout

```
config.yaml              all hyperparameters, paths, label strategy
requirements.txt
src/data/                audit, label parsing/strategies, splits, feature cache, EDA
src/models/              image/text encoders, baseline, AFI, proposed model
src/training/            trainer (early stopping, class weights, checkpointing)
src/evaluation/          metrics, per-condition eval, ablation + report figures
src/inference/           Predictor + CLI for single predictions
app/streamlit_app.py     interactive demo (all 3 modality conditions)
tests/                   pytest suite (22 tests)
docs/                    research_notes.md, eda_report.md
data/processed/          audit tables, splits, cached features (gitignored)
outputs/                 checkpoints, logs, metrics, figures (gitignored)
dataset/MVSA_Single/     raw data (gitignored)
```

## Setup

```bash
pip install -r requirements.txt
# dataset is already at dataset/MVSA_Single (or edit paths.raw_data_dir)
```

## Workflow

```bash
# 1. Audit + EDA (independent of training)
python -m src.data.data_audit     # -> data/processed/audit_report.json
python -m src.data.eda            # -> docs/eda_report.md + figures

# 2. Train (features are extracted once and cached, then reused)
python -m src.training.train --model all        # baseline + proposed
# or a single model / ablation:
python -m src.training.train --model baseline
python -m src.training.train --model proposed_nomask

# 3. Evaluate all conditions + ablations + figures
python -m src.evaluation.run      # -> outputs/metrics/comparison_*.json

# 4. Single prediction
python -m src.inference.cli --checkpoint outputs/checkpoints/consistent_proposed_best.pt \
    --image img.jpg --text "lovely day!"

# 5. Interactive demo
streamlit run app/streamlit_app.py

# 6. Tests
pytest tests/
```

To switch label strategy, edit `data.label_strategy` in `config.yaml` and
re-run training — splits and label tables are regenerated per strategy.

## Evaluation protocol

Both models are evaluated on the **identical test split** under three
conditions (image+text / text-only / image-only). Reported metrics:
accuracy, macro-F1 (primary — classes are imbalanced), weighted-F1,
precision, recall, confusion matrices. All numbers in
`outputs/metrics/comparison_{strategy}.json` are **measured**, never
pre-filled.

## Limitations

- Frozen generic encoders, not sentiment-fine-tuned.
- `consistent` discards ~47% of pairs; class balance is skewed positive.
- CPU-only training (fusion MLP only); encoder fine-tuning not exercised.
- The AFI module is a *proposed implementation*; no global-novelty claim.

See `docs/research_notes.md` for the full decision log.
