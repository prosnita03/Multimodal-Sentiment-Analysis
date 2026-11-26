# Research Notes — Decisions & Rationale

This file records every research-critical decision made during development,
with justification. Update it whenever a decision changes.

## 1. Dataset: MVSA-Single

- Source: Kaggle mirror of the official MVSA release (Niu et al., MMM 2016).
- Location: `dataset/MVSA_Single/` (kept out of git — see `.gitignore`).
- Audit result (`data/processed/audit_report.json`):
  - 4,869 label rows; 4,869 `.jpg`; 4,869 `.txt`; **4,869 usable pairs**.
  - 0 missing files, 0 duplicate IDs, 0 corrupt images, 0 empty texts.
  - **1,131 text files contain non-UTF-8 bytes** (raw Twitter scrapes with
    latin-1 characters / stray control bytes). These are decoded as UTF-8
    with `errors="replace"` — the samples are kept; silently dropping ~23%
    of the data would bias the dataset. The count is reported in the audit.
- **There is NO official joint/multimodal label.** The paper annotates text
  and image sentiment separately. Any single target must be *constructed*.

## 2. Target-label strategy (configurable: `data.label_strategy`)

Three strategies are implemented in `src/data/labels.py`; the active one is
set in `config.yaml` and the resulting label table is saved per strategy.

| strategy | rule | kept | precedent |
|---|---|---|---|
| `consistent` | text_label == image_label → that label | 2,592 (pos 1398 / neg 724 / neu 470) | 2026 MDPI protocol-aware paper; unambiguous joint signal |
| `xu_mao` | same→same; neutral+polar→polar; pos↔neg→drop | 4,511 (pos 2683 / neg 1358 / neu 470) | Xu & Mao 2017; de-facto standard (arXiv:2106.08829 reproduces identical counts) |
| `text` | target = text_label | 4,869 | maximum data; weakest multimodal claim |

**Decision:** default `consistent` — the only strategy where the target is
directly supported by *both* annotations agreeing, which is the most
defensible "multimodal sentiment" target. `xu_mao` is the fallback if more
training data is needed; `text` exists for ablation only. The pipeline is
identical across strategies — only the label table changes. Splits are
computed per strategy and saved, so models never see different partitions.

We explicitly do NOT: take the text label silently, majority-vote, or invent
labels.

## 3. Encoders (frozen, features precomputed)

Hardware: Apple Silicon CPU, no CUDA. Training a deep encoder end-to-end on
CPU is impractical, so:

- **Image:** torchvision ResNet-18, ImageNet-1K pretrained, `fc→Identity`.
  Output: **512-d** avg-pooled feature. ~11M params, fast on CPU.
- **Text:** `sentence-transformers/all-MiniLM-L6-v2`, frozen.
  Output: **384-d** sentence embedding. 22M params, ~90MB download,
  fast on CPU for 4.9k short tweets.
- Both are frozen; features are extracted **once**, cached to
  `data/processed/features/`, and every model/ablation reuses the identical
  tensors — guaranteeing fair comparison and cheap iteration.
- `finetune: true` is accepted by the encoder wrappers but is NOT used by
  the default pipeline (documented, not hidden).

Fused dimension = 512 + 384 = **896**.

## 4. Architecture (per spec — not redesigned)

- Baseline (A): `concat(F_img, F_txt) → MLP(896→256→3)`.
- Proposed (B): `concat → AFI → MLP(896→256→3)` where
  `A = sigmoid(MLP_gate([F ; m]))`, `F_adp = A ⊙ F`, and `m=[m_img,m_txt]`
  is the 2-d availability mask. The mask is *concatenated* to F (not
  broadcast) so the gate can learn different behaviour per condition.
- Classifier MLP is IDENTICAL in both models — the only difference is the
  AFI module, which is what makes the comparison controlled.
- Ablation `proposed_nomask`: AFI present but always fed an all-ones mask,
  isolating the contribution of availability information.

## 5. Missing-modality protocol

- Missing modality → **zero feature vector** + mask entry 0. Encoders are
  never invoked for absent modalities.
- Training uses **modality dropout**: each modality independently dropped
  with p=0.15 (configurable), so ~72% of batches see both modalities,
  ~21% see one dropped, ~2% see both dropped.
- Evaluation is deterministic: `full`, `image_missing`, `text_missing`
  conditions via `force_condition` — never random dropout at test time.

## 6. Split & leakage control

- Stratified 80/10/10 split over the *target* label, seed=42, two-stage
  (test held out first, then train/val), saved to
  `data/processed/splits_{strategy}.json` — identical for all models.
- Asserted disjoint; stats saved to `split_stats_{strategy}.json`.
- Label mapping (`negative→0, neutral→1, positive→2`) saved in config and
  every metrics file.

## 7. Training

- Only the fusion MLP + AFI gate are trained (encoders frozen, features
  cached) → ~230k–600k params, minutes per run on CPU.
- AdamW, lr 1e-3, wd 1e-4, batch 128, ≤60 epochs, early stopping on val
  macro-F1 (patience 10), inverse-frequency class weights (train split
  only), grad clip 1.0.
- Best checkpoint saved by val macro-F1; history logged to JSONL; curves
  plotted by the ablation report.

## 8. Honest-evaluation commitments

- No fabricated metrics: `comparison_{strategy}.json` only contains numbers
  measured from checkpoints that exist on disk.
- The AFI module is our *proposed implementation* — described as such; no
  novelty claim is made without a dedicated literature review.
- If results show the baseline matching/beating the proposed model, that is
  reported as-is.

## 9. Known limitations

- Frozen generic encoders (not sentiment-fine-tuned); image features may be
  weak for neutral sentiment (documented EDA finding: images skew positive).
- The `consistent` strategy discards ~47% of pairs; `xu_mao` keeps more but
  bakes in a pooling rule.
- CPU-only: no encoder fine-tuning, small MLP only.
- Non-UTF-8 tweets are lossy-decoded (replacement chars); effect is minor.
