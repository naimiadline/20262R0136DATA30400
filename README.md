# Which Product Are These Reviews About? — DATA304 Final Project (2026 Fall)

Matching groups of five user reviews to the reviewed product among 50,000 catalog items.
**Final method:** multi-channel retrieval (BM25 + fine-tuned dense bi-encoder + category agreement) followed by a fine-tuned **DeBERTa-v3-base cross-encoder** reranker trained with a listwise learning-to-rank loss.
**Kaggle public Recall@10: 0.79383** (`submissions/2024320328_final.csv`).

## Pipeline

```
 5 reviews ─┬─► BM25 on product metadata (top-100) ─────────────┐
            ├─► BM25 on training-product reviews (top-50) ──────┤
            ├─► fine-tuned Contriever bi-encoder (top-100) ─────┼─► Stage 1: thresholded score fusion
            ├─► (dense review channel, weight 0) ───────────────┤      + category agreement term
            └─► review → category classifier ─┐                 │            │ top-50 candidates
 catalog ──────► product → category classifier ┴► agreement ───┘            ▼
                                                    DeBERTa-v3-base cross-encoder (listwise loss)
                                                    final score = z(CE) + 1.0 · z(stage 1)
                                                                 ▼
                                                        top-10 product IDs
```

| Step | Notebook | What it does | Hardware / time |
|---|---|---|---|
| 0 | `step0_data_checks.ipynb` | ID integrity, train/test overlap analysis, TF-IDF baseline | CPU, ~15 min |
| 1 | `step1_harness.ipynb` | fixed validation splits (A: unseen products, B: seen products), evaluation and Kaggle-estimate rule, TF-IDF + reviews | CPU, ~15 min |
| 2 | `step2_bm25.ipynb` | sparse-matrix BM25 (metadata and review indexes), tuning, fusion, candidate lists | CPU, ~40 min |
| 3 | `step3_dense.ipynb` | Contriever-msmarco fine-tuned with InfoNCE + BM25/dense hard negatives; 4-channel fusion | GPU, ~2.5 h |
| 4 | `step4_category.ipynb` | product and review category classifiers (500 leaves, 4 levels); category-agreement fusion term | GPU, ~30 min |
| 5 | `step5_cross_encoder.ipynb` | **final model**: DeBERTa-v3-base cross-encoder, listwise softmax loss, reranks stage-1 top-50 | GPU, ~8 h |
| 5 (ablation) | `step5_cross_encoder_seed2.ipynb`, `step5b_ensemble.ipynb` | second training seed and seed ensemble | GPU ~8 h + CPU 1 min |
| 6 (ablation) | `step6_lambdamart.ipynb` | LightGBM LambdaMART over 32 features, incl. robustness checks (cell 6b) | CPU, ~20 min |
| – | `case_study.ipynb` | success / failure examples for the report (prints reviews; outputs are kept empty in the repo) | CPU, ~1 min |

All GPU timings are for one NVIDIA L4 (24 GB), bf16.

## Results (Kaggle public leaderboard, Recall@10)

| Method | Kaggle |
|---|---|
| TF-IDF metadata only (Step 0/1) | 0.51707 |
| BM25 metadata only (Step 2) | 0.56873 |
| BM25 metadata + review index, calibrated fusion (Step 2) | 0.62433 |
| Dense retrieval, fine-tuned Contriever, metadata only (Step 3) | 0.70208 |
| Dense + BM25 fusion (Step 3) | 0.75163 |
| + category agreement (Step 4) | 0.75324 |
| Cross-encoder only, β = 0 (Step 5) | 0.74327 |
| **Cross-encoder + stage 1, β = 1 (Step 5, final)** | **0.79383** |
| Two-seed cross-encoder ensemble (Step 5b, ablation) | 0.79021 |
| LambdaMART, all features (Step 6, ablation) | 0.77600 |
| LambdaMART without seen-product features (Step 6b, ablation) | 0.79423 |

## Setup

```bash
git clone https://github.com/naimiadline/20262R0136DATA30400.git
cd 20262R0136DATA30400
pip install -r requirements.txt
mkdir -p data   # copy the four competition files here:
                # catalog.json, train_gold.json, test_queries.json, category_taxonomy.txt
```

Saved outputs and trained checkpoints (about 2 GB, too large for GitHub) are on Google Drive and are downloaded automatically by `run_all.sh`:
**https://drive.google.com/drive/folders/1dMjM2Et9n1OX0sVujbe4v7Om8bMeXuGr** (folder `bigdata_final/data/step0_outputs … step6_outputs`).
To download them separately: `python scripts/download_outputs.py --data_dir data`.

## Reproducing the submission

```bash
bash run_all.sh            # quick   — CPU, ~5 min
bash run_all.sh rescore    # rescore — GPU, ~1.5 h
bash run_all.sh full       # full    — GPU, ~12 h (add --with-ablations for Steps 5b and 6)
```

* **quick** downloads the saved outputs, **rebuilds stage 1** for all 19,858 test queries from the saved retrieval outputs of Steps 2–4 (and checks it against Step 5's lists), re-ranks the top-50 with the saved cross-encoder scores and writes `submissions/2024320328_final.csv`. It reports how many rows match the submitted file (expected: 100%).
* **rescore** does the same but **recomputes every cross-encoder score** with the saved fine-tuned checkpoint (`step5_outputs/ckpt_test_deberta-v3-base/last`).
* **full** reruns every notebook in order from the raw data in a separate folder `data_full/` (all models are retrained), then writes `submissions_full/2024320328_final.csv`. GPU training is not bit-exact across hardware and library versions, so this reproduces the result within a small range rather than to the last query.

The notebooks can also be run one by one (Jupyter, SageMaker or Colab). Each reads `DATA_DIR` from the environment (default: the SageMaker path, the Colab Drive path, or `./data`) and writes to `DATA_DIR/stepN_outputs/`.

## Reproducibility details

* Seeds are fixed in every notebook (`random`, `numpy`, `torch`, `torch.cuda`: 42). The validation splits are stored in `step1_outputs/splits.json` and reused by all steps.
* Validation protocol: 2,000 queries whose product never appears in training (A) and 2,000 whose product has other reviews in the training index (B); hyperparameters are chosen on one half of each and reported on the other half.
* Models for test are retrained on all 20,000 training instances with the hyperparameters chosen on validation.

## Pretrained models and data (honor code)

* `facebook/contriever-msmarco` — BERT-base, contrastive pretraining on Wikipedia + CCNet, fine-tuned on MS MARCO (Bing queries over web passages). No Amazon data.
* `microsoft/deberta-v3-base` — pretrained language model only (Wikipedia, BookCorpus, OpenWebText, CC-Stories); no task fine-tuning, no Amazon data.
* Only the four provided files are used. Test reviews are used only as queries (allowed by the instructions).

## LLM usage

The pipeline makes **no** external LLM API calls, and no review text (or any summary of it) was sent to an external LLM service.
<!-- TODO (author): describe any AI assistance used while writing code or the report, as required by the course policy. -->

## Repository layout

```
README.md, requirements.txt, run_all.sh
scripts/download_outputs.py    download step outputs + checkpoints from Google Drive
scripts/reproduce_final.py     rebuild stage 1 and write the final submission (optionally rescore on GPU)
notebooks/                     step0 … step6 notebooks (executed versions, with their outputs)
```
