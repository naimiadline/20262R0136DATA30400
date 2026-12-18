#!/usr/bin/env bash
# Reproduce the final Kaggle submission (Recall@10 = 0.79383 on the public leaderboard).
#
#   bash run_all.sh            # quick   (CPU, ~5 min): download saved outputs, rebuild stage 1, re-rank with the
#                              #          saved cross-encoder scores, write submissions/2024320328_final.csv
#   bash run_all.sh rescore    # rescore (GPU, ~1.5 h): as quick, but recompute all cross-encoder scores with the
#                              #          saved fine-tuned checkpoint
#   bash run_all.sh full       # full    (GPU, ~12 h): rerun every notebook from the raw data (all training included)
#                              #          in a separate folder data_full/, then write the submission from it
#   bash run_all.sh full --with-ablations   # also run the Step 5b seed ensemble and Step 6 LambdaMART notebooks
#
# Requirements: pip install -r requirements.txt ; the four competition files in ./data (see README.md).
set -euo pipefail
MODE="${1:-quick}"
ABLATIONS="${2:-}"
STUDENT_ID=2024320328
cd "$(dirname "$0")"

for f in catalog.json train_gold.json test_queries.json category_taxonomy.txt; do
  [ -f "data/$f" ] || { echo "missing data/$f — put the four competition files in ./data (see README.md)"; exit 1; }
done

run_nb () {   # execute a notebook in place, with DATA_DIR pointing at $1
  local data_dir="$1" nb="$2"
  echo "=== $(date '+%H:%M:%S') running $nb (DATA_DIR=$data_dir)"
  DATA_DIR="$(realpath "$data_dir")" jupyter nbconvert --to notebook --execute --inplace \
      --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 "notebooks/$nb"
}

case "$MODE" in
  quick)
    python scripts/download_outputs.py --data_dir data
    python scripts/reproduce_final.py --data_dir data --student_id "$STUDENT_ID"
    ;;
  rescore)
    python scripts/download_outputs.py --data_dir data
    python scripts/reproduce_final.py --data_dir data --student_id "$STUDENT_ID" --rescore
    ;;
  full)
    # Fresh folder with only the raw data, so nothing is reused from the downloaded outputs.
    mkdir -p data_full
    for f in catalog.json train_gold.json test_queries.json category_taxonomy.txt; do
      ln -sf "$(realpath data/$f)" "data_full/$f"
    done
    run_nb data_full step0_data_checks.ipynb      # data checks, TF-IDF baseline           (CPU ~15 min)
    run_nb data_full step1_harness.ipynb          # validation splits, estimate rule       (CPU ~15 min)
    run_nb data_full step2_bm25.ipynb             # BM25 (meta + reviews), candidate lists (CPU ~40 min)
    run_nb data_full step3_dense.ipynb            # fine-tuned Contriever bi-encoder       (GPU ~2.5 h)
    run_nb data_full step4_category.ipynb         # category classifiers + fusion         (GPU ~30 min)
    run_nb data_full step5_cross_encoder.ipynb    # DeBERTa-v3 cross-encoder (final)       (GPU ~8 h)
    if [ "$ABLATIONS" = "--with-ablations" ]; then
      run_nb data_full step5_cross_encoder_seed2.ipynb   # second seed                    (GPU ~8 h)
      run_nb data_full step5b_ensemble.ipynb             # seed ensemble (ablation)       (CPU 1 min)
      run_nb data_full step6_lambdamart.ipynb            # LambdaMART (ablation)          (CPU ~20 min)
    fi
    python scripts/reproduce_final.py --data_dir data_full --student_id "$STUDENT_ID" --out_dir submissions_full
    ;;
  *)
    echo "usage: bash run_all.sh [quick|rescore|full] [--with-ablations]"; exit 1 ;;
esac
