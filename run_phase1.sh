#!/usr/bin/env bash
# Runs the whole Phase 1 pipeline in order. Add --quick to the python lines for a fast smoke test.
set -e
python scripts/01_prepare_data.py
python scripts/02_train_classical.py
python scripts/03_tune_models.py
python scripts/04b_backprop_check.py
python scripts/04_train_nn.py
python scripts/05_finetune_transformer.py   # needs a GPU for reasonable speed; downloads ~500 MB
python scripts/06_explore_clusters.py
python scripts/07_evasion_test.py
python scripts/08_evaluate.py
echo "Done. Start the demo with: streamlit run app/streamlit_app.py"
