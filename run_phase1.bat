@echo off
REM Runs the whole Phase 1 pipeline in order (Windows). Add --quick to the python lines for a fast smoke test.
python scripts\01_prepare_data.py || exit /b 1
python scripts\02_train_classical.py || exit /b 1
python scripts\03_tune_models.py || exit /b 1
python scripts\04b_backprop_check.py || exit /b 1
python scripts\04_train_nn.py || exit /b 1
python scripts\05_finetune_transformer.py || exit /b 1
python scripts\06_explore_clusters.py || exit /b 1
python scripts\07_evasion_test.py || exit /b 1
python scripts\08_evaluate.py || exit /b 1
echo Done. Start the demo with: streamlit run app\streamlit_app.py
