# ScamShield: Hinglish-aware scam and phishing message detector (Phase 1)

Classifies an SMS/WhatsApp message as **safe**, **spam** or **scam**, names the scam type, and highlights the
suspicious words. Phase 1 = benchmark of ML model families + a fine-tuned multilingual transformer + a Streamlit demo.

> **Read this first: the dataset.** `data/hinglish_seed.csv` (600 rows) is a **synthetic starter set** generated from
> templates by `scripts/00_generate_seed_dataset.py`. It exists so the whole pipeline runs today. It is much easier than
> real messages, so **do not quote any score produced from it as a project result.** Collect real messages (see
> `docs/labeling_guide.md`), save them as `data/collected_hinglish.csv`, and re-run the pipeline. The scripts print a
> warning while only synthetic data is in use. If you are following the Hugging Face data plan in section 4b, you will NOT use the synthetic set at all.

## Folder layout
```
scamshield/        shared code: text normalisation, features, data, models, metrics, inference
scripts/           numbered steps 00-08 (run in order)
app/               Streamlit demo
data/              hinglish_seed.csv (shipped), collected_hinglish.csv (yours), raw/ and processed/ (generated)
docs/              labeling_guide.md
tests/             pytest suite (python -m pytest tests -q)
models/, reports/  outputs (created by the scripts)
```

## 1. Setup (about 10 minutes)
Python 3.10-3.12.
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/macOS: source .venv/bin/activate)
# install PyTorch first, choosing your CUDA version at https://pytorch.org  (RTX 4060 PC: a CUDA build)
pip install -r requirements.txt
python -m pytest tests -q          # optional: 18 tests, should all pass
```

## 2. Train: step by step
Run from the project folder. Add `--quick` to steps 2-5 for a fast smoke test first.

| Step | Command | What it does | Main outputs |
|---|---|---|---|
| 1 | `python scripts/01_prepare_data.py` | Downloads the UCI SMS Spam Collection, merges it with the Hinglish data, groups near-duplicate messages, makes a group-aware 80/20 train/test split | `data/processed/*.csv` |
| 2 | `python scripts/02_train_classical.py` | **Part A:** multiple linear regression (MSE) vs logistic regression (cross-entropy). **Part B:** logistic regression, decision tree, Random Forest, SVM (linear and RBF), Bagging, AdaBoost, Gradient Boosting, Stacking, each with group-aware CV | `reports/benchmark.md`, `linear_vs_logistic.csv` |
| 3 | `python scripts/03_tune_models.py` | Grid Search and Random Search with group-aware CV; picks the best model by **CV** score, calibrates it if needed, saves it; also trains the scam-type model | `models/best_model.joblib`, `models/scam_type.joblib`, `reports/tuning.md` |
| 4 | `python scripts/04b_backprop_check.py` then `python scripts/04_train_nn.py` | Backprop from scratch checked against autograd; PyTorch MLP with ReLU/LeakyReLU/GELU/Tanh x SGD/Adam/RMSprop | `reports/nn_comparison.md`, `figures/nn_val_loss.png` |
| 5 | `python scripts/05_finetune_transformer.py` | Fine-tunes `distilbert-base-multilingual-cased` (downloads about 500 MB the first time). Run on the RTX 4060 PC | `models/transformer/`, `reports/transformer_results.csv` |
| 6 | `python scripts/06_explore_clusters.py` | PCA and t-SNE maps, K-Means on scam messages | `reports/figures/pca.png`, `tsne.png`, `cluster_report.md` |
| 7 | `python scripts/07_evasion_test.py` | Attacks the model with leetspeak, spaced/dotted letters, look-alike unicode, repeated characters | `reports/evasion.md` |
| 8 | `python scripts/08_evaluate.py` | Final report: per-slice metrics, confusion matrices, calibration, cost-based threshold, Hinglish vs English bias audit | `reports/final_report.md`, `models/threshold.json` |

Or run everything: `run_phase1.bat` (Windows) / `./run_phase1.sh`.

Rough run times on a Ryzen 5 7600X + RTX 4060 (estimates, I could only measure on a slow 1-CPU test machine): steps 1-2 a few
minutes, step 3 about 10-30 minutes (Gradient Boosting search is the slowest; use `--models logreg svm_linear random_forest`
to skip it), step 4 under 5 minutes, step 5 about 5-15 minutes on the GPU.

Optional: `python scripts/03_tune_models.py --models logreg svm_linear svm_rbf random_forest gradient_boosting` adds the RBF-SVM
grid (slow). Phase 2 idea: `python scripts/05_finetune_transformer.py --model-name google/muril-base-cased --out models/transformer_muril`.

## 3. Run the demo
```bash
streamlit run app/streamlit_app.py
```
Shows the verdict, class probabilities, scam type, warning signs and the words that drive the verdict (computed by
removing each word and watching P(unsafe) drop). The sidebar lets you switch between the classical model and the
transformer (if trained) and change the decision threshold.

**Laptop (GTX 1650):** train on the PC, then copy the `models/` folder to the laptop project folder. The classical model
runs on CPU instantly; the transformer runs in fp16 on the 1650 (a few hundred ms per message; word highlighting on the
transformer runs one pass per word, so keep the messages short or switch it off in the sidebar).

## 4. Adding your real data
1. Copy `data/collected_hinglish_template.csv` to `data/collected_hinglish.csv`.
2. Add messages with columns `text,label,scam_type,lang` following `docs/labeling_guide.md` (both label the same 100 messages and check Cohen's kappa).
3. Re-run from step 1. Once real data is included, the "synthetic" warnings disappear from the reports.
4. Judge the model on the `custom` / `hinglish` slices, not on the easy public English set.

## 4b. Using the Hugging Face scam dataset (this is the data plan we are using)
Dataset: `chinna887/Indian_Cyber_Scam_PhoneCall_Hinglish_Dataset` (a duplicate of `ysangam/Indian_Cyber_Scam_PhoneCall_Hinglish_Dataset`,
Apache-2.0, ~10,000 rows, labels Scam / Non-Scam, channels SMS / Call / WhatsApp / Telegram / Email). Credit the original author (ysangam) in your report.

We use about 1,000 of its rows plus the UCI SMS Spam Collection, and we do NOT collect our own messages. Because there is no
separately-collected test set, we reserve 20% of the HF rows as a held-out test set (`hf_test`) that never appears in training.

```bash
pip install datasets
# 1) download, PROFILE and convert; keep SMS/WhatsApp/Telegram and sample 1,000 balanced rows
python scripts/01b_import_hf_dataset.py --sample 1000
# 2) merge UCI + HF, drop the synthetic set, reserve 20% of HF as the honest test set
python scripts/01_prepare_data.py --use-hf --no-synthetic --hf-holdout-frac 0.2
```
Read the PROFILE that step 1 prints (label balance, duplicate rate, 5 example messages per class) before training. If the
examples look templated or machine-generated, say so in your report; the `hf_test` slice is still from the same source, so it
is an optimistic estimate of real-world performance, not proof of it.

Notes:
- The HF data has only two labels (no spam class, no scam type). `spam` still comes from UCI. The scam-type model is skipped unless
  you add `scam_type` labels, so the demo shows a verdict (safe/spam/scam) but may not show a scam type with this data plan.
- `--sample 1000` balances per label (500 scam / 500 safe). Use a different number to taste. Default channels are SMS, WhatsApp, Telegram;
  change with `--channels SMS WhatsApp`.
- If the `datasets` download fails, open the dataset's "Files and versions" tab, download the CSV, and pass it with
  `python scripts/01b_import_hf_dataset.py --csv path\to\file.csv --sample 1000`.
- Then run steps 2-8 (benchmark, tuning, NN, transformer, clustering, evasion, evaluate) as usual. Judge the model on the
  `hf_test` slice in `reports/final_report.md`.

## 4c. Running the trained model on another computer (e.g. the laptop)
1. On the PC, note the library versions: `pip show scikit-learn | findstr Version` (saved sklearn models must be loaded with the same scikit-learn version, and the same Python 3.12).
2. Copy these to the laptop: `app/`, `scamshield/`, `models/`, `requirements.txt` (not `data/`, `.venv` or `reports/`). `models/` must contain `best_model.joblib` and, if you trained them, `scam_type.joblib`, `threshold.json` and the `transformer/` folder.
3. On the laptop: create a venv with the same Python version and install the same scikit-learn version, e.g. `pip install pandas numpy scipy scikit-learn==<version> joblib streamlit` (add `torch transformers` only if you use the transformer).
4. From the copied project folder: `streamlit run app/streamlit_app.py`.

## 5. How this maps to the plan
| Plan objective | Where |
|---|---|
| Linear / multiple linear regression, loss functions, logistic regression | step 2 part A (MSE vs cross-entropy, same features) |
| Trees, Random Forest, SVM kernels, ensembles | step 2 part B |
| Grid / Random Search, cross-validation | step 3 (group-aware CV) |
| Feed-forward NN, activations, optimisers, backpropagation | step 4, `04b_backprop_check.py` |
| PCA, t-SNE, K-Means | step 6 (DBSCAN and hierarchical clustering are Phase 2) |
| Adversarial robustness (first test) | step 7 (adversarial training is Phase 2) |
| Ethics: cost of false positives, Hinglish vs English audit | step 8 |
| NLP: Hinglish preprocessing, TF-IDF word/char n-grams, fine-tuned transformer, precision/recall/F1/PR-AUC | `scamshield/text_utils.py`, `models.py`, steps 3 and 5 |
| Not in Phase 1 | FastText embeddings, federated learning, differential privacy, char-CNN, RL exercise, MuRIL, zero-shot baseline |

## 6. Design decisions worth knowing
- **Near-duplicate leakage.** Scam messages are templated, so copies with different numbers/links would land in both train and test. `assign_groups` clusters near-duplicates (TF-IDF cosine >= 0.7 after masking numbers and links) and every split keeps a whole group on one side.
- **Models are ranked by CV score, never by test score.** The test set is only used for reporting.
- **Normalisation** (`normalize_text`) undoes leetspeak, spaced/dotted letters, look-alike Cyrillic/Greek letters and repeated characters, and masks links, phones, money and numbers. Step 7 shows how much it helps.
- **Decision threshold** comes from a cost analysis (false positive cost 5 vs missed scam cost 1 by default, change with `--fp-cost/--fn-cost`) on out-of-fold training predictions.
- **Label mapping for UCI:** `ham` -> safe, `spam` -> spam. UCI "spam" contains some scam-like messages, so scams come from the Hinglish/custom data (which includes English scam messages so the model cannot simply learn "Hinglish = scam").

## 7. Known limitations
- The shipped Hinglish data is synthetic (see top). Real results need real data; with few groups the test split is noisy.
- Stacking uses plain stratified CV internally (scikit-learn cannot pass groups to it), so its internal fold predictions can see near-duplicates.
- The UCI download URL (`archive.ics.uci.edu/static/public/228/...`) could not be reached from my test environment. The script falls back to a GitHub mirror of the same file; if both fail, download it manually and place `SMSSpamCollection` in `data/raw/`.
- Tested on CPU with a tiny local BERT and the real classical/NN code. **Not tested:** the real DistilBERT/MuRIL download, GPU/fp16 training, and the app on the GTX 1650. If something fails there, it is most likely a version issue: tell me the error message.
- Occlusion-based highlighting is an approximation of "why", not a faithful explanation.
