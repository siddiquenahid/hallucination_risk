# Hallucination Risk Is Written in the Question

Code for the paper **"Hallucination Risk Is Written in the Question: Predicting LLM Errors Before Generation"**
(Md Nahid Siddique, CSCI 680 Natural Language Processing, William & Mary, 2026).

![Method overview](figures/method_overview.png)

## Overview

We ask whether the risk of a hallucination can be predicted from the question alone, before any model answers.
Each question is described by four features from Wikipedia and Wikidata:

- **Popularity:** monthly Wikipedia pageviews of the subject.
- **Question type:** one of the 16 PopQA relations, such as director or genre.
- **Famous namesake:** another Wikipedia page with the same name has more pageviews than the subject's page.
- **Recency:** years since the fact began, from Wikidata.

A logistic regression combines them into a risk score for each model.
We test it on all 14,264 PopQA questions answered by Gemini 3.5 Flash-Lite, Gemma-4-31B-it and Qwen3.8-27B.

## Main results

| Model | AUROC, all four features | AUROC, popularity + type | Splits won | Famous-namesake odds ratio (95% CI) | Hallucinations in the riskiest 20% |
|---|---|---|---|---|---|
| Gemini 3.5 Flash-Lite | 0.735 | 0.702 | 100% | 2.91 (2.66–3.19) | 35% |
| Gemma-4-31B-it | 0.657 | 0.657 | 54% | 1.10 (1.00–1.21) | 31% |
| Qwen3.8-27B | 0.677 | 0.675 | 74% | 1.35 (1.24–1.48) | 33% |

AUROC is the mean over 50 splits (5 folds grouped by subject, 10 seeds). Step 6 writes all results to `outputs/results/popqa/results.md`.

## Repository structure

```
├── src/
│   ├── common.py              paths, models, prompt and the labeling rule
│   ├── 01_data.py             build the PopQA question set
│   ├── 02_features.py         popularity, question type, famous namesake, recency
│   ├── 03_answer_open.py      Qwen and Gemma answers (GPU)
│   ├── 04_answer_gemini.py    Gemini answers (API)
│   ├── 05_label.py            correct / hallucinated / abstained labels
│   ├── 06_analyze.py          H1-H3, ablation, flagging, confidence check
│   └── 07_error_analysis.py   ambiguity check for questions every model hallucinates on
├── notebooks/
│   └── kaggle_open_models.ipynb   runs step 3 on Kaggle (two T4 GPUs)
├── figures/
│   └── make_figures.py        figures of the paper
├── data/
│   └── features_popqa.csv     question features used in the paper (September 2026 pageviews)
├── outputs/
│   ├── answers/               answers of all three models (plain and full-title passes)
│   ├── labeled/review_300.csv 300 hand-checked labels
│   └── results/popqa/         results.md and the 100 hand-checked ambiguity labels
├── requirements.txt
└── .env.example
```

The repository includes the model answers, the question features and the hand labels used in the paper. Running the scripts creates the other files in `data/` and `outputs/`.

## Setup

We used Python 3.13.

```bash
pip install -r requirements.txt
cp .env.example .env     # then add your Gemini API key (only needed for step 4)
```

## Reproducing the results

**Quick path (a few minutes, CPU only).** The included answers and features are enough to reproduce every number and figure in the paper:

```bash
python src/05_label.py
python src/06_analyze.py
python src/07_error_analysis.py
python figures/make_figures.py
```

**Full pipeline.** To recreate everything from scratch, run all steps in order from the repository root.

| Step | Command | Runs on | Output |
|---|---|---|---|
| 1 | `python src/01_data.py` | CPU | `data/popqa.csv` |
| 2 | `python src/02_features.py` | CPU, internet | `data/features_popqa.csv` |
| 3 | `notebooks/kaggle_open_models.ipynb` (`--model qwen`, then `--model gemma`) | 2 × NVIDIA T4 | `outputs/answers/{qwen,gemma}/` |
| 4 | `python src/04_answer_gemini.py` | CPU, Gemini API | `outputs/answers/gemini/` |
| 5 | `python src/05_label.py` | CPU | `outputs/labeled/` |
| 6 | `python src/06_analyze.py` | CPU | `outputs/results/popqa/results.md` |
| 7 | `python src/07_error_analysis.py` | CPU | `outputs/results/popqa/error_analysis.md` |
| Figures | `python figures/make_figures.py` | CPU | `figures/*.pdf` |

Notes:

- **Step 1** downloads PopQA from Hugging Face (`akariasai/PopQA`). Three questions with no subject are dropped, which leaves 14,264.
- **Step 2** downloads Wikipedia's list of article titles (109 MB, once) and streams Wikimedia's monthly pageview file (6.3 GB, about 1–2 hours). It uses the last full month at run time. The paper used September 2026, so a run in another month gives slightly different pageviews. Results are cached in `data/cache/`, so an interrupted run resumes.
- **Step 3** runs on Kaggle. Upload this repository with `data/popqa.csv` as a Kaggle Dataset, open the notebook and set the accelerator to GPU T4 × 2. A session stops after 11 hours. Attach the previous version's output to continue where it stopped. `--dry-run` tests the pipeline without a GPU.
- **Step 4** needs `GEMINI_API_KEY` in the environment or in `.env`. Use `--limit 20` for a quick test. The key is never printed.
- **Step 5** also writes `outputs/labeled/review_300.csv` with 100 answers per model for a hand check. Fill in `your_label`, and step 6 reports the agreement.

## License

MIT. See [LICENSE](LICENSE). PopQA is released by its authors under its own license.
