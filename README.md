# Hallucination Risk Is Written in the Question

Code for the project **"Hallucination Risk Is Written in the Question: Predicting LLM Errors Before Generation"**.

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
│   └── method_overview.png    overview image shown above
├── data/
│   └── features_popqa.csv     question features used in the project (September 2026 pageviews)
├── outputs/
│   ├── answers/               answers of all three models (plain and full-title passes)
│   ├── labeled/review_300.csv 300 hand-checked labels
│   └── results/popqa/ambiguity_review.csv  100 hand-checked ambiguity labels
├── requirements.txt
└── .env.example
```

The repository includes the model answers, the question features and the hand labels used in the project. Running the scripts creates the other files in `data/` and `outputs/`.

## Setup

We used Python 3.13.

```bash
pip install -r requirements.txt
cp .env.example .env     # then add your Gemini API key (only needed for step 4)
```

## Usage

The model answers, question features and hand labels are included, so steps 5 to 7 reproduce all results on a CPU in a few minutes, with no GPU or API key.

```bash
# 5. Label every answer as correct, hallucinated or abstained
python src/05_label.py

# 6. Test H1-H3, the ablation, flagging and the confidence check
python src/06_analyze.py

# 7. Error analysis of the questions that all three models hallucinate on
python src/07_error_analysis.py
```

To run the whole pipeline from scratch, start with steps 1 to 4.

```bash
# 1. Build the PopQA question set (downloads PopQA from Hugging Face)
python src/01_data.py

# 2. Compute the question features (streams Wikimedia pageviews, about 1-2 hours)
python src/02_features.py

# 3. Qwen and Gemma answers (GPU, we used notebooks/kaggle_open_models.ipynb on Kaggle)
python src/03_answer_open.py --model qwen
python src/03_answer_open.py --model gemma

# 4. Gemini answers (needs GEMINI_API_KEY in .env)
python src/04_answer_gemini.py
```
