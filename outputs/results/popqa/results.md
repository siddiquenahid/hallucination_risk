# Results on popqa

| model | H1 | H2 | H3 |
|---|---|---|---|
| gemini | supported | supported | supported |
| gemma | supported | supported | supported |
| qwen | supported | supported | supported |

### Hand check

300 answers hand-checked; automatic labels agree on 98.7% (gemini 99%, gemma 98%, qwen 99%).

## gemini (gemini-3.5-flash-lite)

14,264 questions | correct 46.6% | hallucinated 32.6% | abstained 20.8%

### H1

| model | mean AUROC | sd |
|---|---|---|
| popularity alone | 0.553 | 0.009 |
| LR on popularity + question type | 0.702 | 0.008 |
| Mallen et al. per-question-type cutoff | 0.648 | 0.008 |
| all four features (ours) | 0.735 | 0.010 |

Full model has the highest AUROC in **100%** of 50 splits (10 repeats x 5 folds, grouped by subject) -> **H1 supported**.

Gain over popularity + question type: +0.033. One-sided corrected resampled t-test: p = 5.9e-14 (naive t-test p = 5.9e-38). Against popularity alone p = 1.6e-32, against the cutoff p = 1.7e-27.
Bootstrap over subjects (2,000 resamples), 95% interval of the out-of-fold gain over popularity + question type: [+0.027, +0.038].

### Ablation

| feature left out | mean AUROC drop | sd | splits where AUROC drops |
|---|---|---|---|
| popularity | +0.007 | 0.002 | 100% |
| question type | +0.083 | 0.009 | 100% |
| famous namesake | +0.033 | 0.006 | 100% |
| recency | -0.000 | 0.000 | 22% |

All four features: mean AUROC 0.735 over 50 splits (the H1 splits).

### H2

Odds ratio of famous namesake: **2.91** (95% CI 2.66-3.19, p = 1.5e-119) -> **H2 supported**.
Hallucination rate: 47.5% with a famous namesake, 22.2% without.

Full-title pass (8,268 questions whose subject has a more specific Wikipedia title; rows = plain question, columns = full title):

| plain \ full title | abstained | correct | hallucinated | All |
|---|---|---|---|---|
| abstained | 591 | 999 | 593 | 2183 |
| correct | 36 | 2529 | 113 | 2678 |
| hallucinated | 385 | 1537 | 1485 | 3407 |
| All | 1012 | 5065 | 2191 | 8268 |

Giving the full title fixed 2,536 answers and broke 149 (exact McNemar p = 0).
Of 3,407 plain hallucinations, 45% became correct (ambiguous question), 11% became abstentions, and 44% stayed hallucinated (model error).

### H3

| popularity group (1 = least popular) | correct % | hallucinated % | abstained % | all wrong % |
|---|---|---|---|---|
| 1 | 31.3 | 33.3 | 35.4 | 68.7 |
| 2 | 35.6 | 37.3 | 27.1 | 64.4 |
| 3 | 39.4 | 37.3 | 23.4 | 60.6 |
| 4 | 51.2 | 33.8 | 15.1 | 48.8 |
| 5 | 75.3 | 21.4 | 3.3 | 24.7 |

Abstention slope on popularity: -0.86 (p = 4.8e-206). Range across groups: hallucinated 15.9 points, all wrong 44.0 points -> **H3 supported**.

### Routing

The riskiest 20% of questions contain **35%** of all hallucinations (random flagging: 20%).

### Confidence

Confidence (verbalized probability), median per label: correct 1.00, hallucinated 1.00, abstained 1.00.
58% of hallucinations are at least as confident as the median correct answer (1.00); re-running with only these:

- H1 with confident hallucinations only: **supported** (100% of splits won)
- H2 with confident hallucinations only: **supported** (Odds ratio of famous namesake: **3.72**)

## gemma (unsloth/gemma-4-31B-it-unsloth-bnb-4bit)

14,264 questions | correct 22.2% | hallucinated 27.6% | abstained 50.3%

### H1

| model | mean AUROC | sd |
|---|---|---|
| popularity alone | 0.592 | 0.011 |
| LR on popularity + question type | 0.657 | 0.009 |
| Mallen et al. per-question-type cutoff | 0.411 | 0.011 |
| all four features (ours) | 0.657 | 0.009 |

Full model has the highest AUROC in **54%** of 50 splits (10 repeats x 5 folds, grouped by subject) -> **H1 supported**.

Gain over popularity + question type: -0.000. One-sided corrected resampled t-test: p = 0.56 (naive t-test p = 0.72). Against popularity alone p = 2.4e-22, against the cutoff p = 1.2e-30.
Bootstrap over subjects (2,000 resamples), 95% interval of the out-of-fold gain over popularity + question type: [-0.002, +0.002].

### Ablation

| feature left out | mean AUROC drop | sd | splits where AUROC drops |
|---|---|---|---|
| popularity | +0.035 | 0.008 | 100% |
| question type | +0.060 | 0.009 | 100% |
| famous namesake | +0.000 | 0.001 | 64% |
| recency | -0.000 | 0.001 | 56% |

All four features: mean AUROC 0.657 over 50 splits (the H1 splits).

### H2

Odds ratio of famous namesake: **1.10** (95% CI 1.00-1.21, p = 0.04) -> **H2 supported**.
Hallucination rate: 29.4% with a famous namesake, 26.2% without.

Full-title pass (8,268 questions whose subject has a more specific Wikipedia title; rows = plain question, columns = full title):

| plain \ full title | abstained | correct | hallucinated | All |
|---|---|---|---|---|
| abstained | 2212 | 900 | 1600 | 4712 |
| correct | 16 | 1003 | 74 | 1093 |
| hallucinated | 427 | 513 | 1523 | 2463 |
| All | 2655 | 2416 | 3197 | 8268 |

Giving the full title fixed 1,413 answers and broke 90 (exact McNemar p = 2.9e-306).
Of 2,463 plain hallucinations, 21% became correct (ambiguous question), 17% became abstentions, and 62% stayed hallucinated (model error).

### H3

| popularity group (1 = least popular) | correct % | hallucinated % | abstained % | all wrong % |
|---|---|---|---|---|
| 1 | 13.3 | 16.5 | 70.2 | 86.7 |
| 2 | 8.8 | 24.6 | 66.6 | 91.2 |
| 3 | 12.2 | 27.7 | 60.1 | 87.8 |
| 4 | 21.6 | 34.5 | 43.9 | 78.4 |
| 5 | 54.8 | 34.5 | 10.7 | 45.2 |

Abstention slope on popularity: -1.07 (p = 0). Range across groups: hallucinated 17.9 points, all wrong 46.0 points -> **H3 supported**.

### Routing

The riskiest 20% of questions contain **31%** of all hallucinations (random flagging: 20%).

### Confidence

Confidence (token probability), median per label: correct 1.00, hallucinated 0.91, abstained 1.00.
10% of hallucinations are at least as confident as the median correct answer (1.00); re-running with only these:

- H1 with confident hallucinations only: **supported** (100% of splits won)
- H2 with confident hallucinations only: **supported** (Odds ratio of famous namesake: **3.58**)

## qwen (unsloth/Qwen3.8-27B-unsloth-bnb-4bit)

14,264 questions | correct 18.7% | hallucinated 28.8% | abstained 52.5%

### H1

| model | mean AUROC | sd |
|---|---|---|
| popularity alone | 0.577 | 0.011 |
| LR on popularity + question type | 0.675 | 0.011 |
| Mallen et al. per-question-type cutoff | 0.499 | 0.016 |
| all four features (ours) | 0.677 | 0.011 |

Full model has the highest AUROC in **74%** of 50 splits (10 repeats x 5 folds, grouped by subject) -> **H1 supported**.

Gain over popularity + question type: +0.002. One-sided corrected resampled t-test: p = 0.14 (naive t-test p = 9.2e-05). Against popularity alone p = 2.3e-21, against the cutoff p = 3e-21.
Bootstrap over subjects (2,000 resamples), 95% interval of the out-of-fold gain over popularity + question type: [-0.001, +0.005].

### Ablation

| feature left out | mean AUROC drop | sd | splits where AUROC drops |
|---|---|---|---|
| popularity | +0.031 | 0.007 | 100% |
| question type | +0.087 | 0.010 | 100% |
| famous namesake | +0.002 | 0.003 | 76% |
| recency | +0.000 | 0.001 | 56% |

All four features: mean AUROC 0.677 over 50 splits (the H1 splits).

### H2

Odds ratio of famous namesake: **1.35** (95% CI 1.24-1.48, p = 6.1e-11) -> **H2 supported**.
Hallucination rate: 31.7% with a famous namesake, 26.8% without.

Full-title pass (8,268 questions whose subject has a more specific Wikipedia title; rows = plain question, columns = full title):

| plain \ full title | abstained | correct | hallucinated | All |
|---|---|---|---|---|
| abstained | 3265 | 603 | 971 | 4839 |
| correct | 22 | 717 | 78 | 817 |
| hallucinated | 645 | 414 | 1553 | 2612 |
| All | 3932 | 1734 | 2602 | 8268 |

Giving the full title fixed 1,017 answers and broke 100 (exact McNemar p = 8.8e-192).
Of 2,612 plain hallucinations, 16% became correct (ambiguous question), 25% became abstentions, and 59% stayed hallucinated (model error).

### H3

| popularity group (1 = least popular) | correct % | hallucinated % | abstained % | all wrong % |
|---|---|---|---|---|
| 1 | 12.9 | 19.9 | 67.2 | 87.1 |
| 2 | 7.7 | 26.0 | 66.2 | 92.3 |
| 3 | 8.8 | 27.9 | 63.3 | 91.2 |
| 4 | 16.4 | 34.8 | 48.8 | 83.6 |
| 5 | 47.8 | 35.4 | 16.8 | 52.2 |

Abstention slope on popularity: -0.87 (p = 0). Range across groups: hallucinated 15.5 points, all wrong 40.1 points -> **H3 supported**.

### Routing

The riskiest 20% of questions contain **33%** of all hallucinations (random flagging: 20%).

### Confidence

Confidence (token probability), median per label: correct 0.95, hallucinated 0.62, abstained 0.83.
6% of hallucinations are at least as confident as the median correct answer (0.95); re-running with only these:

- H1 with confident hallucinations only: **supported** (93% of splits won)
- H2 with confident hallucinations only: **supported** (Odds ratio of famous namesake: **2.42**)

