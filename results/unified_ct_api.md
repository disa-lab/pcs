# Unified PCS, vulnerability classification (R = 1, tau = 1; test 308 functions)

Prediction = the original prompt's sampled label; AUROC for 'the prediction is right'. * = 95% CI excludes 0.

## RQ1: PCS vs matched self-consistency (same 9-query budget)

| LLM | Sampled acc. | Self-consistency | PCS | PCS − SC (95% CI) | PCS ECE / Brier |
|---|---|---|---|---|---|
| Claude Haiku 5.5 | 0.552 | 0.517 | **0.516** | -0.001 (-0.052 to +0.054) | 0.351 / 0.371 |
| DeepSeek V4.1 Flash | 0.529 | 0.582 | **0.600** | +0.018 (-0.023 to +0.058) | 0.293 / 0.334 |
| Qwen3.8 Flash | 0.497 | 0.501 | **0.488** | -0.013 (-0.057 to +0.031) | 0.336 / 0.393 |

## RQ2: PCS vs confidence methods

| LLM | Method | AUROC | PCS − method (95% CI) | ECE | Brier |
|---|---|---|---|---|---|
| Claude Haiku 5.5 | PCS | 0.516 | – | 0.351 | 0.371 |
| | Self-consistency, matched (9–9 samples) | 0.517 | -0.001 (-0.052 to +0.054) | 0.404 | 0.412 |
| DeepSeek V4.1 Flash | PCS | 0.600 | – | 0.293 | 0.334 |
| | Self-consistency, matched (9–9 samples) | 0.582 | +0.018 (-0.023 to +0.058) | 0.306 | 0.339 |
| Qwen3.8 Flash | PCS | 0.488 | – | 0.336 | 0.393 |
| | Self-consistency, matched (9–9 samples) | 0.501 | -0.013 (-0.057 to +0.031) | 0.349 | 0.402 |

## RQ3: several models (combined prediction = majority of sampled originals)

| LLMs | Acc. | MV | PCS | PCS − MV (95% CI) |
|---|---|---|---|---|
| H+DS | 0.529 | 0.559 | **0.607** | +0.049 (-0.003 to +0.101) |
| H+Q3 | 0.565 | 0.483 | **0.451** | -0.032 (-0.087 to +0.022) |
| DS+Q3 | 0.529 | 0.492 | **0.574** | +0.082 (+0.028 to +0.138)* |
| H+DS+Q3 | 0.536 | 0.527 | **0.575** | +0.048 (-0.006 to +0.104) |

## RQ4: each version alone (test AUROC; calibration AUROC below) vs PCS

| LLM | MR1 | MR2 | MR3 | MR4 | MR5 | MR6 | MR7 | MR8 | PCS |
|---|---|---|---|---|---|---|---|---|---|
| H test | 0.531 | 0.566 | 0.564 | 0.530 | 0.560 | 0.550 | 0.540 | 0.477 | 0.516 |
| H cal | 0.518 | 0.521 | 0.533 | 0.540 | 0.536 | 0.526 | 0.531 | 0.554 | |
| DS test | 0.558 | 0.557 | 0.558 | 0.542 | 0.576 | 0.534 | 0.537 | 0.586 | 0.600 |
| DS cal | 0.502 | 0.527 | 0.500 | 0.515 | 0.548 | 0.540 | 0.496 | 0.498 | |
| Q3 test | 0.482 | 0.518 | 0.518 | 0.498 | 0.531 | 0.505 | 0.521 | 0.459 | 0.488 |
| Q3 cal | 0.522 | 0.520 | 0.511 | 0.512 | 0.516 | 0.498 | 0.520 | 0.519 | |

Weights (No MR, MR1, MR2, MR3, MR4, MR5, MR6, MR7, MR8): H 0.09, 0.04, 0.00, 0.16, 0.20, 0.07, 0.00, 0.14, 0.31; DS 0.09, 0.08, 0.15, 0.08, 0.08, 0.24, 0.20, 0.02, 0.07; Q3 0.15, 0.14, 0.10, 0.20, 0.12, 0.04, 0.00, 0.09, 0.17

## Controls

| LLM | PCS | Uniform weights | Best single MR (chosen on calibration) | Logistic regression |
|---|---|---|---|---|
| Claude Haiku 5.5 | **0.516** | 0.538 | MR8: 0.477 | 0.487 |
| DeepSeek V4.1 Flash | **0.600** | 0.601 | MR5: 0.576 | 0.553 |
| Qwen3.8 Flash | **0.488** | 0.499 | MR1: 0.482 | 0.486 |

## Secondary: class-ranking AUROC (old metric, s(Vulnerable) vs the true label)

| LLM | Original label alone | PCS | PCS − original (95% CI) |
|---|---|---|---|
| Claude Haiku 5.5 | 0.532 | 0.534 | +0.001 (-0.037 to +0.039) |
| DeepSeek V4.1 Flash | 0.505 | 0.557 | +0.052 (+0.005 to +0.104)* |
| Qwen3.8 Flash | 0.538 | 0.552 | +0.014 (-0.033 to +0.060) |
