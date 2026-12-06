# Unified PCS, bug localization (R = 1, tau = 1; test 4,568 cases)

Prediction = the original prompt's sample; AUROC for 'the prediction is a flaw line'. * = 95% CI excludes 0.

## RQ1: PCS vs matched self-consistency (same 9-query budget)

| LLM | Sampled acc. | Self-consistency | PCS | PCS − SC (95% CI) | PCS ECE / Brier | conf = 0 |
|---|---|---|---|---|---|---|
| Claude Haiku 5.5 | 0.794 | 0.738 | **0.847** | +0.109 (+0.082 to +0.133)* | 0.058 / 0.116 | 3% |
| DeepSeek V4.1 Flash | 0.733 | 0.776 | **0.776** | -0.000 (-0.013 to +0.014) | 0.088 / 0.167 | 0% |
| Qwen3.8 Flash | 0.791 | 0.781 | **0.775** | -0.006 (-0.026 to +0.014) | 0.083 / 0.144 | 1% |

## RQ2: PCS vs black-box confidence methods

| LLM | Method | AUROC | PCS − method (95% CI) | ECE | Brier |
|---|---|---|---|---|---|
| Claude Haiku 5.5 | PCS | 0.847 | – | 0.058 | 0.116 |
| | Self-consistency, matched (9–9 samples) | 0.738 | +0.109 (+0.082 to +0.133)* | 0.112 | 0.141 |
| DeepSeek V4.1 Flash | PCS | 0.776 | – | 0.088 | 0.167 |
| | Self-consistency, matched (9–9 samples) | 0.776 | -0.000 (-0.013 to +0.014) | 0.122 | 0.177 |
| Qwen3.8 Flash | PCS | 0.775 | – | 0.083 | 0.144 |
| | Self-consistency, matched (9–9 samples) | 0.781 | -0.006 (-0.026 to +0.014) | 0.102 | 0.147 |

## RQ3: several models (combined prediction = majority of sampled originals)

| LLMs | Acc. | MV | PCS | PCS − MV (95% CI) |
|---|---|---|---|---|
| H+DS | 0.811 | 0.671 | **0.817** | +0.147 (+0.123 to +0.171)* |
| H+Q3 | 0.796 | 0.741 | **0.844** | +0.103 (+0.082 to +0.123)* |
| DS+Q3 | 0.796 | 0.660 | **0.779** | +0.118 (+0.096 to +0.143)* |
| H+DS+Q3 | 0.824 | 0.721 | **0.804** | +0.084 (+0.064 to +0.104)* |

## RQ4: each version alone (test AUROC; calibration AUROC below) vs PCS

| LLM | MR1 | MR2 | MR3 | MR4 | MR5 | MR6 | MR7 | MR8 | PCS |
|---|---|---|---|---|---|---|---|---|
| H test | 0.710 | 0.664 | 0.742 | 0.693 | 0.646 | 0.681 | 0.660 | 0.672 | 0.847 |
| H cal | 0.598 | 0.609 | 0.633 | 0.632 | 0.566 | 0.591 | 0.602 | 0.587 | |
| DS test | 0.660 | 0.678 | 0.661 | 0.678 | 0.678 | 0.663 | 0.678 | 0.621 | 0.776 |
| DS cal | 0.663 | 0.681 | 0.673 | 0.673 | 0.651 | 0.677 | 0.674 | 0.672 | |
| Q3 test | 0.671 | 0.664 | 0.664 | 0.692 | 0.653 | 0.645 | 0.652 | 0.622 | 0.775 |
| Q3 cal | 0.636 | 0.677 | 0.659 | 0.650 | 0.638 | 0.646 | 0.637 | 0.660 | |

Weights (No MR, MR1, MR2, MR3, MR4, MR5, MR6, MR7, MR8): H 0.06, 0.08, 0.07, 0.24, 0.23, 0.03, 0.13, 0.12, 0.03; DS 0.11, 0.11, 0.14, 0.12, 0.14, 0.08, 0.09, 0.12, 0.09; Q3 0.09, 0.14, 0.10, 0.15, 0.13, 0.05, 0.09, 0.09, 0.18

## Controls

| LLM | PCS | Uniform weights | Best single MR (chosen on calibration) | Logistic regression | R = 5 (R5 − R1, 95% CI) |
|---|---|---|---|---|---|
| Claude Haiku 5.5 | **0.847** | 0.843 | MR3: 0.742 | 0.846 | – |
| DeepSeek V4.1 Flash | **0.776** | 0.774 | MR2: 0.678 | 0.775 | – |
| Qwen3.8 Flash | **0.775** | 0.781 | MR2: 0.664 | 0.775 | – |

## Secondary: line-level

| LLM | Line-level AUROC of s(c) | Consensus top-1 | Consensus top-5 | Sampled-answer acc. |
|---|---|---|---|---|
| Claude Haiku 5.5 | 0.782 | 0.828 | 0.967 | 0.794 |
| DeepSeek V4.1 Flash | 0.826 | 0.788 | 0.958 | 0.733 |
| Qwen3.8 Flash | 0.803 | 0.814 | 0.950 | 0.791 |
