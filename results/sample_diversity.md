# Sample diversity vs PCS gain over self-consistency (RQ1)

Unanimity rate: share of test items whose K+1 samples of the original input (text 4, code 9) all give the same parseable answer (matched SC = 1). Same samples and test items as the RQ1 tables; PCS − SC (AUROC) from `final_rq1-4.md`. No new API calls (`sample_diversity.py`).

| Task | Dataset | LLM | n | Unanimity rate | PCS − SC |
|---|---|---|---|---|---|
| text | Gossipcop | Claude Haiku 5.5 | 393 | 0.952 | +0.037 |
| text | Gossipcop | DeepSeek V4.1 Flash | 393 | 0.860 | +0.024 |
| text | Gossipcop | Qwen3.8 Flash | 393 | 0.873 | -0.020 |
| text | Politifact | Claude Haiku 5.5 | 135 | 0.978 | +0.027 |
| text | Politifact | DeepSeek V4.1 Flash | 135 | 0.874 | +0.079 |
| text | Politifact | Qwen3.8 Flash | 135 | 0.874 | -0.018 |
| text | Sentiment | Claude Haiku 5.5 | 405 | 0.943 | +0.067 |
| text | Sentiment | DeepSeek V4.1 Flash | 405 | 0.864 | +0.046 |
| text | Sentiment | Qwen3.8 Flash | 405 | 0.835 | +0.023 |
| code | Vulnerability classification | Claude Haiku 5.5 | 308 | 0.847 | -0.001 |
| code | Vulnerability classification | DeepSeek V4.1 Flash | 308 | 0.445 | +0.018 |
| code | Vulnerability classification | Qwen3.8 Flash | 308 | 0.471 | -0.013 |
| code | Bug localization | Claude Haiku 5.5 | 4568 | 0.715 | +0.109 |
| code | Bug localization | DeepSeek V4.1 Flash | 4568 | 0.290 | -0.000 |
| code | Bug localization | Qwen3.8 Flash | 4568 | 0.526 | -0.006 |

| Cells | n | Spearman ρ | p |
|---|---|---|---|
| All | 15 | +0.322 | 0.2423 |
| Text | 9 | +0.343 | 0.3660 |
| Code | 6 | -0.029 | 0.9572 |

Code has only 6 cells, so its p-value is coarse.
