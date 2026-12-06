# Final tables: RQ1-RQ4 for the three studies

Models: Claude Haiku 5.5, DeepSeek V4.1 Flash, Qwen3.8 Flash (zero-shot, reasoning off, OpenRouter). Baselines: matched self-consistency, SPUQ, BSDetector, SelfCheckGPT (unigram), 1S / 2S top-2. AUROC for 'prediction right'; * = 95% CI excludes 0. Details of every method in final_tables.py.

## Study 1: Text classification (Gossipcop 393, Politifact 135, Sentiment 405; 5-fold x 10)

### RQ1: PCS vs matched self-consistency

| Dataset | LLM | n | Acc. | SC | PCS | PCS − SC (95% CI) | PCS ECE / Brier | SC ECE / Brier | PCS + Platt | SC + Platt | SC + isotonic |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Gossipcop | Claude Haiku 5.5 | 393 | 0.679 | 0.506 | **0.543** | +0.037 (-0.008 to +0.081) | 0.254 / 0.283 | 0.310 / 0.316 | 0.088 / 0.217 | 0.005 / 0.219 | 0.011 / 0.220 |
| Gossipcop | DeepSeek V4.1 Flash | 393 | 0.656 | 0.536 | **0.560** | +0.024 (-0.029 to +0.078) | 0.227 / 0.281 | 0.302 / 0.322 | 0.028 / 0.224 | 0.019 / 0.225 | 0.016 / 0.226 |
| Gossipcop | Qwen3.8 Flash | 393 | 0.595 | 0.540 | **0.520** | -0.020 (-0.064 to +0.022) | 0.361 / 0.372 | 0.366 / 0.377 | 0.061 / 0.242 | 0.032 / 0.240 | 0.000 / 0.240 |
| Politifact | Claude Haiku 5.5 | 135 | 0.859 | 0.487 | **0.515** | +0.027 (-0.050 to +0.120) | 0.151 / 0.139 | 0.153 / 0.148 | 0.000 / 0.123 | 0.000 / 0.123 | 0.000 / 0.123 |
| Politifact | DeepSeek V4.1 Flash | 135 | 0.859 | 0.520 | **0.599** | +0.079 (-0.044 to +0.196) | 0.134 / 0.136 | 0.160 / 0.154 | 0.000 / 0.123 | 0.000 / 0.123 | 0.026 / 0.126 |
| Politifact | Qwen3.8 Flash | 135 | 0.815 | 0.569 | **0.551** | -0.018 (-0.106 to +0.067) | 0.161 / 0.173 | 0.168 / 0.176 | 0.019 / 0.153 | 0.029 / 0.153 | 0.060 / 0.153 |
| Sentiment | Claude Haiku 5.5 | 405 | 0.677 | 0.547 | **0.614** | +0.067 (+0.011 to +0.123)* | 0.258 / 0.263 | 0.313 / 0.311 | 0.053 / 0.203 | 0.011 / 0.219 | 0.119 / 0.212 |
| Sentiment | DeepSeek V4.1 Flash | 405 | 0.667 | 0.568 | **0.614** | +0.046 (+0.008 to +0.085)* | 0.254 / 0.271 | 0.277 / 0.293 | 0.044 / 0.210 | 0.025 / 0.215 | 0.136 / 0.216 |
| Sentiment | Qwen3.8 Flash | 405 | 0.677 | 0.582 | **0.605** | +0.023 (-0.022 to +0.067) | 0.245 / 0.266 | 0.267 / 0.286 | 0.042 / 0.208 | 0.036 / 0.213 | 0.017 / 0.213 |

**Average relative AUROC improvement of PCS over SC: +5.6%.** Platt / isotonic: ECE / Brier.

### RQ2: PCS vs black-box confidence methods

| Dataset | LLM | Method | n | AUROC | PCS − method (95% CI) | ECE / Brier |
|---|---|---|---|---|---|---|
| Gossipcop | Claude Haiku 5.5 | PCS | 393 | **0.543** | – | 0.254 / 0.283 |
| | Self-consistency | | 0.506 | +0.037 (-0.008 to +0.081) | 0.310 / 0.316 |
| | SPUQ | | 0.548 | -0.005 (-0.054 to +0.045) | 0.267 / 0.288 |
| | BSDetector | | 0.517 | +0.025 (-0.036 to +0.090) | 0.259 / 0.287 |
| | SelfCheckGPT | | 0.506 | +0.037 (-0.008 to +0.081) | – (not a probability) |
| | 1S top-2 | | 0.549 | -0.006 (-0.068 to +0.055) | 0.210 / 0.266 |
| | 2S top-2 | | 0.578 | -0.035 (-0.100 to +0.030) | 0.131 / 0.232 |
| Gossipcop | DeepSeek V4.1 Flash | PCS | 393 | **0.560** | – | 0.227 / 0.281 |
| | Self-consistency | | 0.536 | +0.024 (-0.029 to +0.078) | 0.302 / 0.322 |
| | SPUQ | | 0.547 | +0.013 (-0.038 to +0.067) | 0.304 / 0.316 |
| | BSDetector | | 0.534 | +0.026 (-0.029 to +0.082) | 0.299 / 0.317 |
| | SelfCheckGPT | | 0.536 | +0.024 (-0.029 to +0.078) | – (not a probability) |
| | 1S top-2 | | 0.555 | +0.005 (-0.065 to +0.080) | 0.188 / 0.259 |
| | 2S top-2 | | 0.576 | -0.016 (-0.085 to +0.060) | 0.182 / 0.254 |
| Gossipcop | Qwen3.8 Flash | PCS | 393 | **0.520** | – | 0.361 / 0.372 |
| | Self-consistency | | 0.540 | -0.020 (-0.064 to +0.022) | 0.366 / 0.377 |
| | SPUQ | | 0.506 | +0.014 (-0.025 to +0.054) | 0.402 / 0.400 |
| | BSDetector | | 0.588 | -0.067 (-0.118 to -0.020)* | 0.336 / 0.346 |
| | SelfCheckGPT | | 0.540 | -0.020 (-0.064 to +0.022) | – (not a probability) |
| | 1S top-2 | | 0.494 | +0.026 (-0.016 to +0.067) | 0.374 / 0.385 |
| | 2S top-2 | | 0.517 | +0.003 (-0.039 to +0.044) | 0.358 / 0.368 |
| Politifact | Claude Haiku 5.5 | PCS | 135 | **0.515** | – | 0.151 / 0.139 |
| | Self-consistency | | 0.487 | +0.027 (-0.050 to +0.120) | 0.153 / 0.148 |
| | SPUQ | | 0.577 | -0.063 (-0.195 to +0.068) | 0.125 / 0.134 |
| | BSDetector | | 0.486 | +0.029 (-0.106 to +0.159) | 0.138 / 0.145 |
| | SelfCheckGPT | | 0.487 | +0.027 (-0.050 to +0.120) | – (not a probability) |
| | 1S top-2 | | 0.673 | -0.158 (-0.288 to -0.016)* | 0.060 / 0.123 |
| | 2S top-2 | | 0.662 | -0.148 (-0.269 to -0.019)* | 0.074 / 0.130 |
| Politifact | DeepSeek V4.1 Flash | PCS | 135 | **0.599** | – | 0.134 / 0.136 |
| | Self-consistency | | 0.520 | +0.079 (-0.044 to +0.196) | 0.160 / 0.154 |
| | SPUQ | | 0.559 | +0.040 (-0.078 to +0.153) | 0.131 / 0.142 |
| | BSDetector | | 0.569 | +0.031 (-0.116 to +0.161) | 0.167 / 0.146 |
| | SelfCheckGPT | | 0.520 | +0.079 (-0.044 to +0.196) | – (not a probability) |
| | 1S top-2 | | 0.556 | +0.043 (-0.101 to +0.182) | 0.124 / 0.147 |
| | 2S top-2 | | 0.616 | -0.017 (-0.172 to +0.130) | 0.110 / 0.131 |
| Politifact | Qwen3.8 Flash | PCS | 135 | **0.551** | – | 0.161 / 0.173 |
| | Self-consistency | | 0.569 | -0.018 (-0.106 to +0.067) | 0.168 / 0.176 |
| | SPUQ | | 0.537 | +0.014 (-0.096 to +0.115) | 0.192 / 0.189 |
| | BSDetector | | 0.608 | -0.056 (-0.156 to +0.037) | 0.160 / 0.158 |
| | SelfCheckGPT | | 0.567 | -0.016 (-0.105 to +0.069) | – (not a probability) |
| | 1S top-2 | | 0.551 | +0.001 (-0.082 to +0.087) | 0.160 / 0.189 |
| | 2S top-2 | | 0.405 | +0.146 (+0.052 to +0.242)* | 0.260 / 0.228 |
| Sentiment | Claude Haiku 5.5 | PCS | 405 | **0.614** | – | 0.258 / 0.263 |
| | Self-consistency | | 0.547 | +0.067 (+0.011 to +0.123)* | 0.313 / 0.311 |
| | SPUQ | | 0.642 | -0.027 (-0.087 to +0.032) | 0.252 / 0.263 |
| | BSDetector | | 0.631 | -0.016 (-0.077 to +0.048) | 0.272 / 0.278 |
| | SelfCheckGPT | | 0.547 | +0.067 (+0.011 to +0.123)* | – (not a probability) |
| | 1S top-2 | | 0.758 | -0.144 (-0.208 to -0.079)* | 0.064 / 0.182 |
| | 2S top-2 | | 0.751 | -0.137 (-0.198 to -0.077)* | 0.059 / 0.183 |
| Sentiment | DeepSeek V4.1 Flash | PCS | 405 | **0.614** | – | 0.254 / 0.271 |
| | Self-consistency | | 0.568 | +0.046 (+0.008 to +0.085)* | 0.277 / 0.293 |
| | SPUQ | | 0.638 | -0.024 (-0.067 to +0.015) | 0.253 / 0.264 |
| | BSDetector | | 0.592 | +0.022 (-0.017 to +0.062) | 0.273 / 0.286 |
| | SelfCheckGPT | | 0.568 | +0.046 (+0.008 to +0.085)* | – (not a probability) |
| | 1S top-2 | | 0.740 | -0.126 (-0.179 to -0.081)* | 0.131 / 0.204 |
| | 2S top-2 | | 0.734 | -0.120 (-0.169 to -0.074)* | 0.126 / 0.204 |
| Sentiment | Qwen3.8 Flash | PCS | 405 | **0.605** | – | 0.245 / 0.266 |
| | Self-consistency | | 0.582 | +0.023 (-0.022 to +0.067) | 0.267 / 0.286 |
| | SPUQ | | 0.589 | +0.016 (-0.027 to +0.061) | 0.285 / 0.288 |
| | BSDetector | | 0.610 | -0.006 (-0.054 to +0.040) | 0.267 / 0.275 |
| | SelfCheckGPT | | 0.581 | +0.024 (-0.021 to +0.068) | – (not a probability) |
| | 1S top-2 | | 0.704 | -0.099 (-0.148 to -0.048)* | 0.231 / 0.253 |
| | 2S top-2 | | 0.661 | -0.056 (-0.108 to -0.005)* | 0.194 / 0.237 |

Average relative AUROC improvement of PCS: vs Self-consistency +5.6%; vs SPUQ -0.2%; vs BSDetector +0.1%; vs SelfCheckGPT +5.6%; vs 1S top-2 -6.7%; vs 2S top-2 -4.5%.

### RQ3: several models

Combined prediction = majority of the models' sampled original answers. MV = share of models agreeing with it; pooled SC = share of all samples of the original (every model; same number of queries as PCS) agreeing with it.

| Dataset | LLMs | Queries | Acc. | MV | Pooled SC | PCS | PCS − MV (95% CI) | PCS − pooled SC (95% CI) | ECE PCS / pooled SC |
|---|---|---|---|---|---|---|---|---|---|
| Gossipcop | H + DS | 8 | 0.679 | 0.527 | 0.522 | **0.583** | +0.055 (+0.004 to +0.106)* | +0.061 (+0.009 to +0.114)* | 0.216 / 0.263 |
| Gossipcop | H + Q3 | 8 | 0.679 | 0.478 | 0.470 | **0.511** | +0.033 (-0.019 to +0.086) | +0.041 (-0.011 to +0.094) | 0.232 / 0.292 |
| Gossipcop | DS + Q3 | 8 | 0.656 | 0.498 | 0.499 | **0.539** | +0.041 (-0.018 to +0.099) | +0.040 (-0.024 to +0.104) | 0.191 / 0.302 |
| Gossipcop | H + DS + Q3 | 12 | 0.674 | 0.495 | 0.480 | **0.549** | +0.054 (-0.003 to +0.113) | +0.069 (+0.008 to +0.130)* | 0.198 / 0.253 |
| Politifact | H + DS | 8 | 0.859 | 0.588 | 0.560 | **0.625** | +0.037 (-0.074 to +0.156) | +0.065 (-0.052 to +0.185) | 0.126 / 0.116 |
| Politifact | H + Q3 | 8 | 0.859 | 0.496 | 0.472 | **0.542** | +0.046 (-0.086 to +0.175) | +0.071 (-0.058 to +0.200) | 0.148 / 0.154 |
| Politifact | DS + Q3 | 8 | 0.859 | 0.518 | 0.521 | **0.554** | +0.036 (-0.101 to +0.161) | +0.033 (-0.099 to +0.164) | 0.125 / 0.142 |
| Politifact | H + DS + Q3 | 12 | 0.852 | 0.590 | 0.541 | **0.643** | +0.053 (-0.053 to +0.162) | +0.102 (+0.002 to +0.214)* | 0.103 / 0.125 |
| Sentiment | H + DS | 8 | 0.677 | 0.581 | 0.611 | **0.656** | +0.076 (+0.025 to +0.124)* | +0.046 (-0.005 to +0.095) | 0.212 / 0.252 |
| Sentiment | H + Q3 | 8 | 0.677 | 0.611 | 0.658 | **0.709** | +0.098 (+0.055 to +0.142)* | +0.051 (+0.009 to +0.097)* | 0.209 / 0.240 |
| Sentiment | DS + Q3 | 8 | 0.667 | 0.585 | 0.648 | **0.693** | +0.108 (+0.062 to +0.155)* | +0.045 (+0.004 to +0.087)* | 0.231 / 0.243 |
| Sentiment | H + DS + Q3 | 12 | 0.689 | 0.594 | 0.633 | **0.690** | +0.097 (+0.051 to +0.143)* | +0.057 (+0.016 to +0.101)* | 0.198 / 0.230 |

**Average relative AUROC improvement of PCS: vs MV +11.0%; vs pooled SC +10.5%.**

### RQ4: contribution of each MR

Each MR alone (AUROC of 'this version agrees with the prediction'), uniform weights, PCS:

| Dataset | LLM | MR1 | MR2 | MR3 | Uniform | PCS |
|---|---|---|---|---|---|---|
| Gossipcop | Claude Haiku 5.5 | 0.519 | 0.539 | 0.533 | 0.556 | **0.543** |
| Gossipcop | DeepSeek V4.1 Flash | 0.535 | 0.559 | 0.525 | 0.579 | **0.560** |
| Gossipcop | Qwen3.8 Flash | 0.498 | 0.523 | 0.496 | 0.524 | **0.520** |
| Politifact | Claude Haiku 5.5 | 0.505 | 0.536 | 0.483 | 0.515 | **0.515** |
| Politifact | DeepSeek V4.1 Flash | 0.470 | 0.559 | 0.510 | 0.560 | **0.599** |
| Politifact | Qwen3.8 Flash | 0.499 | 0.565 | 0.535 | 0.541 | **0.551** |
| Sentiment | Claude Haiku 5.5 | 0.579 | 0.530 | 0.561 | 0.621 | **0.614** |
| Sentiment | DeepSeek V4.1 Flash | 0.589 | 0.548 | 0.548 | 0.617 | **0.614** |
| Sentiment | Qwen3.8 Flash | 0.593 | 0.537 | 0.565 | 0.605 | **0.605** |

PCS refitted without one MR (change vs full PCS):

| Dataset | LLM | PCS (all) | without MR1 | without MR2 | without MR3 |
|---|---|---|---|---|---|
| Gossipcop | Claude Haiku 5.5 | **0.543** | 0.534 (-0.009) | 0.537 (-0.006) | 0.531 (-0.012) |
| Gossipcop | DeepSeek V4.1 Flash | **0.560** | 0.551 (-0.009) | 0.540 (-0.020) | 0.553 (-0.007) |
| Gossipcop | Qwen3.8 Flash | **0.520** | 0.512 (-0.009) | 0.499 (-0.021) | 0.520 (-0.001) |
| Politifact | Claude Haiku 5.5 | **0.515** | 0.525 (+0.011) | 0.490 (-0.025) | 0.518 (+0.004) |
| Politifact | DeepSeek V4.1 Flash | **0.599** | 0.554 (-0.045) | 0.493 (-0.106) | 0.516 (-0.084) |
| Politifact | Qwen3.8 Flash | **0.551** | 0.555 (+0.003) | 0.504 (-0.047) | 0.535 (-0.016) |
| Sentiment | Claude Haiku 5.5 | **0.614** | 0.566 (-0.048) | 0.605 (-0.009) | 0.599 (-0.016) |
| Sentiment | DeepSeek V4.1 Flash | **0.614** | 0.578 (-0.036) | 0.599 (-0.015) | 0.600 (-0.014) |
| Sentiment | Qwen3.8 Flash | **0.605** | 0.566 (-0.039) | 0.603 (-0.001) | 0.594 (-0.010) |

Fitted weights (original first):

| Dataset | LLM | Original | MR1 | MR2 | MR3 |
|---|---|---|---|---|---|
| Gossipcop | Claude Haiku 5.5 | 0.25 | 0.07 | 0.34 | 0.34 |
| Gossipcop | DeepSeek V4.1 Flash | 0.18 | 0.23 | 0.37 | 0.21 |
| Gossipcop | Qwen3.8 Flash | 0.36 | 0.15 | 0.41 | 0.08 |
| Politifact | Claude Haiku 5.5 | 0.71 | 0.08 | 0.21 | 0.00 |
| Politifact | DeepSeek V4.1 Flash | 0.71 | 0.00 | 0.19 | 0.09 |
| Politifact | Qwen3.8 Flash | 0.56 | 0.00 | 0.28 | 0.17 |
| Sentiment | Claude Haiku 5.5 | 0.01 | 0.43 | 0.15 | 0.41 |
| Sentiment | DeepSeek V4.1 Flash | 0.13 | 0.45 | 0.19 | 0.23 |
| Sentiment | Qwen3.8 Flash | 0.28 | 0.42 | 0.14 | 0.16 |

## Study 2: Vulnerability classification (308 test functions)

### RQ1: PCS vs matched self-consistency

| LLM | n | Acc. | SC | PCS | PCS − SC (95% CI) | PCS ECE / Brier | SC ECE / Brier | PCS + Platt | SC + Platt | SC + isotonic |
|---|---|---|---|---|---|---|---|---|---|---|
| Claude Haiku 5.5 | 308 | 0.552 | 0.517 | **0.516** | -0.001 (-0.052 to +0.054) | 0.351 / 0.371 | 0.404 / 0.412 | 0.017 / 0.247 | 0.005 / 0.246 | 0.003 / 0.240 |
| DeepSeek V4.1 Flash | 308 | 0.529 | 0.582 | **0.600** | +0.018 (-0.023 to +0.058) | 0.293 / 0.334 | 0.306 / 0.339 | 0.042 / 0.242 | 0.029 / 0.243 | 0.014 / 0.241 |
| Qwen3.8 Flash | 308 | 0.497 | 0.501 | **0.488** | -0.013 (-0.057 to +0.031) | 0.336 / 0.393 | 0.349 / 0.402 | 0.030 / 0.250 | 0.048 / 0.251 | 0.022 / 0.252 |

**Average relative AUROC improvement of PCS over SC: +0.2%.** Platt / isotonic: ECE / Brier.

### RQ2: PCS vs black-box confidence methods

| LLM | Method | n | AUROC | PCS − method (95% CI) | ECE / Brier |
|---|---|---|---|---|---|
| Claude Haiku 5.5 | PCS | 308 | **0.516** | – | 0.351 / 0.371 |
| | Self-consistency | | 0.517 | -0.001 (-0.052 to +0.054) | 0.404 / 0.412 |
| | SPUQ | | 0.541 | -0.025 (-0.068 to +0.017) | 0.366 / 0.382 |
| | BSDetector | | 0.625 | -0.109 (-0.167 to -0.053)* | 0.321 / 0.331 |
| | SelfCheckGPT | | 0.421 | +0.095 (+0.018 to +0.178)* | – (not a probability) |
| | 1S top-2 | | 0.599 | -0.083 (-0.144 to -0.021)* | 0.136 / 0.248 |
| | 2S top-2 | | 0.604 | -0.088 (-0.151 to -0.029)* | 0.101 / 0.245 |
| DeepSeek V4.1 Flash | PCS | 308 | **0.600** | – | 0.293 / 0.334 |
| | Self-consistency | | 0.582 | +0.018 (-0.023 to +0.058) | 0.306 / 0.339 |
| | SPUQ | | 0.592 | +0.008 (-0.036 to +0.049) | 0.360 / 0.382 |
| | BSDetector | | 0.608 | -0.008 (-0.052 to +0.033) | 0.309 / 0.332 |
| | SelfCheckGPT | | 0.406 | +0.194 (+0.115 to +0.277)* | – (not a probability) |
| | 1S top-2 | | 0.577 | +0.023 (-0.033 to +0.079) | 0.089 / 0.249 |
| | 2S top-2 | | 0.607 | -0.006 (-0.060 to +0.045) | 0.089 / 0.247 |
| Qwen3.8 Flash | PCS | 308 | **0.488** | – | 0.336 / 0.393 |
| | Self-consistency | | 0.501 | -0.013 (-0.057 to +0.031) | 0.349 / 0.402 |
| | SPUQ | | 0.524 | -0.035 (-0.074 to +0.002) | 0.371 / 0.407 |
| | BSDetector | | 0.538 | -0.050 (-0.099 to -0.001)* | 0.337 / 0.371 |
| | SelfCheckGPT | | 0.403 | +0.086 (+0.026 to +0.144)* | – (not a probability) |
| | 1S top-2 | | 0.523 | -0.035 (-0.093 to +0.025) | 0.418 / 0.423 |
| | 2S top-2 | | 0.514 | -0.025 (-0.080 to +0.028) | 0.389 / 0.395 |

Average relative AUROC improvement of PCS: vs Self-consistency +0.2%; vs SPUQ -3.3%; vs BSDetector -9.3%; vs SelfCheckGPT +30.6%; vs 1S top-2 -5.5%; vs 2S top-2 -6.9%.

### RQ3: several models

Combined prediction = majority of the models' sampled original answers. MV = share of models agreeing with it; pooled SC = share of all samples of the original (every model; same number of queries as PCS) agreeing with it.

| LLMs | Queries | Acc. | MV | Pooled SC | PCS | PCS − MV (95% CI) | PCS − pooled SC (95% CI) | ECE PCS / pooled SC |
|---|---|---|---|---|---|---|---|---|
| H + DS | 18 | 0.529 | 0.559 | 0.576 | **0.607** | +0.049 (-0.003 to +0.101) | +0.031 (-0.008 to +0.067) | 0.290 / 0.305 |
| H + Q3 | 18 | 0.565 | 0.483 | 0.463 | **0.451** | -0.032 (-0.087 to +0.022) | -0.013 (-0.056 to +0.030) | 0.274 / 0.282 |
| DS + Q3 | 18 | 0.529 | 0.492 | 0.544 | **0.574** | +0.082 (+0.028 to +0.138)* | +0.030 (-0.006 to +0.065) | 0.261 / 0.271 |
| H + DS + Q3 | 27 | 0.536 | 0.527 | 0.556 | **0.575** | +0.048 (-0.006 to +0.104) | +0.019 (-0.022 to +0.060) | 0.245 / 0.270 |

**Average relative AUROC improvement of PCS: vs MV +6.9%; vs pooled SC +2.8%.**

### RQ4: contribution of each MR

Each MR alone (AUROC of 'this version agrees with the prediction'), uniform weights, PCS:

| LLM | MR1 | MR2 | MR3 | MR4 | MR5 | MR6 | MR7 | MR8 | Uniform | PCS |
|---|---|---|---|---|---|---|---|---|---|---|
| Claude Haiku 5.5 | 0.531 | 0.566 | 0.564 | 0.530 | 0.560 | 0.550 | 0.540 | 0.477 | 0.538 | **0.516** |
| DeepSeek V4.1 Flash | 0.558 | 0.557 | 0.558 | 0.542 | 0.576 | 0.534 | 0.537 | 0.586 | 0.601 | **0.600** |
| Qwen3.8 Flash | 0.482 | 0.518 | 0.518 | 0.498 | 0.531 | 0.505 | 0.521 | 0.459 | 0.499 | **0.488** |

PCS refitted without one MR (change vs full PCS):

| LLM | PCS (all) | without MR1 | without MR2 | without MR3 | without MR4 | without MR5 | without MR6 | without MR7 | without MR8 |
|---|---|---|---|---|---|---|---|---|---|
| Claude Haiku 5.5 | **0.516** | 0.522 (+0.006) | 0.516 (+0.000) | 0.511 (-0.005) | 0.521 (+0.005) | 0.516 (+0.000) | 0.516 (+0.000) | 0.518 (+0.002) | 0.560 (+0.044) |
| DeepSeek V4.1 Flash | **0.600** | 0.594 (-0.006) | 0.598 (-0.002) | 0.599 (-0.001) | 0.600 (-0.000) | 0.597 (-0.003) | 0.607 (+0.006) | 0.599 (-0.001) | 0.597 (-0.003) |
| Qwen3.8 Flash | **0.488** | 0.502 (+0.013) | 0.484 (-0.004) | 0.485 (-0.004) | 0.495 (+0.007) | 0.485 (-0.004) | 0.488 (+0.000) | 0.488 (-0.001) | 0.504 (+0.015) |

Fitted weights (original first):

| LLM | Original | MR1 | MR2 | MR3 | MR4 | MR5 | MR6 | MR7 | MR8 |
|---|---|---|---|---|---|---|---|---|---|
| Claude Haiku 5.5 | 0.09 | 0.04 | 0.00 | 0.16 | 0.20 | 0.07 | 0.00 | 0.14 | 0.31 |
| DeepSeek V4.1 Flash | 0.09 | 0.08 | 0.15 | 0.08 | 0.08 | 0.24 | 0.20 | 0.02 | 0.07 |
| Qwen3.8 Flash | 0.15 | 0.14 | 0.10 | 0.20 | 0.12 | 0.04 | 0.00 | 0.09 | 0.17 |

## Study 3: Bug localization (4,568 test cases; RQ2 on a 2,000-case subsample)

### RQ1: PCS vs matched self-consistency

| LLM | n | Acc. | SC | PCS | PCS − SC (95% CI) | PCS ECE / Brier | SC ECE / Brier | PCS + Platt | SC + Platt | SC + isotonic |
|---|---|---|---|---|---|---|---|---|---|---|
| Claude Haiku 5.5 | 4568 | 0.794 | 0.738 | **0.847** | +0.109 (+0.082 to +0.133)* | 0.058 / 0.116 | 0.112 / 0.141 | 0.048 / 0.116 | 0.017 / 0.130 | 0.002 / 0.128 |
| DeepSeek V4.1 Flash | 4568 | 0.733 | 0.776 | **0.776** | -0.000 (-0.013 to +0.014) | 0.088 / 0.167 | 0.122 / 0.177 | 0.017 / 0.156 | 0.033 / 0.155 | 0.007 / 0.153 |
| Qwen3.8 Flash | 4568 | 0.791 | 0.781 | **0.775** | -0.006 (-0.026 to +0.014) | 0.083 / 0.144 | 0.102 / 0.147 | 0.026 / 0.134 | 0.043 / 0.135 | 0.007 / 0.133 |

**Average relative AUROC improvement of PCS over SC: +4.6%.** Platt / isotonic: ECE / Brier.

### RQ2: PCS vs black-box confidence methods

| LLM | Method | n | AUROC | PCS − method (95% CI) | ECE / Brier |
|---|---|---|---|---|---|
| Claude Haiku 5.5 | PCS | 2000 | **0.844** | – | 0.064 / 0.118 |
| | Self-consistency | | 0.738 | +0.106 (+0.075 to +0.137)* | 0.114 / 0.143 |
| | SPUQ | | 0.799 | +0.045 (+0.015 to +0.077)* | 0.081 / 0.128 |
| | BSDetector | | 0.778 | +0.066 (+0.023 to +0.110)* | 0.072 / 0.128 |
| | SelfCheckGPT | | 0.704 | +0.140 (+0.097 to +0.185)* | – (not a probability) |
| | 1S top-2 | | 0.802 | +0.042 (+0.002 to +0.083)* | 0.172 / 0.180 |
| | 2S top-2 | | 0.798 | +0.046 (-0.002 to +0.097) | 0.207 / 0.198 |
| DeepSeek V4.1 Flash | PCS | 2000 | **0.781** | – | 0.087 / 0.164 |
| | Self-consistency | | 0.787 | -0.006 (-0.024 to +0.011) | 0.123 / 0.173 |
| | SPUQ | | 0.780 | +0.001 (-0.017 to +0.020) | 0.148 / 0.174 |
| | BSDetector | | 0.784 | -0.003 (-0.024 to +0.019) | 0.143 / 0.179 |
| | SelfCheckGPT | | 0.765 | +0.016 (-0.004 to +0.037) | – (not a probability) |
| | 1S top-2 | | 0.795 | -0.014 (-0.044 to +0.017) | 0.135 / 0.177 |
| | 2S top-2 | | 0.746 | +0.035 (+0.007 to +0.063)* | 0.171 / 0.221 |
| Qwen3.8 Flash | PCS | 877 | **0.830** | – | 0.112 / 0.116 |
| | Self-consistency | | 0.849 | -0.019 (-0.059 to +0.025) | 0.084 / 0.116 |
| | SPUQ | | 0.815 | +0.016 (-0.018 to +0.052) | 0.091 / 0.115 |
| | BSDetector | | 0.865 | -0.035 (-0.076 to +0.010) | 0.083 / 0.107 |
| | SelfCheckGPT | | 0.809 | +0.022 (-0.022 to +0.069) | – (not a probability) |
| | 1S top-2 | | 0.722 | +0.108 (+0.054 to +0.163)* | 0.230 / 0.253 |
| | 2S top-2 | | 0.804 | +0.026 (-0.018 to +0.075) | 0.205 / 0.226 |

Average relative AUROC improvement of PCS: vs Self-consistency +4.6%; vs SPUQ +2.6%; vs BSDetector +1.4%; vs SelfCheckGPT +8.2%; vs 1S top-2 +6.2%; vs 2S top-2 +4.5%.

### RQ3: several models

Combined prediction = majority of the models' sampled original answers. MV = share of models agreeing with it; pooled SC = share of all samples of the original (every model; same number of queries as PCS) agreeing with it.

| LLMs | Queries | Acc. | MV | Pooled SC | PCS | PCS − MV (95% CI) | PCS − pooled SC (95% CI) | ECE PCS / pooled SC |
|---|---|---|---|---|---|---|---|---|
| H + DS | 18 | 0.811 | 0.671 | 0.795 | **0.817** | +0.147 (+0.123 to +0.171)* | +0.023 (+0.007 to +0.040)* | 0.112 / 0.078 |
| H + Q3 | 18 | 0.796 | 0.741 | 0.823 | **0.844** | +0.103 (+0.082 to +0.123)* | +0.021 (+0.007 to +0.037)* | 0.064 / 0.084 |
| DS + Q3 | 18 | 0.796 | 0.660 | 0.778 | **0.779** | +0.118 (+0.096 to +0.143)* | +0.001 (-0.011 to +0.013) | 0.116 / 0.097 |
| H + DS + Q3 | 27 | 0.824 | 0.721 | 0.801 | **0.804** | +0.084 (+0.064 to +0.104)* | +0.003 (-0.014 to +0.021) | 0.098 / 0.090 |

**Average relative AUROC improvement of PCS: vs MV +16.3%; vs pooled SC +1.5%.**

### RQ4: contribution of each MR

Each MR alone (AUROC of 'this version agrees with the prediction'), uniform weights, PCS:

| LLM | MR1 | MR2 | MR3 | MR4 | MR5 | MR6 | MR7 | MR8 | Uniform | PCS |
|---|---|---|---|---|---|---|---|---|---|---|
| Claude Haiku 5.5 | 0.710 | 0.664 | 0.742 | 0.693 | 0.646 | 0.681 | 0.660 | 0.672 | 0.843 | **0.847** |
| DeepSeek V4.1 Flash | 0.660 | 0.678 | 0.661 | 0.678 | 0.678 | 0.663 | 0.678 | 0.621 | 0.774 | **0.776** |
| Qwen3.8 Flash | 0.671 | 0.664 | 0.664 | 0.692 | 0.653 | 0.645 | 0.652 | 0.622 | 0.781 | **0.775** |

PCS refitted without one MR (change vs full PCS):

| LLM | PCS (all) | without MR1 | without MR2 | without MR3 | without MR4 | without MR5 | without MR6 | without MR7 | without MR8 |
|---|---|---|---|---|---|---|---|---|---|
| Claude Haiku 5.5 | **0.847** | 0.840 (-0.006) | 0.846 (-0.001) | 0.822 (-0.025) | 0.846 (-0.001) | 0.846 (-0.001) | 0.845 (-0.002) | 0.844 (-0.003) | 0.838 (-0.009) |
| DeepSeek V4.1 Flash | **0.776** | 0.772 (-0.004) | 0.770 (-0.006) | 0.774 (-0.002) | 0.771 (-0.004) | 0.771 (-0.005) | 0.772 (-0.003) | 0.770 (-0.006) | 0.779 (+0.004) |
| Qwen3.8 Flash | **0.775** | 0.767 (-0.009) | 0.770 (-0.006) | 0.767 (-0.008) | 0.762 (-0.013) | 0.772 (-0.003) | 0.775 (-0.001) | 0.773 (-0.002) | 0.787 (+0.012) |

Fitted weights (original first):

| LLM | Original | MR1 | MR2 | MR3 | MR4 | MR5 | MR6 | MR7 | MR8 |
|---|---|---|---|---|---|---|---|---|---|
| Claude Haiku 5.5 | 0.06 | 0.08 | 0.07 | 0.24 | 0.23 | 0.03 | 0.13 | 0.12 | 0.03 |
| DeepSeek V4.1 Flash | 0.11 | 0.11 | 0.14 | 0.12 | 0.14 | 0.08 | 0.09 | 0.12 | 0.09 |
| Qwen3.8 Flash | 0.09 | 0.14 | 0.10 | 0.15 | 0.13 | 0.05 | 0.09 | 0.09 | 0.18 |
