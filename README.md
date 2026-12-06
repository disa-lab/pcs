# Perceived Confidence Scoring of Black-Box LLMs with Metamorphic Relations

Code, data and recorded model replies behind the results of *Perceived Confidence Scoring of Black-Box LLMs with
Metamorphic Relations*. Every table and the motivating example can be recomputed **without API calls**, on a CPU.

To use PCS on your own data, install the library instead: `pip install "pcs-annotator[code]"`
(<https://pypi.org/project/pcs-annotator/>, source: <https://github.com/salsina/PCS-Python-Library>).

## PCS in brief

A black-box LLM gives an answer but no reliable confidence. PCS estimates one from the model's consistency:

1. Rewrite the input with **metamorphic relations (MRs)**: changes that keep the meaning, so the correct answer stays
   the same.
2. Ask the model about the original input and each rewrite (one query per version).
3. The **confidence** of the predicted answer is the weighted share of versions that give that answer. Several models
   can be combined, with one weight per version and per model.

Weights are equal by default (no labelled data needed) or fitted on labelled examples by constrained least squares
(non-negative, summing to 1). PCS is compared with self-consistency using the same number of queries, and with
SPUQ, BSDetector, SelfCheckGPT and verbalized top-2 confidence (one-stage and two-stage).

### Tasks and data

| Task | Answer | Data | MRs |
|---|---|---|---|
| Text classification | label | Gossipcop (393 news articles, Real/Fake), Politifact (135, Real/Fake), Sentiment (405, Positive/Negative/Neutral) | M1–M3 |
| C/C++ vulnerability classification | Vulnerable / Not vulnerable | SecVulEval functions: 658 for calibration, 308 for testing | M4–M11 |
| C/C++ bug localization | line number | Juliet C/C++ 1.3 test cases: 2,763 for calibration, 4,568 for testing | M4–M11 |

Models: Claude Haiku 5.5 (`haiku`), DeepSeek V4.1 Flash (`deepseek`) and Qwen3.8 Flash (`qwen38`), all through
OpenRouter with reasoning off.

### Metamorphic relations

**Text (M1–M3)**: written by an LLM (GPT-6 Luna) with one prompt per relation (`code/text_mr.py`). Each prompt asks
for one meaning-preserving edit in every eligible sentence and lists the safe forms.

| MR | Change | Example |
|---|---|---|
| M1 | Active ↔ passive voice | The committee approved the plan. → The plan was approved by the committee. |
| M2 | Double negation | The team won the final. → The team did not lose the final. |
| M3 | Synonym replacement | The company bought a large building. → The company purchased a big building. |

A judge model (Gemma 4 31B) checked 50 rewrites per relation: the meaning was preserved in 96% (M1), 84% (M2) and
98% (M3), and the original label was still correct in 98% of each.

**Code (M4–M11)**: rule-based edits on the tree-sitter syntax tree (`code/refactor_c.py`). An edit that would
introduce a syntax error is dropped, and a relation that does not apply leaves the function unchanged. The
relations were checked to preserve program behaviour by compiling and running programs before and after each
transformation (`code/test_refactor_c.py`).

| MR | Change | Example |
|---|---|---|
| M4 | Rename variables and parameters | `int count = 0;` → `int var1 = 0;` |
| M5 | Swap if/else branches and negate the condition | `if (p) A; else B;` → `if (!p) { B; } else { A; }` |
| M6 | Insert dead code | adds a block that never runs: `if (0) { ... }` |
| M7 | Insert comments | adds `/* The following statement is part of the normal flow. */` |
| M8 | Add braces to single-statement blocks | `if (n < 10) count++;` → `if (n < 10) { count++; }` |
| M9 | Reverse comparisons | `n < 10` → `10 > n` |
| M10 | Make conditions explicit | `if (p)` → `if (p != 0)` |
| M11 | Combination | M8, M10, compound-assignment expansion (`x += y` → `x = x + (y)`), M9, M5 and M4 together |

For bug localization, a line predicted on a rewritten function is mapped back to the original function before the
answers are compared (line alignment, `line_map` in `code/juliet_locate.py`).

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
./reproduce.sh                                       # rewrites results/
```

Tested with Python 3.14 (numpy 2.5, pandas 3.0, scipy 1.18, scikit-learn 1.9).

## What produces what

| Paper | Script | Output |
|---|---|---|
| Table 5 (RQ1), Table 6 (RQ2), Table 7 (RQ3), Tables 8–9 (RQ4) | `final_tables.py` | `results/final_rq1-4.md` |
| Figure 1: the case | `find_motivating_case.py --model haiku` | `results/motivating_cases_haiku.json` |
| Figure 1: baseline confidences | `motivating_baselines.py` | `results/motivating_cases_haiku.json` (`baselines` field; the script writes `results/motivating_baselines.json`) |
| Sec. 6.1: unanimity of self-consistency samples vs PCS gain | `sample_diversity.py` | `results/sample_diversity.md` |
| PCS for the code tasks (used by the tables) | `unified_eval.py --task cls / loc` | `results/unified_{ct,nct}_api.md`, `data/api_runs/export_*_api.pkl` |
| Judge check of the text rewrites | `text_mr.py summary` | printed |

`results/` ships with the outputs reported in the paper; `reproduce.sh` overwrites them.

## Code (`code/`)

**Method**

| File | Contents |
|---|---|
| `refactor_c.py` | Program transformations M4–M11 (Sec. 4.2, Table 3, Appendix A.2), built on tree-sitter |
| `text_mr.py` | Text rewrites M1–M3 (prompts, generation with GPT-6 Luna) and their judge check (Gemma 4 31B) |
| `juliet_locate.py` | Juliet preprocessing and split (Sec. 5.6), localization prompt (B.7), line alignment `line_map` (Sec. 4.4) |
| `evaluate.py` | Version names, AUROC, constrained least-squares weights: `fit_single` (Eq. 3), `fit_joint` (Eq. 5) |
| `unified_eval.py` | PCS for vulnerability classification and bug localization (Algorithm 1, Eqs. 1–2), RQ3 combinations |
| `text_cv.py` | Text agreement features and the repeated stratified 5-fold cross-validation (Sec. 5.4) |
| `final_tables.py` | All tables: PCS, every baseline, recalibration, bootstrap confidence intervals |

**Collecting model replies** (needs an OpenRouter key; the replies are already included)

| File | Contents |
|---|---|
| `api_run.py` | PCS and matched self-consistency queries for both code tasks (Sec. 5.2) |
| `api_baselines.py` | Text labels and all baseline queries (SPUQ, 1S/2S, BSDetector) for the three tasks (Sec. 5.7) |
| `llm_label.py`, `ct_freetext_gen.py` | Vulnerability-classification prompt (B.6) and label parser |
| `text_baselines.py`, `spuq.py`, `ct2_baselines.py`, `nct2_loc.py` | Baseline prompts, perturbations and parsers |
| `nocall_baselines.py` | SelfCheckGPT (unigram) and Platt / isotonic recalibration |

**Building the datasets** (the prepared data is already included)

| File | Contents |
|---|---|
| `text_study.py` | Text datasets (Table 10), prompts and label parser |
| `build_secvuleval_variants.ipynb` | Applies the program transformations to all SecVulEval functions; selects the pool of 1,199 functions that every relation changes |
| `make_split.py`, `make_dedup.py` | Leakage groups and near-duplicate removal; the 658 calibration functions are seed 0 (`data/dedup/split_s00.csv`) |
| `make_fresh.py` | The 308 test functions, disjoint from the calibration pool (Sec. 5.5) |
| `common.py`, `config.py` | Shared helpers; paths (`PCS_DATA`, `PCS_RESULTS` override `data/` and `results/`) |
| `test_refactor_c.py` | Compiles programs with gcc before and after every transformation and compares their output |

## Data (`data/`)

| Path | Contents |
|---|---|
| `juliet_locate_cwe/cases.parquet` | 7,331 Juliet cases with split, flaw lines and all 8 program variants (calibration 2,763, test 4,568) |
| `metamorphic_data_1199/`, `metamorphic_data_fresh/` | SecVulEval calibration pool and test set, original and 8 variants each |
| `dedup/split_s00.csv`, `fresh_set.csv`, `split.csv` | Calibration functions (658), test functions (308) with labels and leakage groups, leakage groups of the pool |
| `text_study/data/*.csv` | The three text datasets |
| `text_study/mr.jsonl` | Their M1–M3 rewrites (2,799 rows) |
| `text_study/judge_gemma.jsonl` | Judge verdicts on 150 rewrites (50 per relation): meaning preserved, label still correct |
| `api_runs/unified/<model>.jsonl` | Every PCS and self-consistency reply for the code tasks |
| `api_runs/baselines/{cls,loc}_<model>.jsonl` | Baseline replies for the code tasks |
| `text_study/labels_<model>.jsonl`, `text_study/base_<model>.jsonl` | Text labels (PCS and self-consistency) and text baseline replies |

Each reply row keeps the raw text, token counts and cost.

Sources and licences: Juliet C/C++ 1.3 (NIST SARD test suite 112, public domain); SecVulEval
(<https://huggingface.co/datasets/arag0rn/SecVulEval>); FakeNewsNet (Gossipcop, Politifact); Multiclass Sentiment
Analysis (<https://huggingface.co/datasets/Sp1786/multiclass-sentiment-analysis-dataset>). The processed subsets are
redistributed for reproducibility under the original terms.

## Collecting new replies

```bash
export OPENROUTER_API_KEY=...
python code/api_run.py --model haiku --budget 5      # appends to data/api_runs/unified/haiku.jsonl, resumes
python code/api_baselines.py --cap 9                 # all baseline calls for the three models
python code/text_mr.py gen                           # the text rewrites M1-M3
```

All three resume from the rows already saved, so with the included files they make no calls. To collect fresh
replies, point `PCS_DATA` at an empty copy of `data/` without the reply files. Replies are sampled without a fixed
seed, so fresh runs give close but not identical numbers.

## Notes

- `reproduce.sh` reruns the scoring only. The first localization run computes the line alignment for all cases and
  caches it in `data/juliet_locate_cwe/line_maps.pkl`.
- Caveat: Text rewrites are used as recorded. For 23 of the 2,799 rewrites the generator replied with a refusal message
  instead of a rewrite; these are kept and were labelled like the others.
- Rebuilding the SecVulEval sets needs the full transformed SecVulEval (`data/metamorphic_data/`, 158 MB, not
  included), which `build_secvuleval_variants.ipynb` regenerates.
