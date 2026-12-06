# Reproduction package: Perceived Confidence Scoring of Black-Box LLMs with Metamorphic Relations

This package contains the code, data and recorded model replies behind the paper's results (TOSEM submission). It
can recompute every table and the motivating example **without API calls**, on a CPU.

For using PCS on your own data, use the library instead: `pip install "pcs-annotator[code]"`
(<https://pypi.org/project/pcs-annotator/2.1.0/>, <https://github.com/salsina/PCS-Python-Library>).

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
| Sec. 6.1: unanimity vs PCS gain (Spearman ρ = 0.32 over 15 cells, p = 0.24; text cells ρ = 0.34) | `sample_diversity.py` | `results/sample_diversity.md` |
| PCS for the code tasks (used by the tables) | `unified_eval.py --task cls / loc` | `results/unified_{ct,nct}_api.md`, `data/api_runs/export_*_api.pkl` |

`results/` ships with the outputs reported in the paper; `reproduce.sh` overwrites them.

## Code (`code/`)

**Method**

| File | Contents |
|---|---|
| `refactor_c.py` | Program transformations M4–M11 (Sec. 4.2, Table 3, Appendix A.2), built on tree-sitter |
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
| `text_study.py` | Text datasets (Table 10), label parser; `PCS_TEXT_SET` chooses the rewrites (see below) |
| `text_mr_b3.py` | The M1–M3 rewrites with GPT-6 Luna and the three prompts, and their check by a judge model (Gemma 4 31B) |
| `build_secvuleval_variants.ipynb` | Applies the program transformations to all SecVulEval functions; selects the pool of 1,199 functions that every relation changes |
| `make_split.py`, `make_dedup.py` | Leakage groups and near-duplicate removal; the 658 calibration functions are seed 0 (`data/dedup/split_s00.csv`) |
| `make_fresh.py` | The 308 test functions, disjoint from the calibration pool (Sec. 5.5) |
| `common.py`, `config.py` | Shared helpers; paths (`PCS_DATA`, `PCS_RESULTS` override `data/` and `results/`) |
| `test_refactor_c.py` | Compiles programs with gcc before and after every transformation and compares their output |

## Data (`data/`, 135 MB)

| Path | Contents |
|---|---|
| `juliet_locate_cwe/cases.parquet` | 7,331 Juliet cases with split, flaw lines and all 8 program variants (calibration 2,763, test 4,568) |
| `metamorphic_data_1199/`, `metamorphic_data_fresh/` | SecVulEval calibration pool and test set, original and 8 variants each |
| `dedup/split_s00.csv`, `fresh_set.csv`, `split.csv` | Calibration functions (658), test functions (308) with labels and leakage groups, leakage groups of the pool |
| `text_study/data/*.csv` | The three text datasets (Gossipcop 393, Politifact 135, Sentiment 405) |
| `text_study/mr.jsonl` | Their M1–M3 rewrites by GPT-6 Luna (2,799 rows), used in the paper |
| `text_study/judge_gemma.jsonl` | Judge verdicts on 150 of these rewrites (50 per relation): meaning preserved, label kept |
| `api_runs/unified/<model>.jsonl` | Every PCS and self-consistency reply for the code tasks |
| `api_runs/baselines/{cls,loc}_<model>.jsonl` | Baseline replies for the code tasks |
| `text_study/labels_<model>.jsonl`, `text_study/base_<model>.jsonl` | Text labels (PCS and self-consistency) and text baseline replies |
| `text_study_original/` | The same files for the first version's rewrites (LLaMA-3.1-8B-Instruct, earlier prompts) |

Models: `haiku` = Claude Haiku 5.5, `deepseek` = DeepSeek V4.1 Flash, `qwen38` = Qwen3.8 Flash, all through
OpenRouter with reasoning off (queried November 2026). Each reply row keeps the raw text, token counts and cost.

Sources and licences: Juliet C/C++ 1.3 (NIST SARD test suite 112, public domain); SecVulEval
(<https://huggingface.co/datasets/arag0rn/SecVulEval>); FakeNewsNet (Gossipcop, Politifact); Multiclass Sentiment
Analysis (<https://huggingface.co/datasets/Sp1786/multiclass-sentiment-analysis-dataset>). The processed subsets are
redistributed for reproducibility under the original terms.

## Text rewrites M1–M3

The paper's rewrites are written by GPT-6 Luna (OpenRouter, reasoning off, no temperature, up to 1,500 tokens) with the
prompts in `code/text_mr_b3.py`. Each prompt asks for one meaning-preserving edit in every eligible sentence and lists
the safe forms (M1 voice change, M2 double negation such as "did not fail to", M3 true synonyms). The same prompts are
the default of pcs-annotator 2.1.0.

- **Judge check**: Gemma 4 31B (local vLLM, temperature 0) judged 50 rewrites per relation (seed 0; Gossipcop 17,
  Politifact 17, Sentiment 16). Meaning preserved: M1 48/50 (96%), M2 42/50 (84%), M3 49/50 (98%); label still
  correct: 49/50 for each relation. `python code/text_mr_b3.py summary` prints these numbers.
- **Refusals**: for 23 of the 2,799 rewrites (M1 6, M2 13, M3 4) Luna replied with a refusal message instead of a
  rewrite. They are kept as recorded and were labelled like every other rewrite, so the tables include them.
- **First version**: `PCS_TEXT_SET=original ./reproduce.sh` recomputes the text results with the first version's
  rewrites (LLaMA-3.1-8B-Instruct at temperature 0.2) in `data/text_study_original/`.

## Collecting new replies

```bash
export OPENROUTER_API_KEY=...
python code/api_run.py --model haiku --budget 5      # appends to data/api_runs/unified/haiku.jsonl, resumes
python code/api_baselines.py --cap 9                 # all baseline calls for the three models
python code/text_mr_b3.py gen                        # the text rewrites M1-M3 (GPT-6 Luna)
```

Both resume from the rows already saved, so with the included files they make no calls. To collect fresh replies,
point `PCS_DATA` at an empty copy of `data/` without the reply files. Replies are sampled without a fixed seed, so
fresh runs give close but not identical numbers.

## Notes

- `reproduce.sh` reruns the scoring only. The first localization run computes the line alignment for all cases and
  caches it in `data/juliet_locate_cwe/line_maps.pkl`.
- The scripts are the ones used for the paper, with paths made relative, helpers from unrelated experiments moved into
  `common.py`, and code paths for fine-tuned models (not part of the paper) removed.
- Rebuilding the SecVulEval sets needs the full transformed SecVulEval (`data/metamorphic_data/`, 158 MB, not
  included), which `build_secvuleval_variants.ipynb` regenerates.
