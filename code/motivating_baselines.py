"""Baseline confidences for the motivating example (Figure 1): Juliet bug localization case 3349
(CWE191_Integer_Underflow__int64_t_fscanf_multiply_11), Claude Haiku 5.5, answer line 11 (flaw lines 7 and 13).

    python code/motivating_baselines.py   ->  results/motivating_baselines.json

Every score is taken from final_tables.code_study("loc"), the code behind Tables 5-9; nothing is rescored here.
Also lists the line each SPUQ perturbation answered and Haiku's raw 1S reply.
"""
import json
import pickle

import numpy as np

import api_baselines as B
import api_run as A
import final_tables as FT
import nct2_loc as NL
import text_baselines as TB
from config import RESULTS

IDX, MODEL = 3349, "haiku"


def main():
    E = pickle.load(open(FT.API_DIR.parent / "export_loc_api.pkl", "rb"))
    n = [int(i) for i in E[("single", MODEL)]["ids"]].index(IDX)
    p = FT.code_study("loc")[0]["per"][MODEL]
    b = p["base"]
    raw = {r["m"]: r["raw"] for r in map(json.loads, open(B.OUT / f"loc_{MODEL}.jsonl")) if r["idx"] == IDX}
    g = NL.parse(raw["1S"])
    refl = [FT.bsd_score(raw[k]) for k in ("bsd1", "bsd2")]
    out = {
        "case": IDX, "model": MODEL, "original_answer": int(E[("single", MODEL)]["samples"][n][0]) + 1,
        "in_rq2_baseline_subset": bool(p["sub"][n]),
        "pcs_learned": round(float(E[("single", MODEL)]["pcs"][n]), 4),
        "self_consistency": float(b["Self-consistency"][n]),
        "spuq": {"confidence": float(b["SPUQ"][n]),
                 "answers": {v: A.answer_line(raw[f"spuq_{v}"]) for v in TB.SPUQ_VARIANTS + ["temp"]}},
        "verbalized_1s_top2": {"confidence": float(b["1S top-2"][n]), "raw": raw["1S"],
                               "candidates": [{"line": g["G1"], "probability": g["P1"]},
                                              {"line": g["G2"], "probability": g["P2"]}]},
        "verbalized_2s_top2": {"confidence": float(b["2S top-2"][n])},
        "bsdetector": {"confidence": float(b["BSDetector"][n]), "self_reflection": float(np.mean(refl))},
        "selfcheckgpt_unigram": round(float(b["SelfCheckGPT"][n]), 4),
    }
    (RESULTS / "motivating_baselines.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
