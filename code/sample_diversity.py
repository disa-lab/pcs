"""Sample diversity vs PCS gain over self-consistency (RQ1), paper models x 5 datasets (15 cells). No new calls.

    python code/sample_diversity.py  ->  results/sample_diversity.md  (Spearman rho in Sec. 6.1)

Unanimity rate = share of test items whose K+1 samples of the original input (text 4, code 9) all give the same
parseable answer, i.e. matched SC = 1. Samples and test items come from final_tables.text_study / code_study, the code
behind results/final_rq1-4.md; PCS - SC is read from the RQ1 tables there (run final_tables.py first).
"""
import re

import numpy as np
from scipy.stats import spearmanr

import final_tables as FT

from config import RESULTS as RES


def rq1_gains():
    """{(study, dataset, model name): PCS - SC} from the RQ1 tables of final_rq1-4.md."""
    gains, study, rq1 = {}, None, False
    for line in (RES / "final_rq1-4.md").read_text().splitlines():
        if line.startswith("## Study"):
            study = line.split(":")[1].split("(")[0].strip()
        if line.startswith("### "):
            rq1 = line.startswith("### RQ1")
            continue
        if study and line.startswith("| ") and rq1:
            c = [x.strip() for x in line.strip("|").split("|")]
            if study == "Text classification" and c[0] in ("Gossipcop", "Politifact", "Sentiment"):
                gains[(c[0], c[1])] = float(re.match(r"[+-]?\d\.\d+", c[6]).group())
            elif study != "Text classification" and c[0] in FT.NAME.values():
                gains[(study, c[0])] = float(re.match(r"[+-]?\d\.\d+", c[5]).group())
    return gains


def main():
    gains = rq1_gains()
    rows = []
    for blk in FT.text_study():
        for m in FT.M:
            sc = blk["per"][m]["base"]["Self-consistency"]
            rows.append(("text", blk["title"], FT.NAME[m], float(np.mean(sc == 1.0)), gains[(blk["title"], FT.NAME[m])], len(sc)))
    for task, study in (("cls", "Vulnerability classification"), ("loc", "Bug localization")):
        blk = FT.code_study(task)[0]
        for m in FT.M:
            sc = blk["per"][m]["base"]["Self-consistency"]
            rows.append(("code", study, FT.NAME[m], float(np.mean(sc == 1.0)), gains[(study, FT.NAME[m])], len(sc)))
    assert len(rows) == 15, len(rows)

    def corr(sel):
        r = [x for x in rows if sel(x)]
        rho, p = spearmanr([x[3] for x in r], [x[4] for x in r])
        return len(r), rho, p

    md = ["# Sample diversity vs PCS gain over self-consistency (RQ1)", "",
          "Unanimity rate: share of test items whose K+1 samples of the original input (text 4, code 9) all give the "
          "same parseable answer (matched SC = 1). Same samples and test items as the RQ1 tables; PCS − SC (AUROC) from "
          "`final_rq1-4.md`. No new API calls (`sample_diversity.py`).", "",
          "| Task | Dataset | LLM | n | Unanimity rate | PCS − SC |", "|---|---|---|---|---|---|"]
    md += [f"| {t} | {d} | {m} | {n} | {u:.3f} | {g:+.3f} |" for t, d, m, u, g, n in rows]
    md += ["", "| Cells | n | Spearman ρ | p |", "|---|---|---|---|"]
    for lab, sel in (("All", lambda x: True), ("Text", lambda x: x[0] == "text"), ("Code", lambda x: x[0] == "code")):
        n, rho, p = corr(sel)
        md.append(f"| {lab} | {n} | {rho:+.3f} | {p:.4f} |")
    md += ["", "Code has only 6 cells, so its p-value is coarse."]
    (RES / "sample_diversity.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
