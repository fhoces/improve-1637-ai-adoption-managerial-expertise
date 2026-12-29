"""One command runs all: python3 code/run_all.py <inputs folder> [<output folder>]

Builds Table 3, column (2) of the paper (IV, ln managerial vacancies on AI Share x 100) and column (1) (OLS)
from the files in <inputs folder>. Never run on the authors' data here: only on made-up files.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pipeline as P  # noqa: E402
import fe_iv  # noqa: E402


def build(inputs, settings):
    P.SETTINGS.clear()
    P.SETTINGS.update(settings)
    P.COUNTS.clear()
    s = settings
    D = P.read_inputs(inputs)
    p = P.clean_postings(D["postings"])
    ps = D["posting_skills"]
    if s["relatedness_universe"] == "all":
        universe = set(p["posting_id"])
    elif s["relatedness_universe"] == "matched":
        universe = set(p.merge(D["link"], on="employer")["posting_id"])
    else:
        raise SystemExit("STOP: unknown relatedness_universe")
    p["ai"], rel = P.ai_related(p, ps, s, universe)
    p["software"] = P.software_flags(p, ps, D["skills"], s)
    fy, matched = P.firm_year(p, D["link"])
    w = P.cz_industry_shares(D["cbp"], D["cz"], s)
    ind = P.industry_ai_shares(p, s)
    bart = P.exposure(matched, w, ind, D["cz"], s)
    ctrl = P.controls(D["compustat"])
    d = P.sample(fy, ctrl, bart, s)
    return p, fy, bart, d


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: python3 code/run_all.py <inputs folder> [<output folder>]")
    inputs = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE.parent / "out"
    out.mkdir(parents=True, exist_ok=True)
    settings = json.loads((HERE / "settings.json").read_text())
    p, fy, bart, d = build(inputs, settings)
    args = dict(y="ln_managers", endog="ai_share_x100", instr="bartik", exog=P.CONTROLS, firm="gvkey", year="year",
                singletons=settings["drop_singletons"], dof_adjust=settings["dof_adjust"])
    iv = fe_iv.fit(d, iv=True, **args)
    ols = fe_iv.fit(d, iv=False, **args)
    lines = [
        "Table 3 of the paper, built on the files in the inputs folder given (made-up files here, never the authors' data).",
        f"postings after cleaning: {len(p)}; AI-related: {int(p['ai'].sum())}",
        f"company-years in the regression: {iv['N']}; companies: {iv['firms']}; singletons dropped: {iv['dropped_singletons']}",
        f"column (2) IV, AI Share: {iv['beta']:.4f} ({iv['se']:.4f}); percent per point = {100 * (np.exp(iv['beta']) - 1):.2f}",
        f"first stage: coefficient {iv['first_stage_coef']:.4f}; Kleibergen-Paap F {iv['kp_f']:.1f}",
        f"column (1) OLS, AI Share: {ols['beta']:.4f} ({ols['se']:.4f})",
    ] + [f"{k}: {v}" for k, v in P.COUNTS.items()]
    (out / "result.txt").write_text("\n".join(lines) + "\n")
    d.to_csv(out / "panel.csv", index=False)
    print("\n".join(lines))
    return iv, ols, d


if __name__ == "__main__":
    main()
