"""Checks of the build on made-up data. python3 test/test_all.py <made-up inputs folder> [<code folder>]

C1 hand example of the AI step; C2 hand example of the exposure; C3 exact rebuild of the generator's firm-year truth;
C4a the estimator on a large made-up panel; C4b the estimate on the made-up postings; C6 fixed-effect slopes equal the
slopes with all dummies. Prints one line per check and exits 1 when one fails.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

inputs = Path(sys.argv[1])
code = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent.parent / "code"
sys.path.insert(0, str(code))
import pipeline as P  # noqa: E402
import fe_iv  # noqa: E402
import run_all  # noqa: E402

S = json.loads((code / "settings.json").read_text())
P.SETTINGS.update(S)
results = []


def check(name, ok, detail):
    results.append(ok)
    print(f"{name}: {'passed' if ok else 'FAILED'}  {detail}")


# C1: hand example of the AI step (min_skill_postings = 3 at this scale; the rule is the same)
posts = pd.DataFrame({"posting_id": range(1, 9), "title": ["x", "x", "x", "x", "Senior AI Engineer", "x", "CV Reviewer",
                                                          "Mail Clerk"]})
skl = [(1, "Machine Learning"), (1, "TensorFlow"), (1, "Rare"), (2, "TensorFlow"), (2, "Excel"), (3, "Excel"),
       (3, "Budgeting"), (4, "Budgeting"), (4, "Sales"), (5, "TensorFlow"), (5, "Budgeting"), (6, "Rare"), (6, "Sales"),
       (7, "Excel"), (7, "Sales"), (8, "Sales"), (8, "Excel")]
ps = pd.DataFrame(skl, columns=["posting_id", "skill"])
s1 = dict(S, min_skill_postings=3)
flags, rel = P.ai_related(posts, ps, s1, set(posts["posting_id"]))
# by hand: TensorFlow 2/3, Budgeting 1/3, Excel 0, Sales 0; Machine Learning and Rare under the cut-off
want_rel = {"TensorFlow": 2 / 3, "Budgeting": 1 / 3, "Excel": 0.0, "Sales": 0.0}
want_flags = [True, True, True, True, True, False, False, False]
ok = list(flags) == want_flags and set(rel.index) == set(want_rel) and all(abs(rel[k] - v) < 1e-12 for k, v in want_rel.items())
check("C1 AI step, hand example", ok, f"flags {list(map(int, flags))} against {list(map(int, want_flags))}")

# C2: hand example of the exposure
cbp = pd.DataFrame({"fipstate": ["01"] * 5, "fipscty": ["001", "001", "001", "003", "003"],
                    "naics": ["311///", "334///", "3111//", "311///", "334///"],
                    "empflag": [None, "B", None, None, None], "emp": [300, 0, 50, 100, 100]})
cz = pd.DataFrame({"cty_fips": ["01001", "01003"], "czone": [1, 2]})
w = P.cz_industry_shares(cbp, cz, S)
ind = pd.DataFrame({"naics3": ["311", "334"], "year": [2015, 2015], "ind_share": [0.01, 0.05]})
pm = pd.DataFrame({"gvkey": ["A"] * 4, "year": [2010] * 4, "county_fips": ["01001", "01001", "01001", "01003"]})
b = P.exposure(pm, w, ind, cz, S)
# by hand: zone 1 = (300 x 0.01 + 60 x 0.05) / 360 = 1/60; zone 2 = (100 x 0.01 + 100 x 0.05) / 200 = 0.03;
# firm = 0.75 / 60 + 0.25 x 0.03 = 0.02
got = float(b["bartik"].iloc[0])
check("C2 exposure, hand example", abs(got - 0.02) < 1e-12, f"{got:.6f} against 0.020000")

# C3: exact rebuild of the generator's truth
p, fy, bart, d = run_all.build(inputs, S)
tr = pd.read_csv(inputs / "truth_firm_year.csv", dtype={"gvkey": str})
m = tr.merge(fy, on=["gvkey", "year"], how="left", suffixes=("_t", "")).merge(
    bart, on=["gvkey", "year"], how="left", suffixes=("_t", ""))
diffs = {k: int((m[k + "_t"] != m[k]).sum()) for k in ["total", "ai", "managers", "software"]}
diffs["ai_share"] = int((np.abs(m["ai_t"] / m["total_t"] - m["ai_share"]) > 1e-12).sum())
both = m["bartik_t"].notna() & m["bartik"].notna()
diffs["bartik"] = int((np.abs(m.loc[both, "bartik_t"] - m.loc[both, "bartik"]) > 1e-12).sum()) + int(
    (m["bartik_t"].notna() != m["bartik"].notna()).sum())
lns = m[["gvkey", "year", "ln_sales"]].merge(d[["gvkey", "year", "ln_sales"]], on=["gvkey", "year"], suffixes=("_t", ""))
diffs["ln_sales"] = int((np.abs(lns["ln_sales_t"] - lns["ln_sales"]) > 1e-9).sum())
want = set(map(tuple, tr.loc[tr["in_sample"], ["gvkey", "year"]].to_numpy()))
have = set(map(tuple, d[["gvkey", "year"]].to_numpy()))
diffs["sample"] = len(want ^ have)
check("C3 firm-year panel equals the generator's truth", all(v == 0 for v in diffs.values()),
      f"rows {len(tr)}, in sample {len(want)} against {len(have)}; differences {diffs}")

# C4a: the estimator on a large made-up panel with a strong instrument
rng = np.random.default_rng(1)
F, T = 5000, 12
g = np.repeat(np.arange(F), T)
t = np.tile(np.arange(T), F)
z = rng.normal(size=F * T) + 0.1 * t
e = rng.normal(size=F * T)
x = 2 + 0.8 * z - 0.6 * e + rng.normal(size=F * T) + rng.normal(size=F)[g]
c1 = rng.normal(size=F * T)
y = rng.normal(size=F)[g] + 0.05 * t + 0.07 * x + 0.3 * c1 + 0.3 * e
pan = pd.DataFrame(dict(g=g, t=t, y=y, x=x, z=z, c1=c1))
iv = fe_iv.fit(pan, "y", "x", "z", ["c1"], "g", "t", iv=True)
ols = fe_iv.fit(pan, "y", "x", "z", ["c1"], "g", "t", iv=False)
check("C4a estimator: IV within 0.01 of 0.07, OLS more than 0.01 away", abs(iv["beta"] - 0.07) < 0.01 and abs(ols["beta"] - 0.07) > 0.01,
      f"IV {iv['beta']:.4f} ({iv['se']:.4f}), OLS {ols['beta']:.4f}, F {iv['kp_f']:.0f}")

# C6: fixed-effect slopes equal those with all dummies (small panel, IV by hand)
sm = pan[pan["g"] < 150]
iv_s = fe_iv.fit(sm, "y", "x", "z", ["c1"], "g", "t", iv=True)
Dg = pd.get_dummies(sm["g"]).to_numpy(float)
Dt = pd.get_dummies(sm["t"]).to_numpy(float)[:, 1:]
X = np.column_stack([sm["x"], sm["c1"], Dg, Dt])
Z = np.column_stack([sm["z"], sm["c1"], Dg, Dt])
Xh = Z @ np.linalg.lstsq(Z, X, rcond=None)[0]
bfull = np.linalg.lstsq(Xh, sm["y"].to_numpy(), rcond=None)[0][0]
check("C6 fixed effects by demeaning equal all dummies", abs(bfull - iv_s["beta"]) < 1e-8, f"{iv_s['beta']:.10f} against {bfull:.10f}")

# C4b: the estimate on the made-up postings (weak check)
truth = json.loads((inputs / "truth.json").read_text())
args = dict(y="ln_managers", endog="ai_share_x100", instr="bartik", exog=P.CONTROLS, firm="gvkey", year="year")
r = fe_iv.fit(d, iv=True, **args)
check("C4b made-up postings: IV within two standard errors of the true effect", abs(r["beta"] - truth["beta"]) < 2 * r["se"],
      f"IV {r['beta']:.4f} ({r['se']:.4f}) against {truth['beta']}, F {r['kp_f']:.1f}, N {r['N']}")

print(f"{sum(results)} of {len(results)} checks passed")
sys.exit(0 if all(results) else 1)
