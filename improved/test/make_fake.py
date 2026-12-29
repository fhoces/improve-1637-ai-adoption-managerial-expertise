"""Made-up files in the layout of the real inputs (column names as in the frozen note), with a known effect.

python3 test/make_fake.py <output folder> [seed]

The generator decides every firm-year by itself (AI postings, managers, totals, software, controls, location) and
writes its own truth: truth_firm_year.csv (what the pipeline must rebuild exactly) and truth.json (the true effect).
It never imports the pipeline. Sizes are smaller than the paper's (about 2,322 firms and 80 million matched postings):
here about 700 firms and 1.7 million postings, so that a test runs in minutes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BETA = 0.07          # true effect of one point of AI share on ln managers (generator only)
BETA_INFO = 0.30     # firms of NAICS 51 and 54 (the paper excludes them): a different effect
RHO = -0.6           # the AI shock moves against the manager shock: OLS biased down, as in the paper
YEARS = list(range(2010, 2023))
IND = ["311", "325", "334", "336", "423", "445", "452", "481", "522", "524", "621", "722", "561", "511", "541"]
SEED_SKILLS = ["Machine Learning", "Artificial Intelligence", "Natural Language Processing", "Computer Vision"]
ADJ_SKILLS = ["TensorFlow", "Deep Learning", "Keras", "PyTorch", "Neural Networks", "Random Forests"]
GEN_SKILLS = ["Communication Skills", "Budgeting", "Planning", "Teamwork / Collaboration", "Project Management",
              "Scheduling", "Problem Solving", "Microsoft Excel", "Sales", "Customer Service", "Python", "SQL", "SAP",
              "Accounting", "Quality Assurance", "Java"]
RARE = "Lexalytics"  # fewer than 20 postings: must be left out of the AI step
SOFT_SPEC = {"Python", "SQL", "SAP", "Java", "TensorFlow", "Keras", "PyTorch"}
SOFT_ONLY = {"Microsoft Excel"}
FLAG_MID = {"A": 10, "B": 60, "C": 175, "E": 375, "F": 750, "G": 1750}  # the generator's own table of size classes
SOC_OTHER = ["13-2011", "15-1132", "41-2031", "43-4051", "53-3032", "29-1141"]


def main(out, seed=7):
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    # geography: 80 counties in 40 zones
    counties = [f"{s:02d}{c:03d}" for s in (6, 17, 36, 48) for c in range(1, 41, 2)]
    zone = {c: 100 + i % 40 for i, c in enumerate(counties)}
    pd.DataFrame({"cty_fips": list(zone), "czone": list(zone.values())}).to_csv(out / "cw_cty_czone.csv", index=False)
    # CBP 2010: one row per county x 3-digit cell, a total row, some 4-digit rows, some suppressed cells
    cbp, emp_used = [], {}
    for c in counties:
        tilt = rng.dirichlet(np.ones(len(IND)) * 0.15)
        cbp.append((c[:2], c[2:], "------", None, int(5e4)))
        for k, s in enumerate(IND):
            e = int(tilt[k] * 50000) + 5
            if rng.random() < 0.12:
                flag = rng.choice(list(FLAG_MID))
                cbp.append((c[:2], c[2:], f"{s}///", flag, 0))
                emp_used[(c, s)] = FLAG_MID[flag]
            else:
                cbp.append((c[:2], c[2:], f"{s}///", None, e))
                emp_used[(c, s)] = e
            cbp.append((c[:2], c[2:], f"{s}1//", None, e // 2))
    pd.DataFrame(cbp, columns=["fipstate", "fipscty", "naics", "empflag", "emp"]).to_csv(out / "cbp10co.txt", index=False)
    zemp = {}
    for (c, s), e in emp_used.items():
        zemp[(zone[c], s)] = zemp.get((zone[c], s), 0) + e
    ztot = {}
    for (z, s), e in zemp.items():
        ztot[z] = ztot.get(z, 0) + e
    # industry AI rates (true) grow over time at different speeds
    speed = {s: rng.uniform(0.0, 3.0) for s in IND}
    rate = {(s, t): 0.002 + 0.0025 * speed[s] * (t - 2010) for s in IND for t in YEARS}
    zB = {(z, t): sum(zemp.get((z, s), 0) / ztot[z] * rate[(s, t)] for s in IND) for z in set(zone.values()) for t in YEARS}

    firms = []
    for i in range(700):
        kind = "info" if i < 80 else ("tiny" if i < 110 else ("late" if i < 130 else ("once" if i < 140 else "main")))
        ind = IND[13 + i % 2] if kind == "info" else IND[i % 13]
        home = list(rng.choice(counties, size=rng.integers(1, 5), replace=False))
        hw = rng.dirichlet(np.ones(len(home)))
        firms.append(dict(gvkey=f"{1000 + i:06d}", employer=f"Firm {i} Inc", kind=kind, ind=ind,
                          naics=ind + f"{rng.integers(100, 999)}", home=home, hw=hw,
                          size=(6 if kind == "tiny" else rng.lognormal(4.8, 0.5)), alpha=rng.normal(0, 0.3),
                          ai_fe=rng.uniform(0, 0.01)))
    pid = 0
    P, S, comp, truth = [], [], [], []
    seed_title = ["Machine Learning Engineer", "AI Product Manager", "Director of Artificial Intelligence"]
    plain_title = ["Store Manager", "Accountant", "Sales Associate", "Operations Manager", "Mail Clerk", "CV Reviewer"]

    def posting(y, emp, soc, naics, county, ai, kind_skills):
        nonlocal pid
        pid += 1
        title = rng.choice(seed_title) if (ai and rng.random() < 0.3) else rng.choice(plain_title)
        intern = 1 if rng.random() < 0.01 else 0
        P.append((pid, y, emp, soc, title, county, intern, naics))
        for sk in kind_skills:
            S.append((pid, sk))
        return intern

    def ai_skills():
        sk = list(rng.choice(ADJ_SKILLS, size=rng.integers(2, 4), replace=False))
        if rng.random() < 0.6:
            sk.append(rng.choice(SEED_SKILLS))
        if rng.random() < 0.4:
            sk.append(rng.choice(GEN_SKILLS))
        return sk

    def gen_skills():
        return list(rng.choice(GEN_SKILLS, size=rng.integers(2, 6), replace=False))

    def soft(sk):
        return any(x in SOFT_SPEC for x in sk)

    for f in firms:
        years = YEARS[2:] if f["kind"] == "late" else ([2010, 2022] if f["kind"] == "once" else YEARS)
        locs = {}
        for t in years:
            n = max(4, int(rng.poisson(f["size"] * (1 + 0.03 * (t - 2010)))))
            Bft = sum(w * zB[(zone[c], t)] for c, w in zip(f["home"], f["hw"]))
            e = rng.normal(0, 0.12)
            a = np.clip(f["ai_fe"] + 1.0 * Bft + RHO * e * 0.05 + rng.normal(0, 0.004), 0, 0.5)
            ai_n = rng.binomial(n, a)
            x = ai_n / n
            ln_sales = 6 + 0.8 * f["alpha"] + 0.02 * (t - 2010) + rng.normal(0, 0.15)
            ln_emp = ln_sales - 3 + rng.normal(0, 0.1)
            b = BETA_INFO if f["kind"] == "info" else BETA
            lm = np.log(0.2 * n) + f["alpha"] + 0.01 * (t - 2010) + b * 100 * x + 0.3 * (ln_sales - 6) + e
            m = int(min(n, max(1 if f["kind"] != "tiny" else 0, round(np.exp(lm)))))
            mgr = np.zeros(n, bool)
            mgr[rng.choice(n, m, replace=False)] = True
            is_ai = np.zeros(n, bool)
            is_ai[rng.choice(n, ai_n, replace=False)] = True
            cnt = dict(total=0, ai=0, managers=0, software=0)
            for j in range(n):
                soc = "11-" + str(rng.choice(["1021", "2022", "3031", "9199"])) if mgr[j] else (
                    None if rng.random() < 0.02 else str(rng.choice(SOC_OTHER)))
                county = rng.choice(f["home"], p=f["hw"]) if rng.random() > 0.03 else None
                sk = ai_skills() if is_ai[j] else gen_skills()
                if posting(t, f["employer"], soc, f["naics"], county, is_ai[j], sk):
                    continue  # an internship: out of every count
                cnt["total"] += 1
                cnt["ai"] += int(is_ai[j])
                cnt["managers"] += int(mgr[j])
                cnt["software"] += int(soft(sk))
                if t == 2010 and county is not None:
                    locs[zone[county]] = locs.get(zone[county], 0) + 1
            at = np.exp(ln_sales) * rng.uniform(0.8, 1.5)
            xrd = None if rng.random() < 0.3 else np.exp(ln_sales) * rng.uniform(0, 0.1)
            emp = None if rng.random() < 0.01 else np.exp(ln_emp)
            comp.append((f["gvkey"], t, np.exp(ln_sales), emp, at * rng.uniform(0.02, 0.2), at, xrd, f["naics"]))
            truth.append(dict(gvkey=f["gvkey"], year=t, kind=f["kind"], **cnt, ln_sales=ln_sales, emp_missing=emp is None))
        f["locs"] = locs
    # employers outside Compustat (most of the market) and postings without employer name
    for k in range(2000):
        s = IND[k % len(IND)]
        c0 = counties[k % len(counties)]
        for t in YEARS:
            for _ in range(rng.poisson(10)):
                ai = rng.random() < rate[(s, t)]
                posting(t, f"Private Co {k}" if k % 10 else None, str(rng.choice(SOC_OTHER)), s + "110", c0, ai,
                        ai_skills() if ai else gen_skills())
    # the rare skill: 6 seed postings and 4 plain ones, all outside Compustat
    for k in range(10):
        seedp = k < 6
        posting(2015, "Rare Skill Labs", "15-1132", "541110", counties[0], seedp,
                ([RARE, "Machine Learning", "TensorFlow"] if seedp else [RARE, "Communication Skills"]))
    post = pd.DataFrame(P, columns=["posting_id", "year", "employer", "soc", "title", "county_fips", "internship",
                                    "employer_naics"])
    post.to_csv(out / "postings.csv", index=False)
    pd.DataFrame(S, columns=["posting_id", "skill"]).to_csv(out / "posting_skills.csv", index=False)
    allsk = sorted(set(SEED_SKILLS + ADJ_SKILLS + GEN_SKILLS + [RARE]))
    pd.DataFrame({"skill": allsk, "is_software": [int(x in SOFT_SPEC or x in SOFT_ONLY) for x in allsk],
                  "is_specialized": [int(x not in {"Communication Skills", "Teamwork / Collaboration", "Problem Solving",
                                                   "Microsoft Excel"}) for x in allsk]}).to_csv(out / "skills.csv", index=False)
    pd.DataFrame({"employer": [f["employer"] for f in firms], "gvkey": [f["gvkey"] for f in firms]}).to_csv(
        out / "employer_gvkey.csv", index=False)
    pd.DataFrame(comp, columns=["gvkey", "fyear", "sale", "emp", "che", "at", "xrd", "naics"]).to_csv(
        out / "compustat.csv", index=False)

    # truth of the exposure, from the generator's own counts (realized AI flags of every posting, not the rates)
    q = post[(post["internship"] != 1) & post["employer_naics"].notna()]
    aiflag = pd.Series(False, index=post["posting_id"])
    # the generator's AI flags: a posting is AI when it was drawn with AI skills (adjacent skills mark them)
    sk = pd.DataFrame(S, columns=["posting_id", "skill"])
    aiflag[sk.loc[sk["skill"].isin(ADJ_SKILLS), "posting_id"].unique()] = True
    q = q.assign(ai=q["posting_id"].map(aiflag).to_numpy(), n3=q["employer_naics"].str[:3])
    ishare = q.groupby(["n3", "year"])["ai"].mean().to_dict()
    tr = pd.DataFrame(truth)
    bart = []
    for f in firms:
        tot = sum(f["locs"].values())
        for t in YEARS:
            if tot == 0:
                bart.append(np.nan)
                continue
            v = 0.0
            for z, nz in f["locs"].items():
                v += nz / tot * sum(zemp.get((z, s), 0) / ztot[z] * ishare.get((s, t), 0.0) for s in IND
                                    if (s, t) in ishare)
            bart.append(v)
    bt = pd.DataFrame([(f["gvkey"], t) for f in firms for t in YEARS], columns=["gvkey", "year"]).assign(bartik=bart)
    tr = tr.merge(bt, on=["gvkey", "year"], how="left")
    # which firm-years the paper's rules keep, from the generator's design flags
    ok = (tr["year"] >= 2011) & (tr["kind"] != "info") & (~tr["emp_missing"]) & tr["bartik"].notna() & (tr["managers"] > 0)
    tr["in_sample"] = ok
    tot_m = tr[ok].groupby("gvkey")["managers"].sum()
    n_y = tr[ok].groupby("gvkey").size()
    keepf = set(tot_m[tot_m >= 30].index) & set(n_y[n_y > 1].index)
    tr["in_sample"] = ok & tr["gvkey"].isin(keepf)
    tr.drop(columns=["emp_missing"]).to_csv(out / "truth_firm_year.csv", index=False)
    (out / "truth.json").write_text(json.dumps({"beta": BETA, "beta_info_firms": BETA_INFO, "rho": RHO,
                                                "seed": seed}, indent=1))
    print(f"wrote {len(post)} postings, {len(firms)} firms, {int(tr['in_sample'].sum())} firm-years in the sample")


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 7)
