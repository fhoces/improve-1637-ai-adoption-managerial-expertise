"""Steps of the paper, from the job postings and firm records to Table 3, column (2).

Each function is one step of the paper (section and page in its docstring). Choices the paper leaves open come from
settings.json.
"""
import re
import numpy as np
import pandas as pd


def read_inputs(folder):
    need = ["postings.csv", "posting_skills.csv", "skills.csv", "employer_gvkey.csv", "compustat.csv",
            "cbp10co.txt", "cw_cty_czone.csv"]
    missing = [n for n in need if not (folder / n).exists()]
    if missing:
        raise SystemExit("STOP: inputs missing: " + ", ".join(missing))
    r = lambda n, **k: pd.read_csv(folder / n, **k)
    return {
        "postings": r("postings.csv", dtype={"soc": str, "county_fips": str, "employer_naics": str, "employer": str}),
        "posting_skills": r("posting_skills.csv"),
        "skills": r("skills.csv"),
        "link": r("employer_gvkey.csv", dtype={"employer": str, "gvkey": str}),
        "compustat": r("compustat.csv", dtype={"gvkey": str, "naics": str}),
        "cbp": r("cbp10co.txt", dtype={"fipstate": str, "fipscty": str, "naics": str, "empflag": str}),
        "cz": r("cw_cty_czone.csv", dtype={"cty_fips": str}),
    }


def clean_postings(p):
    """Section 2.2, page 12: all US postings 2010 to 2022 without internships; postings without employer name dropped
    before the Compustat match (kept for the relatedness universe when settings say all)."""
    p = p[(p["internship"] != 1) & p["year"].between(2010, 2022)].copy()
    return p


def seed_flags(p, ps, s):
    """Section 2.1, page 9, step 1: a posting is a seed when a skill or the job title contains one of the four
    phrases or an abbreviation."""
    phr = [x.lower() for x in s["seed_phrases"]]
    abb = re.compile(r"\b(" + "|".join(map(re.escape, s["seed_abbrevs"])) + r")\b")

    def hit(text):
        if not isinstance(text, str):
            return False
        low = text.lower()
        return any(x in low for x in phr) or bool(abb.search(text))

    skill_hit = ps["skill"].map(hit)
    seed_ids = set(ps.loc[skill_hit, "posting_id"]) | set(p.loc[p["title"].map(hit), "posting_id"])
    return p["posting_id"].isin(seed_ids)


def ai_related(p, ps, s, universe_ids):
    """Section 2.1, page 9, steps 2 to 4: skill relatedness = share of the skill's postings that are seeds (skills in
    fewer than min_skill_postings postings left out); posting relatedness = mean over its skills; AI when above the
    threshold."""
    u = p[p["posting_id"].isin(universe_ids)]
    seed = pd.Series(seed_flags(u, ps, s).to_numpy(), index=u["posting_id"])
    pu = ps[ps["posting_id"].isin(universe_ids)].drop_duplicates()
    pu = pu.assign(seed=pu["posting_id"].map(seed).astype(float))
    g = pu.groupby("skill")["seed"]
    n = g.size()
    rel = (g.sum() / n)[n >= s["min_skill_postings"]]
    pa = ps[ps["posting_id"].isin(p["posting_id"])].drop_duplicates()
    pa = pa.assign(rel=pa["skill"].map(rel)).dropna(subset=["rel"])
    mean_rel = pa.groupby("posting_id")["rel"].mean()
    r = p["posting_id"].map(mean_rel)
    return (r > s["ai_threshold"]).fillna(False).to_numpy(), rel


def software_flags(p, ps, skills, s):
    """Page 15: postings that require specialised software skills."""
    sk = skills.set_index("skill")
    if s["software_rule"] == "software_and_specialized":
        soft = sk.index[(sk["is_software"] == 1) & (sk["is_specialized"] == 1)]
    elif s["software_rule"] == "software":
        soft = sk.index[sk["is_software"] == 1]
    else:
        raise SystemExit("STOP: unknown software_rule")
    return p["posting_id"].isin(ps.loc[ps["skill"].isin(soft), "posting_id"]).to_numpy()


def firm_year(p, link):
    """Section 2.1 and 2.2: firm-year counts of the Compustat-matched postings."""
    m = p.dropna(subset=["employer"]).merge(link, on="employer", how="inner")
    m["manager"] = m["soc"].fillna("").str.startswith(SETTINGS["manager_soc_prefix"])
    fy = m.groupby(["gvkey", "year"]).agg(total=("posting_id", "size"), ai=("ai", "sum"),
                                          managers=("manager", "sum"), software=("software", "sum")).reset_index()
    fy["ai_share"] = fy["ai"] / fy["total"]
    fy["managers_share"] = fy["managers"] / fy["total"]
    fy["software_share"] = fy["software"] / fy["total"]
    return fy, m


def cz_industry_shares(cbp, cz, s):
    """Section 3.3, page 16: 2010 shares of employment in 3-digit NAICS industries in each commuting zone."""
    c = cbp[cbp["naics"].str.fullmatch(r"\d{3}///")].copy()
    c["naics3"] = c["naics"].str[:3]
    mid = c["empflag"].map(s["cbp_empflag_midpoints"])
    c["emp_used"] = np.where(c["empflag"].notna() & mid.notna(), mid, c["emp"]).astype(float)
    c["cty_fips"] = c["fipstate"].str.zfill(2) + c["fipscty"].str.zfill(3)
    cz = cz.assign(cty_fips=cz["cty_fips"].str.zfill(5))
    COUNTS["cbp 3-digit cells with no commuting zone (left out)"] = int((~c["cty_fips"].isin(cz["cty_fips"].str.zfill(5))).sum())
    c = c.merge(cz, on="cty_fips", how="inner")
    e = c.groupby(["czone", "naics3"])["emp_used"].sum()
    w = (e / e.groupby(level=0).transform("sum")).rename("w").reset_index()
    return w


def industry_ai_shares(p, s):
    """Section 3.3, page 16: economy-wide AI share of each 3-digit NAICS industry and year, over all postings."""
    if s["industry_share_leave_one_out"]:
        raise SystemExit("STOP: industry_share_leave_one_out = true is not written")
    q = p.dropna(subset=["employer_naics"])
    if not s["industry_share_blank_employer"]:
        q = q.dropna(subset=["employer"])
    q = q.assign(naics3=q["employer_naics"].str[:3])
    g = q.groupby(["naics3", "year"])["ai"].agg(["sum", "size"]).reset_index()
    g["ind_share"] = g["sum"] / g["size"]
    return g[["naics3", "year", "ind_share"]]


def exposure(p_matched, w, ind, cz, s):
    """Equation 3, page 16: zone exposure B(m,t) = sum_s w(m,s,2010) x AI share(s,t); firm exposure = weighted mean over
    zones, weights = the firm's 2010 shares of postings by zone."""
    B = w.merge(ind, on="naics3", how="inner")
    B["x"] = B["w"] * B["ind_share"]
    Bm = B.groupby(["czone", "year"])["x"].sum().rename("B").reset_index()
    base = p_matched[(p_matched["year"] == s["base_year"]) & p_matched["county_fips"].notna()]
    base = base.assign(cty_fips=base["county_fips"].str.zfill(5))
    COUNTS["matched 2010 postings whose county has no commuting zone (left out)"] = int(
        (~base["cty_fips"].isin(cz["cty_fips"].str.zfill(5))).sum())
    base = base.merge(
        cz.assign(cty_fips=cz["cty_fips"].str.zfill(5)), on="cty_fips", how="inner")
    v = base.groupby(["gvkey", "czone"]).size().rename("n").reset_index()
    v["v"] = v["n"] / v.groupby("gvkey")["n"].transform("sum")
    fe = v.merge(Bm, on="czone", how="inner")
    fe["x"] = fe["v"] * fe["B"]
    return fe.groupby(["gvkey", "year"])["x"].sum().rename("bartik").reset_index()


def controls(cs):
    """Page 15 and footnote 4: ln sales, ln employment, cash over assets, R&D over sales (missing R&D set to 0 with a
    dummy)."""
    c = cs.copy()
    c["rd_missing"] = c["xrd"].isna().astype(float)
    c["ln_sales"] = np.log(c["sale"].where(c["sale"] > 0))
    c["ln_emp"] = np.log(c["emp"].where(c["emp"] > 0))
    c["cash_assets"] = c["che"] / c["at"].where(c["at"] > 0)
    c["rd_sales"] = c["xrd"].fillna(0) / c["sale"].where(c["sale"] > 0)
    c["naics2"] = c["naics"].str[:2]
    return c[["gvkey", "fyear", "naics2", "ln_sales", "ln_emp", "cash_assets", "rd_sales", "rd_missing"]]


def sample(fy, ctrl, bart, s):
    """Pages 12 to 13: merge, exclusions and drops in the order of settings (frozen choice 12)."""
    d = fy.merge(ctrl, left_on=["gvkey", "year"], right_on=["gvkey", "fyear"], how="left")
    d = d.merge(bart, on=["gvkey", "year"], how="left")
    naics2_firm = ctrl.dropna(subset=["naics2"]).groupby("gvkey")["naics2"].last()
    d["naics2"] = d["gvkey"].map(naics2_firm)
    d = d[~d["naics2"].isin(s["excluded_naics2"])]
    lo, hi = s["years_regression"]
    d = d[d["year"].between(lo, hi)]
    need = ["ln_sales", "ln_emp", "cash_assets", "rd_sales", "software_share", "bartik"]
    d = d.dropna(subset=need)
    d = d[d["managers"] > 0]  # the dependent variable is ln(managerial vacancies)
    if s["min_manager_rule"] == "total":
        tot = d.groupby("gvkey")["managers"].transform("sum")
        d = d[tot >= s["min_manager_postings"]]
    elif s["min_manager_rule"] == "each_year":
        d = d[d["managers"] >= s["min_manager_postings"]]
    else:
        raise SystemExit("STOP: unknown min_manager_rule")
    d = d[d.groupby("gvkey")["year"].transform("size") > 1].copy()
    lo_q, hi_q = s["winsor"]
    for v in s["winsorize_vars"]:
        a, b = d[v].quantile([lo_q, hi_q])
        d[v] = d[v].clip(a, b)
    d["ai_share_x100"] = d["ai_share"] * s["ai_share_scale"]
    d["ln_managers"] = np.log(d["managers"])
    d["ln_total"] = np.log(d["total"])
    return d.reset_index(drop=True)


SETTINGS = {}
COUNTS = {}
CONTROLS = ["software_share", "ln_sales", "ln_emp", "cash_assets", "rd_sales", "rd_missing", "ln_total"]
