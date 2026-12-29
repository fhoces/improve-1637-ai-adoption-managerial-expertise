"""Two-stage least squares with firm and year fixed effects, errors clustered by firm.

Plain steps:
  1. drop singletons of the fixed effects again and again until none is left (reghdfe default);
  2. take out the firm and year effects from every variable by alternating demeaning until nothing moves
     (Frisch-Waugh-Lovell: the slopes equal those of the regression with all the dummies);
  3. two-stage least squares on what is left (one endogenous regressor, one instrument, exogenous controls);
  4. clustered variance with the small-sample factor G/(G-1) x (N-1)/(N-K), K = regressors + year levels - 1
     (firm effects are nested in the firm clusters, as reghdfe counts them);
  5. first-stage F (Kleibergen-Paap with one instrument: the squared clustered t of the instrument).
"""
import numpy as np


def codes(v):
    return np.unique(np.asarray(v).astype(str), return_inverse=True)[1]


def drop_singletons(groups):
    keep = np.ones(len(groups[0]), bool)
    while True:
        changed = False
        for g in groups:
            c = np.bincount(g[keep], minlength=g.max() + 1)
            s = keep & (c[g] == 1)
            if s.any():
                keep &= ~s
                changed = True
        if not changed:
            return keep


def demean(M, groups, tol=1e-13, maxiter=5000):
    M = M.astype(float).copy()
    for _ in range(maxiter):
        before = M.copy()
        for g in groups:
            n = np.bincount(g)
            for j in range(M.shape[1]):
                M[:, j] -= (np.bincount(g, weights=M[:, j]) / n)[g]
        if np.abs(M - before).max() < tol * max(1.0, np.abs(M).max()):
            return M
    raise SystemExit("STOP: fixed effects not removed after the maximum number of rounds")


def cluster_vcov(Xh, e, bread, cl, factor):
    S = np.zeros((cl.max() + 1, Xh.shape[1]))
    np.add.at(S, cl, Xh * e[:, None])
    return factor * bread @ (S.T @ S) @ bread


def fit(df, y, endog, instr, exog, firm, year, iv=True, singletons=True, dof_adjust="reghdfe"):
    f, t = codes(df[firm]), codes(df[year])
    keep = drop_singletons([f, t]) if singletons else np.ones(len(df), bool)
    d = df.loc[keep]
    f, t = codes(d[firm]), codes(d[year])
    cols = [y, endog, instr] + exog
    M = demean(d[cols].to_numpy(float), [f, t])
    yt, xt, zt, W = M[:, 0], M[:, 1], M[:, 2], M[:, 3:]
    W = W[:, np.abs(W).max(axis=0) > 1e-10]  # a control with no variation within firms and years is absorbed
    X = np.column_stack([xt, W])
    Z = np.column_stack([zt, W]) if iv else X
    N, k = X.shape
    G = f.max() + 1
    K = k + (t.max() + 1) - 1
    factor = {"reghdfe": G / (G - 1) * (N - 1) / (N - K), "none": 1.0}[dof_adjust]
    # first stage
    fb = np.linalg.solve(Z.T @ Z, Z.T @ xt)
    xhat = Z @ fb
    Xh = np.column_stack([xhat, W]) if iv else X
    bread = np.linalg.inv(Xh.T @ X)
    beta = bread @ (Xh.T @ yt)
    e = yt - X @ beta
    V = cluster_vcov(Xh, e, np.linalg.inv(Xh.T @ Xh), f, factor) if iv else cluster_vcov(X, e, bread, f, factor)
    out = {"beta": float(beta[0]), "se": float(np.sqrt(V[0, 0])), "N": int(N), "firms": int(G), "keep": keep,
           "dropped_singletons": int((~keep).sum())}
    if iv:
        fe = xt - xhat
        bz = np.linalg.inv(Z.T @ Z)
        Vf = cluster_vcov(Z, fe, bz, f, factor)
        out["first_stage_coef"] = float(fb[0])
        out["kp_f"] = float(fb[0] ** 2 / Vf[0, 0])
    return out
