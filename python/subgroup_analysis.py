"""Pooling and subgroup analysis for meta-analysis.

Purpose
-------
Core estimators used across the toolkit:

- glmm_logit: binomial-normal generalised linear mixed model (GLMM) for
  single-arm proportions, fitted by maximum likelihood with 200-point
  Gauss-Hermite quadrature. This is the estimator to use for pooled event
  proportions (for example complication rates from single-arm series),
  because it models the counts directly and needs no continuity correction.
- glmm_lrt_subgroup: likelihood ratio test for subgroup differences in the
  same GLMM, comparing a model with group-specific intercepts (common tau)
  against a single-intercept model.
- reml_pool: random-effects pooling of effect sizes (log risk ratios, risk
  differences, log odds ratios) by REML, with optional modified
  Knapp-Hartung inference (variance scaling factor truncated at 1, t
  distribution on k-1 degrees of freedom).
- logrr, rd: study-level effect sizes for two-arm contrasts.
- q_between: Cochran's Q-between test for subgroup differences under
  common-effect weights.

Inputs
------
Functions take plain numpy arrays. run_subgroup_csv() reads a CSV with
columns: study, events, total, group (one row per study) and writes a CSV
with one row per subgroup level plus the overall pool and the subgroup
difference test.

Outputs
-------
Dicts of estimates (see each function), and, from the command line, a
results CSV.

Usage
-----
    python subgroup_analysis.py input.csv results.csv

Requirements: numpy, scipy.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, expit
from scipy.stats import chi2, t as t_dist, norm

# 200-point Gauss-Hermite quadrature nodes/weights for the normal integral
_x, _w = np.polynomial.hermite.hermgauss(200)
GH_Z = np.sqrt(2.0) * _x
GH_W = _w / np.sqrt(np.pi)


def glmm_logit(y, n):
    """Binomial-normal logit GLMM for single-arm proportions (ML fit).

    y: events per study, n: totals per study. Returns a dict with k, total
    events and denominator, the pooled proportion p with 95% CI (Wald on the
    logit scale, back-transformed), tau2, I2 (%), the maximised log
    likelihood, and the logit-scale mean mu with its standard error.
    """
    y = np.asarray(y, float)
    n = np.asarray(n, float)
    k = len(y)
    logC = gammaln(n + 1) - gammaln(y + 1) - gammaln(n - y + 1)

    def nll(theta):
        mu, logtau = theta
        tau = np.exp(logtau)
        eta = mu + tau * GH_Z
        ll = logC[:, None] + y[:, None] * eta[None, :] - n[:, None] * np.logaddexp(0.0, eta[None, :])
        mx = ll.max(axis=1, keepdims=True)
        return -(mx[:, 0] + np.log((np.exp(ll - mx) * GH_W[None, :]).sum(axis=1))).sum()

    best = None
    for mu0 in (-4.0, -3.0, -5.0):
        for lt0 in (-1.0, -2.5, 0.0):
            r = minimize(nll, [mu0, lt0], method="Nelder-Mead",
                         options={"maxiter": 4000, "xatol": 1e-8, "fatol": 1e-10})
            if best is None or r.fun < best.fun:
                best = r
    mu, logtau = best.x
    tau2 = float(np.exp(2 * logtau))
    th = np.array([mu, logtau])
    cov = None
    for eps in (1e-4, 1e-3, 1e-2):
        H = np.zeros((2, 2))
        for i in range(2):
            for j in range(2):
                ei = np.zeros(2); ei[i] = eps
                ej = np.zeros(2); ej[j] = eps
                H[i, j] = (nll(th + ei + ej) - nll(th + ei - ej)
                           - nll(th - ei + ej) + nll(th - ei - ej)) / (4 * eps * eps)
        try:
            cov = np.linalg.inv(H)
            break
        except np.linalg.LinAlgError:
            continue
    if cov is None:
        cov = np.linalg.pinv(H)
    se = float(np.sqrt(cov[0, 0]))
    p = float(expit(mu))
    ci = (float(expit(mu - 1.96 * se)), float(expit(mu + 1.96 * se)))
    vi = 1.0 / (n * p * (1 - p))
    w = 1.0 / vi
    s2 = (k - 1) * w.sum() / (w.sum() ** 2 - (w ** 2).sum()) if k > 1 else 0.0
    i2 = 100.0 * tau2 / (tau2 + s2) if (tau2 + s2) > 0 else 0.0
    return dict(k=k, events=int(y.sum()), denom=int(n.sum()), p=p, ci=ci,
                tau2=tau2, i2=float(i2), loglik=float(-best.fun),
                mu=float(mu), se=se)


def glmm_lrt_subgroup(y, n, groups):
    """LRT for subgroup differences in the logit GLMM.

    Fits a joint GLMM with group-specific intercepts and a common tau, and
    compares it with the single-intercept model. Returns (chi2, df, p).
    """
    y = np.asarray(y, float)
    n = np.asarray(n, float)
    groups = np.asarray(groups)
    levels = list(dict.fromkeys(groups.tolist()))
    G = len(levels)
    gidx = np.array([levels.index(g) for g in groups])
    logC = gammaln(n + 1) - gammaln(y + 1) - gammaln(n - y + 1)

    def make_nll(npar):
        def nll(theta):
            mus = theta[:npar]
            tau = np.exp(theta[npar])
            mu_i = mus[gidx] if npar > 1 else np.full(len(y), mus[0])
            eta = mu_i[:, None] + tau * GH_Z[None, :]
            ll = logC[:, None] + y[:, None] * eta - n[:, None] * np.logaddexp(0.0, eta)
            mx = ll.max(axis=1, keepdims=True)
            return -(mx[:, 0] + np.log((np.exp(ll - mx) * GH_W[None, :]).sum(axis=1))).sum()
        return nll

    def fit(npar):
        nll = make_nll(npar)
        best = None
        starts = [[-4.0] * npar + [-1.0], [-3.5] * npar + [-2.5], [-4.5] * npar + [0.0]]
        for s in starts:
            r = minimize(nll, s, method="Nelder-Mead",
                         options={"maxiter": 6000, "xatol": 1e-8, "fatol": 1e-10})
            if best is None or r.fun < best.fun:
                best = r
        return -best.fun

    ll_alt = fit(G)
    ll_null = fit(1)
    stat = max(0.0, 2 * (ll_alt - ll_null))
    df = G - 1
    return stat, df, float(chi2.sf(stat, df)) if df > 0 else float("nan")


def reml_pool(yi, vi, kh=True):
    """Random-effects REML pooling of study effect sizes.

    yi: effects on an additive scale, vi: their variances. With kh=True the
    interval and p-value use modified Knapp-Hartung inference: the variance
    is scaled by q = max(1, weighted residual mean square) and a t
    distribution on k-1 df is used. Returns a dict with the pooled estimate
    mu, interval (lo, hi), tau2, I2 (%), p-value, method label, and Q.
    """
    yi = np.asarray(yi, float)
    vi = np.asarray(vi, float)
    k = len(yi)

    def neg_reml(ltau2):
        tau2 = np.exp(ltau2)
        w = 1.0 / (vi + tau2)
        mu = (w * yi).sum() / w.sum()
        return 0.5 * (np.log(vi + tau2).sum() + np.log(w.sum()) + (w * (yi - mu) ** 2).sum())

    best = None
    for x0 in (-12.0, -6.0, -2.0, 0.0):
        r = minimize(neg_reml, [x0], method="Nelder-Mead",
                     options={"maxiter": 2000, "xatol": 1e-10, "fatol": 1e-12})
        if best is None or r.fun < best.fun:
            best = r
    tau2 = float(np.exp(best.x[0])) if best.x[0] > -15 else 0.0
    if neg_reml(np.array([-30.0])) <= best.fun + 1e-8:
        tau2 = 0.0
    w = 1.0 / (vi + tau2)
    mu = float((w * yi).sum() / w.sum())
    var = float(1.0 / w.sum())
    mu_fe = float(((yi / vi).sum()) / (1.0 / vi).sum())
    Q = float(((1.0 / vi) * (yi - mu_fe) ** 2).sum())
    i2 = max(0.0, (Q - (k - 1)) / Q * 100.0) if Q > 0 and k > 1 else 0.0
    se = np.sqrt(var)
    method = "REML Wald"
    if kh and k > 1:
        q = float((w * (yi - mu) ** 2).sum() / (k - 1))
        q = max(1.0, q)
        se = np.sqrt(q * var)
        crit = float(t_dist.ppf(0.975, k - 1))
        method = "REML modified Knapp-Hartung"
        lo, hi = mu - crit * se, mu + crit * se
        pval = float(2 * t_dist.sf(abs(mu / se), k - 1)) if se > 0 else float("nan")
    else:
        lo, hi = mu - 1.96 * se, mu + 1.96 * se
        pval = float(2 * norm.sf(abs(mu / se))) if se > 0 else float("nan")
    return dict(k=k, mu=mu, lo=float(lo), hi=float(hi), tau2=float(tau2),
                i2=float(i2), p=pval, method=method, Q=Q)


def logrr(a, n1, c, n2):
    """Log risk ratio and variance for one two-arm study.

    a/n1: events/total in group 1; c/n2: events/total in group 2. A 0.5
    correction is applied to all cells of the study only if a cell is zero.
    """
    a, c, n1, n2 = float(a), float(c), float(n1), float(n2)
    b, d = n1 - a, n2 - c
    if min(a, b, c, d) == 0:
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    yi = np.log((a / (a + b)) / (c / (c + d)))
    vi = 1 / a - 1 / (a + b) + 1 / c - 1 / (c + d)
    return yi, vi


def rd(a, n1, c, n2):
    """Risk difference and variance for one two-arm study.

    If both arms have zero variance (for example 0 events in both arms, or
    all events in both arms), a 0.5 correction is applied to that study so
    that a finite variance is returned.
    """
    a, c, n1, n2 = float(a), float(c), float(n1), float(n2)
    p1, p2 = a / n1, c / n2
    yi = p1 - p2
    vi = p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2
    if vi == 0:
        a2, c2 = a + 0.5, c + 0.5
        n1b, n2b = n1 + 1, n2 + 1
        p1, p2 = a2 / n1b, c2 / n2b
        yi = p1 - p2
        vi = p1 * (1 - p1) / n1b + p2 * (1 - p2) / n2b
    return yi, vi


def q_between(yi, vi, groups):
    """Cochran's Q-between test for subgroup differences.

    Common-effect weights. Returns (Q_between, df, p).
    """
    yi = np.asarray(yi, float)
    vi = np.asarray(vi, float)
    groups = np.asarray(groups)
    levels = list(dict.fromkeys(groups.tolist()))
    w = 1.0 / vi
    mu_all = (w * yi).sum() / w.sum()
    Qtot = float((w * (yi - mu_all) ** 2).sum())
    Qw = 0.0
    for g in levels:
        m = groups == g
        wg = w[m]
        mug = (wg * yi[m]).sum() / wg.sum()
        Qw += float((wg * (yi[m] - mug) ** 2).sum())
    Qb = Qtot - Qw
    df = len(levels) - 1
    return Qb, df, float(chi2.sf(Qb, df)) if df > 0 else float("nan")


def run_subgroup_csv(input_csv, output_csv):
    """Subgroup analysis of single-arm proportions from a CSV file.

    Input columns: study, events, total, group. Output: one row for the
    overall pool, one row per subgroup level (pooled by the logit GLMM when
    the level has at least 2 studies; a crude proportion when it has 1),
    and the likelihood ratio test for subgroup differences when at least
    two levels have 2 or more studies.
    """
    import csv

    with open(input_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    labels = [r["study"] for r in rows]
    y = np.array([float(r["events"]) for r in rows])
    n = np.array([float(r["total"]) for r in rows])
    groups = [r["group"] for r in rows]

    main = glmm_logit(y, n)
    levels = list(dict.fromkeys(groups))
    testable = [g for g in levels if groups.count(g) >= 2]
    p_sub = float("nan")
    note = ""
    if len(testable) >= 2:
        idx = [i for i, g in enumerate(groups) if g in testable]
        stat, df, p_sub = glmm_lrt_subgroup(y[idx], n[idx], [groups[i] for i in idx])
        note = f"LRT chi2={stat:.2f}, df={df}"
    else:
        note = "Subgroup-difference test not run: fewer than 2 levels with k>=2"

    out = [dict(level="ALL", k=main["k"], events=main["events"], denom=main["denom"],
                est=main["p"], lo=main["ci"][0], hi=main["ci"][1], i2=main["i2"],
                p_subgroup_diff=p_sub, note=note,
                studies="; ".join(labels))]
    for g in levels:
        idx = [i for i, x in enumerate(groups) if x == g]
        yy, nn = y[idx], n[idx]
        if len(idx) >= 2:
            r = glmm_logit(yy, nn)
            out.append(dict(level=g, k=len(idx), events=int(yy.sum()), denom=int(nn.sum()),
                            est=r["p"], lo=r["ci"][0], hi=r["ci"][1], i2=r["i2"],
                            p_subgroup_diff=p_sub, note=note,
                            studies="; ".join(labels[i] for i in idx)))
        else:
            out.append(dict(level=g, k=1, events=int(yy.sum()), denom=int(nn.sum()),
                            est=float(yy[0] / nn[0]) if nn[0] else float("nan"),
                            lo="", hi="", i2="",
                            p_subgroup_diff=p_sub,
                            note="k=1: crude proportion only, no pool",
                            studies=labels[idx[0]]))
    with open(output_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    return out


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 3:
        print("Usage: python subgroup_analysis.py input.csv results.csv")
        print("Input columns: study, events, total, group")
        raise SystemExit(1)
    run_subgroup_csv(sys.argv[1], sys.argv[2])
    print(f"Wrote {sys.argv[2]}")
