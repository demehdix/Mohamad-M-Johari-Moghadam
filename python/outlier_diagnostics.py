"""Outlier and influence diagnostics for single-arm proportion pools.

Purpose
-------
For a meta-analysis of single-arm proportions pooled with the logit GLMM
(see subgroup_analysis.glmm_logit), identify studies that are statistical
outliers or that disproportionately influence the pooled estimate, using
three pre-declared criteria:

  A. Externally studentized residual on the corrected logit scale, compared
     with a Bonferroni-adjusted threshold for k studies. Residuals beyond
     the softer |r| > 2.5 line are also reported.
  B. A Cook's-distance analogue from leave-one-out GLMM refits:
     D_i = (mu - mu_-i)^2 / Var(mu), flagged when D_i > 4/k.
  C. Leave-one-out influence: removing the study changes the pooled
     proportion by at least 10% relative, or changes tau2 materially
     (at least 50% relative when tau2 >= 0.02, at least 0.05 absolute
     otherwise).

A Baujat-style decomposition is also reported: each study's contribution
to Cochran's Q (common-effect weights, corrected logit scale) and its share
of the total Q.

The exclusion set is the studies meeting at least TWO of the three
criteria, and the pool is refitted without them. Diagnostics at very small
k (for example k = 6) are unreliable; this module still reports
leave-one-out results there but forms no exclusion set below k = 8 unless
told otherwise.

Important: post hoc outlier removal can bias pooled estimates, usually
downward for harm outcomes. Treat exclusion-refit numbers as a sensitivity
analysis, never as a silent replacement for the primary pool.

Inputs
------
diagnose_pool(labels, events, totals) takes parallel sequences. The
command-line interface reads a CSV with columns: study, events, total.

Outputs
-------
Dicts with the full-pool fit, per-study diagnostics, the leave-one-out
table, and the exclusion refit. The command line writes three CSVs:
< prefix >-summary.csv, < prefix >-diagnostics.csv, < prefix >-loo.csv.

Usage
-----
    python outlier_diagnostics.py input.csv out-prefix

Requirements: numpy, scipy.
"""

import numpy as np
from scipy.stats import norm

from subgroup_analysis import glmm_logit

MIN_K_FOR_EXCLUSION = 8


def diagnose_pool(labels, events, totals, min_k_exclusion=MIN_K_FOR_EXCLUSION):
    """Run all diagnostics for one pool of single-arm proportions.

    labels: study labels; events, totals: parallel numeric sequences.
    Returns a dict with keys: full (glmm_logit fit of all studies),
    diagnostics (list of per-study dicts), loo (list of leave-one-out
    dicts), exclusion_labels, excluded_fit (glmm_logit fit or None),
    bonf_threshold, cook_threshold.
    """
    labels = list(labels)
    y = np.asarray(events, float)
    n = np.asarray(totals, float)
    k = len(y)
    full = glmm_logit(y, n)
    mu, tau2, se_mu = full["mu"], full["tau2"], full["se"]
    var_mu = se_mu ** 2

    # Diagnostics on the corrected logit scale (0.5 correction, diagnostics
    # only; the pool itself is fitted on the raw counts by the GLMM).
    yi = np.log((y + 0.5) / (n - y + 0.5))
    vi = 1.0 / (y + 0.5) + 1.0 / (n - y + 0.5)
    r_i = (yi - mu) / np.sqrt(vi + tau2)
    bonf = float(norm.ppf(1 - 0.025 / k))
    crit_a = np.abs(r_i) > bonf
    crit_a25 = np.abs(r_i) > 2.5

    # Baujat-style Q contributions (common-effect weights, corrected scale)
    w_fe = 1.0 / vi
    mu_fe = (w_fe * yi).sum() / w_fe.sum()
    q_i = w_fe * (yi - mu_fe) ** 2
    q_tot = q_i.sum()

    # Leave-one-out GLMM refits
    loo_fits = []
    loo_rows = []
    for i in range(k):
        m = np.ones(k, bool)
        m[i] = False
        r = glmm_logit(y[m], n[m])
        loo_fits.append(r)
        loo_rows.append(dict(removed=labels[i], k_remaining=r["k"],
                             events_remaining=r["events"],
                             denom_remaining=r["denom"],
                             pooled=r["p"], lo=r["ci"][0], hi=r["ci"][1],
                             tau2=r["tau2"], i2=r["i2"],
                             rel_change=(r["p"] - full["p"]) / full["p"]))
    cooks = np.array([(mu - r["mu"]) ** 2 / var_mu for r in loo_fits])
    cook_threshold = 4.0 / k
    crit_b = cooks > cook_threshold
    rel_dp = np.array([(r["p"] - full["p"]) / full["p"] for r in loo_fits])
    dtau = np.array([r["tau2"] - tau2 for r in loo_fits])
    if tau2 >= 0.02:
        tau_flag = np.abs(dtau) / tau2 >= 0.50
    else:
        tau_flag = np.abs(dtau) >= 0.05
    crit_c = (np.abs(rel_dp) >= 0.10) | tau_flag

    ncrit = crit_a.astype(int) + crit_b.astype(int) + crit_c.astype(int)
    form_exclusion = k >= min_k_exclusion
    diagnostics = []
    for i in range(k):
        diagnostics.append(dict(
            study=labels[i], events=int(y[i]), n=int(n[i]),
            indiv_prop=float(y[i] / n[i]),
            studentized_resid=float(r_i[i]),
            bonf_threshold=bonf,
            crit_a_residual=bool(crit_a[i]),
            resid_gt_2p5=bool(crit_a25[i]),
            cooks_d=float(cooks[i]),
            cook_threshold=cook_threshold,
            crit_b_cook=bool(crit_b[i]),
            loo_pooled=float(loo_fits[i]["p"]),
            loo_rel_change=float(rel_dp[i]),
            loo_tau2=float(loo_fits[i]["tau2"]),
            loo_tau2_change=float(dtau[i]),
            crit_c_loo=bool(crit_c[i]),
            n_criteria=int(ncrit[i]),
            baujat_q_contrib=float(q_i[i]),
            baujat_q_share=float(100.0 * q_i[i] / q_tot) if q_tot > 0 else 0.0,
            in_exclusion_set=bool(ncrit[i] >= 2 and form_exclusion)))

    excl_idx = [i for i in range(k) if ncrit[i] >= 2] if form_exclusion else []
    exclusion_labels = [labels[i] for i in excl_idx]
    excluded_fit = None
    if excl_idx:
        m = np.ones(k, bool)
        m[excl_idx] = False
        excluded_fit = glmm_logit(y[m], n[m])

    return dict(full=full, diagnostics=diagnostics, loo=loo_rows,
                exclusion_labels=exclusion_labels, excluded_fit=excluded_fit,
                bonf_threshold=bonf, cook_threshold=cook_threshold)


def run_csv(input_csv, out_prefix):
    """Command-line driver: read a pool CSV, write summary/diagnostics/LOO."""
    import csv

    with open(input_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    labels = [r["study"] for r in rows]
    events = [float(r["events"]) for r in rows]
    totals = [float(r["total"]) for r in rows]
    res = diagnose_pool(labels, events, totals)
    full, ex = res["full"], res["excluded_fit"]

    summary = [dict(
        k=full["k"], events=full["events"], denom=full["denom"],
        pooled=full["p"], lo=full["ci"][0], hi=full["ci"][1],
        tau2=full["tau2"], i2=full["i2"],
        bonf_threshold=res["bonf_threshold"],
        cook_threshold=res["cook_threshold"],
        exclusion_set="; ".join(res["exclusion_labels"]) or "none",
        excl_k=ex["k"] if ex else "",
        excl_pooled=ex["p"] if ex else "",
        excl_lo=ex["ci"][0] if ex else "",
        excl_hi=ex["ci"][1] if ex else "",
        excl_tau2=ex["tau2"] if ex else "",
        excl_i2=ex["i2"] if ex else "")]
    with open(out_prefix + "-summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    with open(out_prefix + "-diagnostics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res["diagnostics"][0].keys()))
        w.writeheader()
        w.writerows(res["diagnostics"])
    with open(out_prefix + "-loo.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res["loo"][0].keys()))
        w.writeheader()
        w.writerows(res["loo"])
    return res


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 3:
        print("Usage: python outlier_diagnostics.py input.csv out-prefix")
        print("Input columns: study, events, total")
        raise SystemExit(1)
    run_csv(sys.argv[1], sys.argv[2])
    print("Wrote summary, diagnostics and leave-one-out CSVs.")
