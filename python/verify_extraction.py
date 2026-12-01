"""Verify an extraction dataset before it is pooled.

Purpose
-------
Two layers of checking for meta-analysis extraction data, run before any
pooling:

1. Internal consistency of the extraction file itself: required columns
   present, study labels present and unique, event counts are non-negative
   integers, totals are positive, and events never exceed totals.
2. Recomputation against reference values: for each pool in a reference
   file, the pooled estimate is recomputed from the extraction rows with
   the logit GLMM and compared with the reference (expected) pooled
   proportion and confidence interval. Every pool is reported as MATCH or
   MISMATCH with both values printed, so a discrepancy is visible rather
   than silently absorbed.

Inputs
------
Extraction CSV, one row per study, with columns:
    study, events, total, pool
(pool identifies which meta-analysis pool the row belongs to; extra
columns are ignored).

Reference CSV (optional), one row per pool, with columns:
    pool, k, events, denom, pooled, lo, hi
where pooled/lo/hi are proportions on the 0 to 1 scale. A row matches when
k, events and denom agree exactly and the recomputed pooled proportion and
interval agree with the reference within the tolerance (default 0.0006,
about 0.06 percentage points).

Outputs
-------
A verification report CSV with one row per check, and a printed summary.
Exit code 0 when every check passes, 1 otherwise, so the script can gate
an analysis pipeline.

Usage
-----
    python verify_extraction.py extraction.csv [--reference reference.csv] \
        [--report verification_report.csv] [--tolerance 0.0006]

Requirements: numpy, scipy (via subgroup_analysis).
"""

import argparse
import csv
import sys

import numpy as np

from subgroup_analysis import glmm_logit

REQUIRED_COLUMNS = ("study", "events", "total", "pool")


def check_internal(rows):
    """Internal consistency checks. Returns a list of problem strings."""
    problems = []
    seen = {}
    for i, r in enumerate(rows, start=2):  # row 1 is the header
        label = (r.get("study") or "").strip()
        pool = (r.get("pool") or "").strip()
        if not label:
            problems.append(f"line {i}: missing study label")
            continue
        key = (pool, label)
        if key in seen:
            problems.append(f"line {i}: duplicate study '{label}' in pool '{pool}' "
                            f"(first seen on line {seen[key]})")
        seen.setdefault(key, i)
        try:
            ev = float(r["events"])
            tot = float(r["total"])
        except (TypeError, ValueError):
            problems.append(f"line {i} ({label}): events/total not numeric")
            continue
        if ev != int(ev) or tot != int(tot):
            problems.append(f"line {i} ({label}): events/total must be whole numbers")
        if ev < 0:
            problems.append(f"line {i} ({label}): negative events ({ev:g})")
        if tot <= 0:
            problems.append(f"line {i} ({label}): total must be positive ({tot:g})")
        if ev > tot:
            problems.append(f"line {i} ({label}): events ({ev:g}) exceed total ({tot:g})")
    return problems


def check_reference(rows, reference_rows, tolerance=0.0006):
    """Recompute each reference pool from the extraction rows and compare.

    Returns a list of dicts: pool, k, events, denom, recomputed pooled/lo/hi,
    reference pooled/lo/hi, match (bool), detail.
    """
    by_pool = {}
    for r in rows:
        by_pool.setdefault((r.get("pool") or "").strip(), []).append(r)
    out = []
    for ref in reference_rows:
        pool = (ref.get("pool") or "").strip()
        members = by_pool.get(pool)
        if not members:
            out.append(dict(pool=pool, k=0, events=0, denom=0, pooled="",
                            lo="", hi="", ref_pooled=ref.get("pooled", ""),
                            ref_lo=ref.get("lo", ""), ref_hi=ref.get("hi", ""),
                            match=False, detail="pool not found in extraction file"))
            continue
        y = np.array([float(r["events"]) for r in members])
        n = np.array([float(r["total"]) for r in members])
        fit = glmm_logit(y, n)
        detail = []
        if fit["k"] != int(float(ref["k"])):
            detail.append(f"k {fit['k']} != reference {ref['k']}")
        if fit["events"] != int(float(ref["events"])):
            detail.append(f"events {fit['events']} != reference {ref['events']}")
        if fit["denom"] != int(float(ref["denom"])):
            detail.append(f"denom {fit['denom']} != reference {ref['denom']}")
        for name, got, want in (("pooled", fit["p"], float(ref["pooled"])),
                                ("lo", fit["ci"][0], float(ref["lo"])),
                                ("hi", fit["ci"][1], float(ref["hi"]))):
            if abs(got - want) > tolerance:
                detail.append(f"{name} {got:.4f} vs reference {want:.4f} "
                              f"(diff {abs(got - want):.4f} > tol {tolerance})")
        out.append(dict(pool=pool, k=fit["k"], events=fit["events"],
                        denom=fit["denom"], pooled=round(fit["p"], 4),
                        lo=round(fit["ci"][0], 4), hi=round(fit["ci"][1], 4),
                        ref_pooled=ref["pooled"], ref_lo=ref["lo"],
                        ref_hi=ref["hi"], match=not detail,
                        detail="; ".join(detail) or "ok"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("extraction", help="extraction CSV (study, events, total, pool)")
    ap.add_argument("--reference", help="reference CSV (pool, k, events, denom, pooled, lo, hi)")
    ap.add_argument("--report", default="verification_report.csv",
                    help="where to write the report CSV")
    ap.add_argument("--tolerance", type=float, default=0.0006,
                    help="absolute tolerance for pooled values (default 0.0006)")
    args = ap.parse_args(argv)

    with open(args.extraction, newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
        rows = list(reader)
    if missing:
        print(f"FAIL: extraction file is missing columns: {', '.join(missing)}")
        return 1
    if not rows:
        print("FAIL: extraction file has no data rows")
        return 1

    report = []
    problems = check_internal(rows)
    for p in problems:
        report.append(dict(check="internal", pool="", match=False, detail=p))
    if not problems:
        report.append(dict(check="internal", pool="", match=True,
                           detail=f"{len(rows)} rows passed internal consistency checks"))

    ok = not problems
    if args.reference:
        with open(args.reference, newline="") as f:
            reference_rows = list(csv.DictReader(f))
        for r in check_reference(rows, reference_rows, args.tolerance):
            report.append(dict(check="reference", pool=r["pool"], match=r["match"],
                               detail=(f"k={r['k']} events={r['events']} denom={r['denom']} "
                                       f"pooled={r['pooled']} [{r['lo']}, {r['hi']}] "
                                       f"vs reference {r['ref_pooled']} "
                                       f"[{r['ref_lo']}, {r['ref_hi']}]: {r['detail']}")))
            ok = ok and r["match"]

    with open(args.report, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["check", "pool", "match", "detail"])
        w.writeheader()
        w.writerows(report)
    n_match = sum(1 for r in report if r["match"])
    print(f"{n_match}/{len(report)} checks passed. Report: {args.report}")
    for r in report:
        if not r["match"]:
            print(f"  MISMATCH [{r['check']}] {r['pool']}: {r['detail']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
