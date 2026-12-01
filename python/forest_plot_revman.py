"""RevMan-style forest plot renderer.

Purpose
-------
Draw forest plots in the layout used by Cochrane RevMan: white background,
bold black headers with a rule underneath, blue square markers (colour
#1f6fb2) whose AREA is proportional to the study weight, blue 95% CI lines,
a blue diamond with a black edge for pooled estimates, bold total rows, a
right-hand effect column, and RevMan-standard footer lines (total events,
heterogeneity, test for overall effect).

Inputs
------
The main entry point is forest(). It takes a list of row dicts (studies,
headings, subtotals, notes) and a column-layout dict; see the docstring of
forest() for the exact format. The statistical helpers in this module
(wilson_interval, log_risk_ratio, reml_pool) compute the numbers that are
typically plotted for single-arm proportions and two-arm contrasts.

Outputs
-------
A PNG file (3000 px wide at 200 dpi) and, alongside it, a PDF of the same
figure. The canvas width is fixed at 15 inches so that font sizes match
across every figure produced with this renderer.

Requirements: numpy, scipy, matplotlib.
"""

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar

BLUE = "#1f6fb2"
plt.rcParams["font.family"] = "DejaVu Sans"

ROW_H = 0.40      # inches per row
FS = 12           # base font size (single size across all plots)
FS_HEAD = 12.5
FS_FOOT = 11
MAX_MARKER_AREA = 520.0   # pt^2 for the largest-weight study in a plot


# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------

def wilson_interval(x, n, z=1.959964):
    """Wilson score interval for a binomial proportion.

    Returns (p, lo, hi): the observed proportion and its 95% interval.
    """
    if n == 0:
        return (0.0, 0.0, 1.0)
    p = x / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def log_risk_ratio(e1, n1, e2, n2):
    """Log risk ratio and its variance for a two-arm contrast.

    e1/n1 are events/total in group 1, e2/n2 in group 2. A 0.5 continuity
    correction is added to all four cells of a study only when at least one
    cell is zero.
    """
    a, b, c, d = e1, n1 - e1, e2, n2 - e2
    if min(a, b, c, d) == 0:
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    y = math.log((a / (a + b)) / (c / (c + d)))
    v = 1 / a - 1 / (a + b) + 1 / c - 1 / (c + d)
    return y, v


def reml_pool(ys, vs):
    """Random-effects meta-analysis of effect sizes by REML.

    ys are study effects on an additive scale (for example log risk ratios)
    and vs their within-study variances. Returns a dict with the pooled
    effect exponentiated back to the ratio scale (est, lo, hi), tau2,
    Cochran's Q, I2, a Wald p-value, the z statistic, and percentage weights.
    For ratio measures pass log-scale effects; est/lo/hi are then ratios.
    """
    ys = np.array(ys, float)
    vs = np.array(vs, float)
    k = len(ys)
    wf = 1 / vs
    muf = float(np.sum(wf * ys) / np.sum(wf))
    Q = float(np.sum(wf * (ys - muf) ** 2))
    df = k - 1
    if k == 1:
        se = math.sqrt(vs[0])
        return dict(est=math.exp(ys[0]), lo=math.exp(ys[0] - 1.96 * se),
                    hi=math.exp(ys[0] + 1.96 * se), tau2=0.0, Q=0.0, df=0,
                    I2=0.0, p=2 * (1 - stats.norm.cdf(abs(ys[0] / se))),
                    w=[100.0], z=ys[0] / se)

    def nll(t2):
        w = 1 / (vs + t2)
        mu = np.sum(w * ys) / np.sum(w)
        return 0.5 * (np.sum(np.log(vs + t2))
                      + np.sum((ys - mu) ** 2 / (vs + t2)) + np.log(np.sum(w)))

    t2 = float(minimize_scalar(nll, bounds=(0, 10), method="bounded").x)
    w = 1 / (vs + t2)
    mu = float(np.sum(w * ys) / np.sum(w))
    se = math.sqrt(1 / np.sum(w))
    I2 = max(0.0, (Q - df) / Q * 100) if Q > 0 else 0.0
    return dict(est=math.exp(mu), lo=math.exp(mu - 1.96 * se),
                hi=math.exp(mu + 1.96 * se), tau2=t2, Q=Q, df=df, I2=I2,
                p=2 * (1 - stats.norm.cdf(abs(mu / se))),
                w=[float(100 * wi / np.sum(w)) for wi in w], z=mu / se)


def lr_round(ws):
    """Largest-remainder rounding to 1 decimal; the result sums to 100.0.

    Use for displayed percentage weights, so that the weights printed on a
    forest plot add up to exactly the printed total.
    """
    raw = [w * 10 for w in ws]
    base = [math.floor(r) for r in raw]
    rem = sorted(range(len(ws)), key=lambda i: -(raw[i] - base[i]))
    for i in range(int(round(1000 - sum(base)))):
        base[rem[i % len(rem)]] += 1
    return [b / 10 for b in base]


def format_p(p):
    """One P-value format: 'P = 0.020' style, 'P < 0.001' below 0.001."""
    if isinstance(p, str):
        return "P < 0.001" if p.startswith("<") else f"P = {float(p):.3f}"
    if p < 0.001:
        return "P < 0.001"
    return f"P = {p:.3f}"


def heterogeneity_line(tau2, Q, df, I2):
    """RevMan-style heterogeneity footer line."""
    return (f"Heterogeneity: Tau\u00b2 = {tau2:.3f}; Chi\u00b2 = {Q:.2f}, "
            f"df = {df} ({format_p(stats.chi2.sf(Q, df))}); I\u00b2 = {I2:.0f}%")


# ---------------------------------------------------------------------------
# Renderer
# ---------------------------------------------------------------------------

def _scale_fn(scale, lo, hi, px0, px1):
    if scale == "log":
        l0, l1 = np.log10(lo), np.log10(hi)
        return lambda v: px0 + (np.log10(max(v, lo)) - l0) / (l1 - l0) * (px1 - px0)
    return lambda v: px0 + (v - lo) / (hi - lo) * (px1 - px0)


def forest(rows, cols, scale, lo, hi, ticks, ticklabels, null,
           favours=None, footer=None, outfile=None, dpi=200, axis_title=None):
    """Draw one forest plot.

    rows: list of dicts:
       type 'heading'  : {text}
       type 'study'    : {label, cells: [str, ...], weight: str (optional),
                          est, lo, hi, effect: str,
                          lo_arrow / hi_arrow: bool (CI clipped at axis edge)}
       type 'subtotal' : {label, cells (bold), weight, est, lo, hi, effect}
       type 'note'     : {text}  small left-aligned line
       type 'blank'    : {}
    cols: study_x, cell_x (list), weight_x (right edge), weight_head (bool),
          plot_x0, plot_x1, effect_x, group_headers [(x_centre, text)],
          col_headers [(x, text, align)], effect_name, subheader.
    Marker size: study rows carry 'wfrac' (weight fraction). Areas are scaled
    so the largest wfrac in the plot gets MAX_MARKER_AREA; rows without a
    wfrac get 0.35 of the maximum area.
    """
    n = len(rows)
    header_h = 1.00
    axis_h = 0.85 + (0.34 if axis_title else 0.0)
    foot_h = 0.42 * (len(footer) + 1) + 0.18 if footer else 0.15
    height = header_h + n * ROW_H + axis_h + foot_h + 0.12
    fig = plt.figure(figsize=(15, height), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, height)
    ax.axis("off")
    X = _scale_fn(scale, lo, hi, cols["plot_x0"], cols["plot_x1"])
    y_top = height - 0.18
    subheader = cols.get("subheader", "IV, Random, 95% CI")

    # ---- header ----
    ax.text(cols["study_x"], y_top, "Study or Subgroup", fontsize=FS_HEAD,
            fontweight="bold", va="top", ha="left")
    for xc, t in cols.get("group_headers", []):
        ax.text(xc, y_top, t, fontsize=FS_HEAD, fontweight="bold", va="top", ha="center")
    if cols.get("weight_head"):
        ax.text(cols["weight_x"], y_top, "Weight", fontsize=FS_HEAD,
                fontweight="bold", va="top", ha="right")
    ax.text((cols["plot_x0"] + cols["plot_x1"]) / 2, y_top, cols["effect_name"],
            fontsize=FS_HEAD, fontweight="bold", va="top", ha="center")
    ax.text(cols["effect_x"], y_top, cols["effect_name"], fontsize=FS_HEAD,
            fontweight="bold", va="top", ha="left")
    y2 = y_top - 0.42
    for x, t, al in cols.get("col_headers", []):
        ax.text(x, y2, t, fontsize=FS, va="top", ha=al)
    if subheader:
        ax.text((cols["plot_x0"] + cols["plot_x1"]) / 2, y2, subheader,
                fontsize=FS, va="top", ha="center")
        if len(subheader) > 24:  # long method label: right-align so it stays on canvas
            ax.text(99.8, y2, subheader, fontsize=FS, va="top", ha="right")
        else:
            ax.text(cols["effect_x"], y2, subheader, fontsize=FS, va="top", ha="left")
    rule_y = y2 - 0.38
    ax.plot([0.2, 99.8], [rule_y, rule_y], color="black", lw=1.1)

    # ---- rows ----
    wmax = max([r.get("wfrac", 0) for r in rows if r["type"] == "study"] + [0.001])
    y = rule_y - 0.30
    for r in rows:
        t = r["type"]
        if t == "heading":
            ax.text(cols["study_x"], y, r["text"], fontsize=FS, fontweight="bold",
                    va="center", ha="left")
        elif t in ("study", "subtotal"):
            bold = t == "subtotal"
            fw = "bold" if bold else "normal"
            ax.text(cols["study_x"], y, r["label"], fontsize=FS, fontweight=fw,
                    va="center", ha="left")
            for cx, val in zip(cols["cell_x"], r.get("cells", [])):
                if val != "":
                    ax.text(cx, y, val, fontsize=FS, fontweight=fw, va="center", ha="center")
            if r.get("weight"):
                ax.text(cols["weight_x"], y, r["weight"], fontsize=FS, fontweight=fw,
                        va="center", ha="right")
            cx = X(r["est"])
            x0, x1 = X(r["lo"]), X(r["hi"])
            ax.plot([x0, x1], [y, y], color=BLUE, lw=1.6, solid_capstyle="butt", zorder=3)
            if r.get("lo_arrow"):
                ax.scatter([cols["plot_x0"] + 0.35], [y], marker="<", s=55,
                           color=BLUE, zorder=4, clip_on=False)
            if r.get("hi_arrow"):
                ax.scatter([cols["plot_x1"] - 0.35], [y], marker=">", s=55,
                           color=BLUE, zorder=4, clip_on=False)
            if t == "study":
                wf = r.get("wfrac")
                area = MAX_MARKER_AREA * (wf / wmax) if wf else MAX_MARKER_AREA * 0.35
                ax.scatter([cx], [y], marker="s", s=area, color=BLUE,
                           edgecolors=BLUE, linewidths=0.5, zorder=5)
            else:
                pts = [(x0, y), (cx, y + ROW_H * 0.38), (x1, y), (cx, y - ROW_H * 0.38)]
                ax.add_patch(Polygon(pts, closed=True, facecolor=BLUE,
                                     edgecolor="black", lw=0.8, zorder=5))
            ax.text(cols["effect_x"], y, r["effect"], fontsize=FS, fontweight=fw,
                    va="center", ha="left")
        elif t == "note":
            ax.text(cols["study_x"], y, r["text"], fontsize=FS_FOOT, va="center", ha="left")
        y -= ROW_H * (0.78 if t == "note" else 1.0)
    rows_bottom = y + ROW_H * 0.55

    # null line: confined to the rows area, never runs into the footer
    if null is not None:
        ax.plot([X(null), X(null)], [rows_bottom + 0.12, rule_y - 0.08],
                color="black", lw=1.0, zorder=1)
    # ---- axis ----
    ax_y = rows_bottom - 0.28
    ax.plot([cols["plot_x0"], cols["plot_x1"]], [ax_y, ax_y], color="black", lw=1.0)
    for tv, tl in zip(ticks, ticklabels):
        ax.plot([X(tv), X(tv)], [ax_y, ax_y - 0.14], color="black", lw=1.0)
        ax.text(X(tv), ax_y - 0.24, tl, fontsize=FS, va="top", ha="center")
    fy = ax_y - 0.62
    if axis_title:
        ax.text((cols["plot_x0"] + cols["plot_x1"]) / 2, fy, axis_title,
                fontsize=FS, va="top", ha="center")
        fy -= 0.36
    if favours:
        mid = X(null)
        ax.text((cols["plot_x0"] + mid) / 2, fy, favours[0], fontsize=FS, va="top", ha="center")
        ax.text((mid + cols["plot_x1"]) / 2, fy, favours[1], fontsize=FS, va="top", ha="center")
    # ---- footer ----
    if footer:
        ffy = fy - (0.55 if (favours or axis_title) else 0.40)
        for line in footer:
            ffy -= 0.34
            ax.text(0.3, ffy, line, fontsize=FS_FOOT, va="top", ha="left")
    fig.savefig(outfile, dpi=dpi, facecolor="white")
    if outfile.endswith(".png"):
        fig.savefig(outfile.replace(".png", ".pdf"), facecolor="white")
    plt.close(fig)
    return outfile


# ---------------------------------------------------------------------------
# Column layouts
# ---------------------------------------------------------------------------

def two_arm_cols(group1, group2, effect_name, subheader="IV, Random, 95% CI"):
    """Column layout for a two-arm contrast plot (Events/Total per group)."""
    return dict(study_x=0.3, cell_x=[33.5, 38.5, 44.5, 49.5], weight_x=56.0,
                plot_x0=59.0, plot_x1=83.0, effect_x=85.0, weight_head=True,
                effect_name=effect_name, subheader=subheader,
                group_headers=[(36.0, group1), (47.0, group2)],
                col_headers=[(33.5, "Events", "center"), (38.5, "Total", "center"),
                             (44.5, "Events", "center"), (49.5, "Total", "center")])


def single_arm_cols(effect_name):
    """Column layout for a single-arm (one Events/Total column) plot."""
    return dict(study_x=0.3, cell_x=[36.0, 42.5], weight_x=52.0,
                plot_x0=56.0, plot_x1=82.0, effect_x=84.0, weight_head=True,
                effect_name=effect_name, subheader="GLMM (logit), Random, 95% CI",
                group_headers=[],
                col_headers=[(36.0, "Events", "center"), (42.5, "Total", "center")])
