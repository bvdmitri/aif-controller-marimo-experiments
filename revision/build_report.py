"""Build the revision report (Typst) from the run cache and text_changes.toml.

    uv run python revision/build_report.py [--quick] [--no-figures]

1. checks every ``old`` quote in ``text_changes.toml`` against the paper source
   (read-only), failing loudly if one is not found verbatim;
2. writes ``report/generated/changes.typ`` (word-level diffs) and
   ``report/generated/tables.typ`` (numbers from the experiments);
3. renders the figures and compiles ``report/report.typ`` to
   ``report/revision-report.pdf``.
"""

from __future__ import annotations

import argparse
import difflib
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis as A  # noqa: E402

HERE = Path(__file__).resolve().parent
REPORT = HERE / "report"
GEN = REPORT / "generated"
PAPER = Path("/Users/bvdmitri/Projects/Overleaf/aif-traffic")


# ---------------------------------------------------------------- text diffs
def paper_sources() -> dict[str, str]:
    files = [PAPER / "main.tex", *sorted((PAPER / "sections").glob("*.tex"))]
    return {str(f.relative_to(PAPER)): f.read_text() for f in files}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


_GREEK = {r"\alpha": "α", r"\beta": "β", r"\gamma": "γ", r"\phi": "φ", r"\kappa": "κ",
          r"\lambda": "λ", r"\times": "×", r"\pm": "±", r"\sum": "Σ", r"\Delta": "Δ",
          r"\approx": "≈", r"\rightarrow": "→", r"\geq": "≥", r"\leq": "≤"}


def latex_to_plain(s: str) -> str:
    s = _norm(s)
    s = s.replace("\\item", "•").replace("\\experimentsurl", "[dashboard URL]")
    s = s.replace("\\githuburl", "[repository URL]")
    s = re.sub(r"\\(?:citep|citet|cite)\{[^}]*\}", "[cite]", s)
    s = re.sub(r"(?:Section|Table|Figure|Eq\.)~\\(?:ref|eqref)\{([^}]*)\}",
               lambda m: m.group(0).split("~")[0] + " [ref]", s)
    s = re.sub(r"\\(?:ref|eqref)\{[^}]*\}", "[ref]", s)
    s = re.sub(r"\\url\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:emph|textit|textbf|mathrm|text)\{([^}]*)\}", r"\1", s)
    for k, v in _GREEK.items():
        s = s.replace(k, v)
    s = re.sub(r"_\{?(\w)\}?", lambda m: {"2": "₂", "6": "₆", "c": "c"}.get(m.group(1), m.group(1)), s)
    s = s.replace("$", "").replace("\\%", "%").replace("~", " ").replace("\\,", " ")
    s = s.replace("--", "–").replace("\\&", "&").replace("``", "“").replace("''", "”")
    s = s.replace("{", "").replace("}", "")
    return _norm(s)


def word_diff(old: str, new: str):
    a, b = re.findall(r"\S+\s*", old), re.findall(r"\S+\s*", new)
    sm = difflib.SequenceMatcher(a=[w.strip() for w in a], b=[w.strip() for w in b],
                                 autojunk=False)
    left, right = [], []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            left.append(("eq", "".join(a[i1:i2])))
            right.append(("eq", "".join(b[j1:j2])))
        else:
            if i2 > i1:
                left.append(("del", "".join(a[i1:i2])))
            if j2 > j1:
                right.append(("ins", "".join(b[j1:j2])))
    return left, right


def typ_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _toks(tokens) -> str:
    return "(" + ", ".join(f"({typ_str(k)}, {typ_str(s)})" for k, s in tokens) + ",)"


def build_changes() -> list[str]:
    data = tomllib.loads((HERE / "text_changes.toml").read_text())
    src = {k: _norm(v) for k, v in paper_sources().items()}
    errors, items = [], []
    for c in data["change"]:
        f = c["file"]
        if _norm(c["old"]) not in src.get(f, ""):
            errors.append(f"{c['id']}: old text not found verbatim in {f}")
        new = c["new"]
        for k in re.findall(r"\{\{(\w+)\}\}", new):
            if k not in NUMS:
                errors.append(f"{c['id']}: unknown number {{{{{k}}}}}")
            new = new.replace("{{" + k + "}}", NUMS.get(k, "??"))
        c["new"] = new
        if "---" in new or "\u2014" in new:
            errors.append(f"{c['id']}: em-dash in proposed text (repo rule)")
        left, right = word_diff(latex_to_plain(c["old"]), latex_to_plain(new))
        items.append(
            f"  {typ_str(c['id'])}: (where: {typ_str(c['where'])}, "
            f"note: {typ_str(c.get('note', ''))}, old: {_toks(left)}, new: {_toks(right)}),")
    if errors:
        raise SystemExit("text_changes.toml:\n  " + "\n  ".join(errors))
    GEN.mkdir(parents=True, exist_ok=True)
    (GEN / "changes.typ").write_text("#let changes = (\n" + "\n".join(items) + "\n)\n")
    return [c["id"] for c in data["change"]]


# ---------------------------------------------------------------- numbers
NUMS: dict[str, str] = {}


def build_numbers() -> None:
    """Key numbers quoted in the proposed text ({{key}} in text_changes.toml)
    and in the narrative (``nums.key`` in report.typ). Magnitudes only, one
    decimal; the sign is carried by the wording."""
    def mag(x, nd=1):
        return f"{abs(100 * x):.{nd}f}"

    n = {}
    t = A.e1_table().set_index("setting")
    rel = A.e1_seed_rel()
    for s, k in (("CG", "cg"), ("SN", "sn"), ("CG+SN", "cgsn"), ("RT", "rt"), ("ALL", "all")):
        r = rel[rel.setting == s].rel
        n[f"e1_{k}"] = mag(t.loc[s, "rel"])
        n[f"e1_{k}_min"] = mag(r.abs().min())
        n[f"e1_{k}_max"] = mag(r.abs().max())
        n[f"e1_{k}_nlower"] = f"{int(t.loc[s, 'n_lower'])}"
        n[f"e1_{k}_nhigher"] = f"{int(t.loc['BL', 'n'] - t.loc[s, 'n_lower'])}"
    n["e1_nseeds"] = f"{int(t.loc['BL', 'n'])}"
    e2 = A.e2_table()
    for s, k in (("CG", "cg"), ("SN", "sn")):
        r = e2[e2.setting == s].rel
        n[f"e2_{k}_min"], n[f"e2_{k}_max"] = mag(r.abs().min()), mag(r.abs().max())
    e3 = A.e3_table().set_index(["scenario", "setting", "group"])
    for sc in ("incident", "glitch"):
        for s in ("CG", "SN", "RT"):
            n[f"e3_{sc}_{s.lower()}_event"] = mag(e3.loc[(sc, s, "event"), "rel"], 0)
    n["e3_roadworks_rt_after"] = mag(e3.loc[("roadworks", "RT", "after"), "rel"], 0)
    n["e3_incident_rt_next"] = mag(e3.loc[("incident", "RT", "next"), "rel"], 0)
    n["e3_none_sn"] = mag(e3.loc[("none", "SN", "other"), "rel"], 0)
    m = A.summary()
    m = m[m.exp == "E1"].groupby(["label", "seed"])[["share_alpha", "SC"]].mean()
    n["corr_share_cost"] = f"{m.corr().iloc[0, 1]:.2f}"
    for dm in (1.0, 1.2, 1.4):
        tag = str(dm).replace(".", "")
        e4 = A.e4_table(dm).set_index("controller")
        for c in ("FT", "TOD", "RF", "MP", "WA", "AC", "FT-paper", "RF-paper"):
            if c in e4.index:
                n[f"e4_{tag}_{c.lower().replace('-', '')}"] = mag(e4.loc[c, "rel_vs_aif"], 0)
        n[f"e4_{tag}_aif_sd_vs_ac"] = mag(e4.loc["AIF", "SC_sd"] / e4.loc["AC", "SC_sd"] - 1, 0)
    e4 = A.e4_table(1.0).set_index("controller")
    for k, col in (("cost", "SC"), ("sd", "SC_sd"), ("pq", "peak_queue"), ("dphi", "dphi")):
        n[f"aifac_{k}"] = f"{100 * (1 - e4.loc['AIF', col] / e4.loc['AC', col]):.0f}"
    n["aifac_cost"] = f"{100 * (1 - e4.loc['AIF', 'SC'] / e4.loc['AC', 'SC']):.1f}"
    ch = A.chosen()
    n["ft_best_10"] = f"{ch['1.0']['FT']:.2f}"
    n["tod_10"] = ", ".join(f"{x:.2f}" for x in ch["1.0"]["TOD"])
    e4e = A.e4e_table().set_index("controller")
    n["e4e_aif"] = mag(e4e.loc["AIF", "rel"])
    n["e4e_ac"] = mag(e4e.loc["AC", "rel"])
    e5 = A.e5_table().set_index(["variant", "param"])
    n["e5_pe_vs_aif"] = mag(e5.loc[("PE", "k=1"), "SC"] / e5.loc[("AIF", "k=1"), "SC"] - 1)
    p5 = A._paired_col("E5", "PE|k=1", "AIF|k=1")
    n["e5_pe_nlower"] = f"{p5['n_lower']}/{p5['n']}"
    n["e5_aif_dphi"] = f"{e5.loc[('AIF', 'k=1'), 'dphi']:.2f}"
    n["e5_pe_dphi"] = f"{e5.loc[('PE', 'k=1'), 'dphi']:.2f}"
    n["e5_pe0_dphi"] = f"{e5.loc[('PE', 'k=0'), 'dphi']:.2f}"
    n["e5_aif0_dphi"] = f"{e5.loc[('AIF', 'k=0'), 'dphi']:.2f}"
    if ("AIF", "omega=0") in e5.index:
        n["e5_omega0_vs_aif"] = mag(e5.loc[("AIF", "omega=0"), "SC"] / e5.loc[("AIF", "k=1"), "SC"] - 1)
    st = A.stability_stats()
    n["stab_n"] = f"{len(st)}"
    n["stab_trend_med"] = f"{100 * st.trend30.abs().median():.1f}"
    n["stab_trend_max"] = f"{100 * st.trend30.abs().max():.1f}"
    n["stab_cv_med"] = f"{100 * st.cv.median():.0f}"
    b1 = A.b1_table().groupby("setting").mean(numeric_only=True)
    n["b1_maxslope"] = f"{b1.slope_last100_per_100d.abs().max() / b1.mean_last100.mean() * 100:.1f}"
    # realistic benchmark (AIF and AC see only the previous day's inflows)
    ac_l, fx_l = [], []
    for dm in (1.0, 1.2, 1.4):
        r = A.e4_real_table(dm).set_index("controller")
        ac_l.append(100 * r.loc["AC", "rel_vs_aif"])
        fx_l += [-100 * r.loc[c, "rel_vs_aif"] for c in ("FT", "TOD")]
        tag = str(dm).replace(".", "")
        for c in ("FT", "TOD", "RF", "MP", "WA", "AC"):
            n[f"r{tag}_{c.lower()}"] = mag(r.loc[c, "rel_vs_aif"], 0)
    n["r_ac_min"], n["r_ac_max"] = f"{min(ac_l):.0f}", f"{max(ac_l):.0f}"
    n["r_fixed_min"], n["r_fixed_max"] = f"{min(fx_l):.0f}", f"{max(fx_l):.0f}"
    r = A.e4_real_table(1.0).set_index("controller")
    for k, col in (("cost", "SC"), ("sd", "SC_sd"), ("pq", "peak_queue"), ("dphi", "dphi")):
        n[f"raifac_{k}"] = f"{100 * (1 - r.loc['AIF', col] / r.loc['AC', col]):.0f}"
    # changed conditions (E6, days 40-69)
    e6 = A.e6_table().set_index(["scenario", "controller", "period"])
    dd = [100 * e6.loc[("cd_demand_drop", c, "during"), "rel_vs_aif"] for c in ("FT", "TOD")]
    n["e6_dd_min"], n["e6_dd_max"] = f"{min(dd):.0f}", f"{max(dd):.0f}"
    n["e6_dd_after"] = f"{min(100 * e6.loc[('cd_demand_drop', c, 'after'), 'rel_vs_aif'] for c in ('FT', 'TOD')):.0f}"
    n["e6_bm_ft"] = mag(e6.loc[("bypass_maintenance", "FT", "during"), "rel_vs_aif"], 0)
    n["e6_bm_tod"] = mag(e6.loc[("bypass_maintenance", "TOD", "during"), "rel_vs_aif"], 0)
    n["e6_bm_ac"] = mag(e6.loc[("bypass_maintenance", "AC", "during"), "rel_vs_aif"], 0)
    n["e6_dd_ac"] = mag(e6.loc[("cd_demand_drop", "AC", "during"), "rel_vs_aif"], 0)
    for c in ("AIF", "FT", "TOD"):
        inc = e6.loc[("bypass_maintenance", c, "during"), "SC"] / e6.loc[("none", c, "during"), "SC"] - 1
        n[f"e6_bm_inc_{c.lower()}"] = mag(inc, 0)
    pe = [abs(100 * e6.loc[(sc, "PE", per), "rel_vs_aif"]) for sc in ("none", "bypass_maintenance", "cd_demand_drop") for per in ("during", "after")]
    n["e6_pe_max"] = f"{max(pe):.0f}"
    n["n_runs"] = f"{A.summary().key.nunique()}"
    NUMS.clear()
    NUMS.update(n)
    GEN.mkdir(parents=True, exist_ok=True)
    (GEN / "numbers.typ").write_text(
        "#let nums = (\n" + "\n".join(f"  {k}: {typ_str(v)}," for k, v in n.items()) + "\n)\n")


# ---------------------------------------------------------------- tables
def _f(x, nd=0, pct=False, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    if pct:
        x = 100 * x
    s = f"{x:+,.{nd}f}" if sign else f"{x:,.{nd}f}"
    return s.replace("-", "−") + ("%" if pct else "")


def _pm(m, c, nd=0, pct=False, sign=False):
    return f"{_f(m, nd, pct, sign)} ± {_f(c, nd, pct)}"


def typ_table(name: str, header: list[str], rows: list[list[str]], align: str,
              hl: set[int] | None = None) -> str:
    hl = hl or set()
    cells = []
    for i, r in enumerate(rows):
        for x in r:
            x = typ_str(str(x))
            cells.append(f"strong({x})" if i in hl else x)
    hdr = ", ".join(f"[*{h}*]" for h in header)
    body = ", ".join(cells)
    return (f"#let {name} = table(columns: {len(header)}, align: ({align}), "
            f"stroke: none, inset: (x: 4pt, y: 2.2pt), table.hline(), {hdr}, "
            f"table.hline(stroke: 0.5pt), {body}, table.hline())\n")


def build_tables() -> None:
    out = []
    # E0 reproduction
    e0 = A.e0_check()
    rows, hl = [], set()
    t3_ok = bool((e0[e0.table == "T3"].rel_err.abs() <= 0.005).all())
    out.append(f"#let e0_t3_ok = {'true' if t3_ok else 'false'}\n")
    for i, r in enumerate(e0[e0.table == "T5"].itertuples()):
        nd = 3 if r.paper < 1 else 1
        bad = abs(r.rel_err) > 0.005 if np.isfinite(r.rel_err) else False
        if bad:
            hl.add(i)
        rows.append([r.row, r.metric, _f(r.paper, nd), _f(r.rerun, nd),
                     _f(r.rerun_all90, nd), _f(r.rel_err, 1, pct=True, sign=True)])
    out.append(typ_table("t_e0", ["Row", "Metric", "Paper", "Re-run, last 30 d",
                                  "Re-run, all 90 d", "Δ (last 30 d)"], rows,
                         "left, left, right, right, right, right", hl))
    bad = e0[e0.rel_err.abs() > 0.005]
    out.append(f"#let e0_n_bad = {len(bad)}\n")

    # E1
    t = A.e1_table()
    rows = []
    for r in t.itertuples():
        rows.append([r.setting, _pm(r.SC / 1e3, r.SC_ci / 1e3, 1),
                     "ref." if r.setting == "BL" else _pm(r.rel, r.rel_ci, 1, True, True),
                     "–" if r.setting == "BL" else f"{int(r.n_lower)}/{int(r.n)}",
                     _pm(r.SC_sd / 1e3, r.SC_sd_ci / 1e3, 1), _pm(r.peak_L2, r.peak_L2_ci, 0),
                     _pm(r.share_alpha, r.share_alpha_ci, 3)])
    out.append(typ_table("t_e1", ["Setting", "Cost (k veh-min)", "Δ vs BL", "Seeds < BL",
                                  "Day-to-day SD (k)", "Peak L₂ (veh)", "Share α"],
                         rows, "left, right, right, center, right, right, right"))

    # E2
    t = A.e2_table()
    rows = []
    for N in sorted(t.N.unique()):
        r = [str(N)]
        for st in ("CG", "SN"):
            for win in ("d31_45", "d61_90"):
                x = t[(t.N == N) & (t.setting == st) & (t.window == win)].iloc[0]
                r.append(f"{_pm(x.rel, x.rel_ci, 1, True, True)} ({x.n_lower}/{x.n})")
        rows.append(r)
    out.append(typ_table("t_e2", ["N", "CG, days 31–45", "CG, days 61–90", "SN, days 31–45",
                                  "SN, days 61–90"], rows, "left, right, right, right, right"))

    # E3
    t = A.e3_table()
    gname = {"event": "event days", "next": "day after", "other": "other days",
             "before": "before", "after": "10 days after", "late": "days 60–89"}
    rows = []
    for sc in ["none", "incident", "roadworks", "glitch"]:
        ts = t[t.scenario == sc]
        for g in ts.group.unique():
            r = [sc, gname.get(g, g)]
            b = ts[(ts.setting == "BL") & (ts.group == g)].iloc[0]
            r.append(_f(b.SC / 1e3, 1))
            for st in ("CG", "SN", "RT", "RT+SN"):
                x = ts[(ts.setting == st) & (ts.group == g)].iloc[0]
                r.append(_pm(x.rel, x.rel_ci, 1, True, True))
            rows.append(r)
    out.append(typ_table("t_e3", ["Scenario", "Days", "BL cost (k)", "CG", "SN", "RT",
                                  "RT+SN"], rows,
                         "left, left, right, right, right, right, right"))

    # E4 per demand
    for dm in (1.0, 1.2, 1.4):
        t = A.e4_table(dm)
        rows, hl = [], set()
        for i, r in enumerate(t.itertuples()):
            name = {"FT-paper": "FT (paper, φ₂=0.45)", "FT": "FT (tuned)",
                    "TOD": "TOD-FT (tuned)", "RF-paper": "RF (paper gain)",
                    "RF": "RF (tuned gain)", "MP": "Max-pressure", "WA": "Webster-adaptive",
                    "AC": "AC", "AIF": "AIF"}[r.controller]
            if r.controller == "AIF":
                hl.add(i)
            rows.append([name, _pm(r.SC / 1e3, r.SC_ci / 1e3, 1),
                         "ref." if r.controller == "AIF" else _f(r.rel_vs_aif, 1, True, True),
                         _f(r.SC_sd / 1e3, 1), _f(r.peak_queue, 0), _f(r.peak_L6, 0),
                         _f(r.dphi, 2)])
        tag = str(dm).replace(".", "")
        out.append(typ_table(f"t_e4_{tag}", ["Controller", "Cost (k veh-min)", "vs AIF",
                                             "Day-to-day SD (k)", "Peak queue", "Peak L₆",
                                             "Σ|Δφ₂|"], rows,
                             "left, right, right, right, right, right, right", hl))

    # E4e oracle
    t = A.e4e_table()
    rows = [[r.controller, _pm(r.SC_oracle / 1e3, r.SC_oracle_ci / 1e3, 1),
             _pm(r.SC_prev / 1e3, r.SC_prev_ci / 1e3, 1), _pm(r.rel, r.rel_ci, 1, True, True),
             _f(r.dphi_oracle, 2), _f(r.dphi_prev, 2)] for r in t.itertuples()]
    out.append(typ_table("t_e4e", ["Controller", "Cost, same-day inflows", "Cost, previous day",
                                   "Δ", "Σ|Δφ₂| same-day", "Σ|Δφ₂| prev."], rows,
                         "left, right, right, right, right, right"))
    p = t.attrs["aif_vs_ac_prev"]
    out.append(f"#let e4e_aif_vs_ac = {typ_str(_pm(p['rel'], p['rel_ci'], 1, True, True))}\n")

    # E5
    t = A.e5_table()
    t = t[t.kappa.isna() | t.kappa.isin([0.0, 1.0, 8.0, 128.0, 512.0])]
    rows = []
    for r in t.itertuples():
        v = {"AIF": "full EFE", "PE": "point estimate"}[r.variant]
        prm = r.param.replace("k=", "κ = ").replace("lambda=0", "λ_c = 0").replace("omega=", "ω = ")
        rows.append([v, prm, _pm(r.SC / 1e3, r.SC_ci / 1e3, 1), _f(r.SC_sd / 1e3, 1),
                     _pm(r.dphi, r.dphi_ci, 2), _f(r.peak_queue, 0)])
    out.append(typ_table("t_e5", ["Scoring", "Setting", "Cost (k veh-min)", "Day-to-day SD (k)",
                                  "Σ|Δφ₂|", "Peak queue"], rows,
                         "left, left, right, right, right, right"))

    # B1
    t = A.b1_table()
    g = t.groupby("setting").mean(numeric_only=True)
    rows = [[s, _f(r.mean_60_89 / 1e3, 1), _f(r.mean_last100 / 1e3, 1),
             _f(r.slope_last100_per_100d / 1e3, 2, sign=True), _f(r.max_dev_last100, 0, True)]
            for s, r in g.iterrows()]
    out.append(typ_table("t_b1", ["Setting", "Cost days 60–89 (k)", "Cost days 90–179 (k)",
                                  "Trend days 90–179 (k per 100 d)", "Max daily deviation"],
                         rows, "left, right, right, right, right"))
    # realistic benchmark (previous-day forecast for AIF and AC)
    names = {"FT": "FT (tuned*)", "TOD": "TOD-FT (tuned*)", "RF": "RF (tuned gain)",
             "MP": "Max-pressure", "WA": "Webster-adaptive", "AC": "AC", "AIF": "AIF"}
    for dm in (1.0, 1.2, 1.4):
        t = A.e4_real_table(dm)
        rows, hl = [], set()
        for i, r in enumerate(t.itertuples()):
            if r.controller == "AIF":
                hl.add(i)
            rows.append([names[r.controller], _pm(r.SC / 1e3, r.SC_ci / 1e3, 1),
                         "ref." if r.controller == "AIF" else _f(r.rel_vs_aif, 1, True, True),
                         _f(r.SC_sd / 1e3, 1), _f(r.peak_queue, 0), _f(r.dphi, 2)])
        tag = str(dm).replace(".", "")
        out.append(typ_table(f"t_r_{tag}", ["Controller", "Cost (k veh-min)", "vs AIF",
                                            "Day-to-day SD (k)", "Peak queue", "Σ|Δφ₂|"],
                             rows, "left, right, right, right, right, right", hl))
    # changed conditions
    t = A.e6_table()
    scen = {"none": "unchanged", "bypass_maintenance": "bypass maintenance",
            "cd_demand_drop": "C–D demand −50%"}
    rows = []
    for sc, lab in scen.items():
        for c in A.E6_CTRLS:
            r = [lab, names.get(c, "AIF, point estimate" if c == "PE" else c)]
            for per in ("before", "during", "after"):
                x = t[(t.scenario == sc) & (t.controller == c) & (t.period == per)].iloc[0]
                r.append(f"{_f(x.SC / 1e3, 1)}" if c == "AIF" else
                         f"{_f(x.SC / 1e3, 1)} ({_f(x.rel_vs_aif, 0, True, True)})")
            rows.append(r)
    out.append(typ_table("t_e6", ["Scenario", "Controller", "Days 25–39", "Days 40–69",
                                  "Days 70–89"], rows, "left, left, right, right, right"))
    GEN.mkdir(parents=True, exist_ok=True)
    (GEN / "tables.typ").write_text("".join(out))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    A.QUICK = a.quick
    build_numbers()
    ids = build_changes()
    build_tables()
    if not a.no_figures:
        cmd = [sys.executable, str(HERE / "figures.py")] + (["--quick"] if a.quick else [])
        subprocess.run(cmd, check=True)
    for src, pdf in (("summary.typ", "revision-summary.pdf"),
                     ("changes.typ", "proposed-changes.pdf")):
        subprocess.run(["typst", "compile", str(REPORT / src), str(REPORT / pdf)], check=True)
        print(f"wrote {REPORT / pdf}")
    print(f"{len(ids)} text changes")


if __name__ == "__main__":
    main()
