"""Central styling seam.

The plotting layer has **one** place that decides visual constants: the
*active style*. It is process-global, set once by the notebook / CI harness,
so switching the whole app between looks is a single call, not an edit across
the ~25 chart functions.

This session ships a single style (``"marimo"``, the current look). The
research-paper style and the CI PDF export land in a later session; the seam is
already here so they drop in without churning call sites:

* chart functions read semantic sizes/weights from :func:`active_style` (e.g.
  ``active_style().line_main``) instead of hard-coding them, and
* colours come from :mod:`.palette`, which itself routes through the active
  style, so a print-safe paper palette can be swapped in centrally.

Adding the paper style later is: register another :class:`StyleContext` in
``_STYLES`` and teach :mod:`.palette` its colour overrides. Nothing else moves.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import matplotlib as mpl


@dataclass(frozen=True)
class StyleContext:
    """All visual constants for one look, resolved in one object.

    ``rc`` is pushed into ``matplotlib.rcParams`` by :func:`apply_style`; the
    remaining fields are *semantic* handles charts read directly so a later
    style can retune weights/alphas without every figure repeating a literal.
    """

    name: str
    # LLNCS figure-width budget (inches); mirrors ``primitives.TEXT_W(_HALF)``.
    text_w: float = 4.8
    text_w_half: float = 3.3
    # On-screen display width (inches) that notebook figures are widened to so
    # they fill the marimo content column (height is left unchanged). Applied
    # centrally in ``notebook_io.figure_block``; a paper style would set this to
    # ``text_w`` so figures keep their authored print width.
    fig_display_w: float = 9.0
    # Semantic line weights / band opacities charts read instead of literals.
    line_main: float = 1.5
    line_ref: float = 0.9
    band_alpha: float = 0.20
    band_alpha_light: float = 0.12
    rc: dict = field(default_factory=dict)
    # Per-style colour overrides consulted by :mod:`.palette` (empty = use the
    # palette's built-in marimo colours). Keyed by palette kind:
    # ``{"controller": {name: hex}, "route": {...}, "comm": {...}}``.
    palette_overrides: dict = field(default_factory=dict)


# The current marimo look, factored out of the old ``setup_style``.
_MARIMO = StyleContext(
    name="marimo",
    rc={
        # A fallback list rather than a bare "Arial": where Arial is missing
        # (the slim server image) matplotlib then uses the next font quietly
        # instead of warning on every text draw.
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans",
                            "DejaVu Sans"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "figure.titlesize": 10,
        "axes.linewidth": 0.8,
        "grid.alpha": 0.25,
        "legend.framealpha": 0.9,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "figure.constrained_layout.use": False,
    },
)

# The publication style for the paper (Elsevier ``elsarticle`` 3p, single
# column, Times; ``\textwidth = 486 pt ~= 6.72 in``). Figure fonts follow the
# IWAI companion paper's figures: Arial/sans-serif text with STIX mathtext,
# vector PDF output, colourblind-/greyscale-safe (Okabe-Ito) palette overrides.
# ``fig_display_w == text_w`` so nothing is widened on export.
_PAPER = StyleContext(
    name="paper",
    text_w=6.72,
    text_w_half=3.3,
    fig_display_w=6.72,
    line_main=1.2,
    line_ref=0.8,
    band_alpha=0.18,
    band_alpha_light=0.10,
    rc={
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans",
                            "DejaVu Sans"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "figure.titlesize": 9,
        "axes.linewidth": 0.6,
        "grid.alpha": 0.25,
        "legend.framealpha": 0.9,
        "savefig.dpi": 600,
        "savefig.format": "pdf",
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,   # embed TrueType (editable text in the PDF)
        "ps.fonttype": 42,
        "figure.constrained_layout.use": False,
    },
    palette_overrides={
        # Okabe-Ito colourblind-safe hues, as in the paper's benchmark figures
        # (the on-screen palette uses the same ones); distinct in greyscale too.
        "controller": {
            "fixed_time": "#000000",      # black (FT1)
            "fixed_time_028": "#666666",  # dark grey (FT2)
            "fixed_time_065": "#a6a6a6",  # light grey (FT3)
            "perfect_info": "#D55E00",    # vermillion (PI*)
            "reactive": "#003f6b",        # dark blue (RF)
            "reactive_tuned": "#0072B2",  # blue (RF*)
            "max_pressure": "#56B4E9",    # sky blue (MP)
            "webster": "#CC79A7",         # reddish purple (RW*)
            "anticipatory": "#E69F00",    # orange (AC)
            "aif": "#009E73",             # bluish green (AIF)
        },
        # Vivid, higher-contrast route hues (the old blue/bluish-green pair read
        # dark and low-contrast in the within-day figure). Kept colourblind-
        # and greyscale-legible: the only same-axes pair (flow alpha vs beta)
        # separates as blue vs coral, backed by the solid/dashed linestyles.
        "route": {
            "alpha": "#2D7DD2",   # blue (A--B intersection, L2)
            "beta": "#F45B69",    # coral (A--B bypass)
            "gamma": "#F9A620",   # amber (C--D, L6)
        },
        # Controller green-split phi_2 line (not a traveller route): a distinct
        # vivid green instead of the on-screen grey.
        "signal": {
            "phi2": "#2BA84A",
        },
        "comm": {
            "BL": "#666666",      # grey (reference)
            "CG": "#0072B2",      # blue
            "SN": "#D55E00",      # vermillion
            "CG+SN": "#CC79A7",   # reddish purple
        },
    },
)

# Registry of known styles.
_STYLES: dict[str, StyleContext] = {"marimo": _MARIMO, "paper": _PAPER}

_ACTIVE: StyleContext = _MARIMO


def apply_style(name: str = "marimo") -> StyleContext:
    """Make ``name`` the active style and push its rcParams into matplotlib.

    Called once by the notebook (via :func:`aif_traffic.plotting.setup_style`)
    or by the CI exporter with ``name="paper"`` before saving. rcParams are
    first reset to the matplotlib defaults so styles do not leak keys into one
    another (e.g. paper's font family / PDF font type must not persist after
    switching back to marimo). Returns the resolved :class:`StyleContext`.
    """
    global _ACTIVE
    try:
        style = _STYLES[name]
    except KeyError as exc:  # pragma: no cover - guards a typo'd style name
        raise ValueError(
            f"unknown style {name!r}; known styles: {sorted(_STYLES)}"
        ) from exc
    _ACTIVE = style
    mpl.rcParams.update(mpl.rcParamsDefault)
    mpl.rcParams.update(style.rc)
    return style


def active_style() -> StyleContext:
    """The style currently in effect (defaults to the marimo look)."""
    return _ACTIVE


def text_w() -> float:
    """Full figure-authoring width (inches) of the active style."""
    return _ACTIVE.text_w


def text_w_half() -> float:
    """Half (side-by-side) figure-authoring width (inches) of the active style."""
    return _ACTIVE.text_w_half
