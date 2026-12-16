"""
NOTE: note the best place to put it, will integrate into other UQ plots later

Multi-scene ensemble panels: the layout of the paper's Figure 6 (ensemble mean | ensemble-mean error | cross-seed
instability) with one row per seed-disagreement `arrays.npz`, so the rows can come from different benchmarks
(scenes or conditions). Colour scales can be shared per column across rows, so the rows can be compared directly.

    python -m coronerf.tools.paper_figures --kind ensemble_panels_multiscene --spec uq_ensemble_panels_multiscene.yaml

Spec key `ensemble_panels_multiscene`:
  rows:          list of {label, disagreement_npz, quantity}. Each npz is one `disagreement --kind batch` output
                 (diagnostics/seed_disagreement/<condition>/arrays.npz: one shell); quantity is ne or temp.
  columns:       any of gt, ens_mean, ens_err, disagreement (default: ens_mean, ens_err, disagreement).
  shared_color:  columns (default): one scale per column and quantity, pooled over the rows;
                 panels: every panel scaled on its own, as fig_ensemble_panels does.
  colorbar:      auto (default): one bar per column under the last row when the scale is shared and all rows
                 show one quantity, else a bar under every panel; shared or per_panel forces either
                 (per_panel raises plot.hspace to at least 0.3 to make room for the bars).
  vlim:          {column: [lo, hi]}: fixed limits that override the percentiles.
  annotate_rho:  false (default); true prints each row's shell Spearman ρ(σ_ens, ε_mean) on its σ_ens panel.
gt and ens_mean always share one scale (per quantity), so the truth and the mean read on the same colours.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable

from ..benchmark.config import load_yaml
from ..util.figure import _resolve_path, _savefig

# column -> (npz key, title, colour map; None = plot.field_cmap). Keys and titles as in fig_ensemble_panels.
COLS = {
    "gt":           ("{q}_gt",           "GT",                                                       None),
    "ens_mean":     ("{q}_ens_mean",     r"ensemble mean $\bar{m}(\mathbf{x})$",                     None),
    "ens_err":      ("{q}_true_err",     r"ensemble mean error $\epsilon_{\rm mean}(\mathbf{x})$",   "viridis"),
    "disagreement": ("{q}_disagreement", r"cross-seed instability $\sigma_{\rm ens}(\mathbf{x})$",   "cividis"),
}
FIELD_COLS = ("gt", "ens_mean")
QLAB = {"ne": r"$n_{\rm e}$", "temp": r"$T_{\rm e}$"}


def _spearman(a, b) -> float:
    a = np.asarray(a, float).ravel(); b = np.asarray(b, float).ravel()
    ok = np.isfinite(a) & np.isfinite(b); a, b = a[ok], b[ok]
    if a.size < 3:
        return float("nan")
    return float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])


def _frac(v) -> float:
    """0.06 or "6%" -> 0.06"""
    return float(v[:-1]) / 100.0 if isinstance(v, str) and v.endswith("%") else float(v)


def _limits(arrays, pct) -> tuple[float, float]:
    v = np.concatenate([np.asarray(a, float).ravel() for a in arrays]); v = v[np.isfinite(v)]
    if v.size == 0:
        return 0.0, 1.0
    lo, hi = (float(x) for x in np.percentile(v, pct))
    return (lo, hi) if hi > lo else (float(v.min()), float(v.max()) + 1e-12)


def fig_ensemble_panels_multiscene(spec_path, device_override=None, output_dir_override=None):
    spec_path = Path(spec_path).resolve(); root = spec_path.parent
    cfg = load_yaml(spec_path).get("ensemble_panels_multiscene", {}) or {}
    out = Path(output_dir_override) if output_dir_override else _resolve_path(cfg.get("output_dir", "../../paper_outputs/figures/uq"), root)
    out.mkdir(parents = True, exist_ok = True)

    rows = list(cfg.get("rows") or [])
    if not rows:
        raise ValueError("ensemble_panels_multiscene: `rows` is empty")
    columns = list(cfg.get("columns", ["ens_mean", "ens_err", "disagreement"]))
    unknown = [c for c in columns if c not in COLS]
    if unknown:
        raise ValueError(f"ensemble_panels_multiscene: unknown columns {unknown}; choose from {list(COLS)}")
    plot = dict(cfg.get("plot", {}) or {})
    pct = plot.get("percentile", [2, 98])
    shared = str(cfg.get("shared_color", "columns"))
    if shared not in ("columns", "panels"):
        raise ValueError(f"ensemble_panels_multiscene: shared_color must be columns or panels, not {shared}")
    vlim = {str(k): (float(v[0]), float(v[1])) for k, v in (cfg.get("vlim") or {}).items()}

    # ---- every row's maps, from its own benchmark
    data = []
    for r in rows:
        q = str(r.get("quantity", "ne"))
        d = np.load(_resolve_path(r["disagreement_npz"], root), allow_pickle = False)
        data.append({"q": q, "label": str(r.get("label", QLAB.get(q, q))),
                     "maps": {c: np.asarray(d[COLS[c][0].format(q = q)], float) for c in columns},
                     "lon": np.asarray(d[f"{q}_lon_deg"], float), "lat": np.asarray(d[f"{q}_lat_deg"], float),
                     "rho": _spearman(d[f"{q}_disagreement"], d[f"{q}_true_err"])})

    # ---- colour limits per (row, column): gt and ens_mean pooled together; shared_color=columns pools the rows
    #      that show the same quantity; vlim overrides
    lim = {}
    for q in sorted({x["q"] for x in data}):
        idx = [i for i, x in enumerate(data) if x["q"] == q]
        for c in columns:
            pool = [cc for cc in columns if cc in FIELD_COLS] if c in FIELD_COLS else [c]
            groups = [idx] if shared == "columns" else [[i] for i in idx]
            for g in groups:
                lo_hi = vlim.get(c) or _limits([data[i]["maps"][cc] for i in g for cc in pool], pct)
                for i in g:
                    lim[(i, c)] = lo_hi

    cbar = str(cfg.get("colorbar", "auto"))
    single_q = len({x["q"] for x in data}) == 1
    if cbar == "auto":
        cbar = "shared" if (shared == "columns" and single_q) else "per_panel"
    if cbar == "shared" and not (shared == "columns" and single_q):
        raise ValueError("ensemble_panels_multiscene: colorbar: shared needs shared_color: columns and one quantity in all rows")
    if cbar not in ("shared", "per_panel"):
        raise ValueError(f"ensemble_panels_multiscene: colorbar must be auto, shared or per_panel, not {cbar}")
    cbar_cols = set(plot.get("colorbar_columns", columns))
    cbar_h, cbar_pad = _frac(plot.get("cbar_size", 0.06)), _frac(plot.get("cbar_pad", 0.04))   # fractions of a map's height

    # ---- figure
    nrow, ncol = len(data), len(columns)
    fig = plt.figure(figsize = tuple(plot.get("figsize", [3.0 * ncol, 1.9 * nrow + 0.6])))
    hspace = float(plot.get("hspace", 0.08))
    if cbar == "per_panel":
        hspace = max(hspace, 0.3)                                   # room for each row's colour bars and tick labels
    gs = fig.add_gridspec(nrow, ncol, wspace = plot.get("wspace", 0.025), hspace = hspace)
    axes = [[fig.add_subplot(gs[i, j]) for j in range(ncol)] for i in range(nrow)]
    ims = [[None] * ncol for _ in range(nrow)]
    for i, x in enumerate(data):
        ext = [float(x["lon"].min()), float(x["lon"].max()), float(x["lat"].min()), float(x["lat"].max())]
        for j, c in enumerate(columns):
            ax = axes[i][j]
            cm = plt.get_cmap(COLS[c][2] or plot.get("field_cmap", "magma")).copy()
            cm.set_bad(plot.get("bad_color", "white"))
            vmin, vmax = lim[(i, c)]
            ims[i][j] = ax.imshow(x["maps"][c], origin = "lower", aspect = "auto", extent = ext, cmap = cm,
                                  vmin = vmin, vmax = vmax, interpolation = "nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(COLS[c][1], fontsize = plot.get("title_fontsize", 10))
            if j == 0:
                ax.set_ylabel(x["label"], fontsize = plot.get("label_fontsize", 10))
            if c == "disagreement" and bool(cfg.get("annotate_rho", False)) and np.isfinite(x["rho"]):
                ax.text(0.02, 0.96, rf"$\rho_\epsilon = {x['rho']:.2f}$", transform = ax.transAxes, ha = "left", va = "top",
                        fontsize = plot.get("annotation_fontsize", 8), color = "white",
                        bbox = {"facecolor": "black", "alpha": 0.5, "pad": 2, "edgecolor": "none"})
            if cbar == "per_panel" and c in cbar_cols:
                h_in = ax.get_position().height * fig.get_figheight()                   # this map's height [in]
                cax = make_axes_locatable(ax).append_axes("bottom", size = f"{100 * cbar_h}%", pad = cbar_pad * h_in)
                fig.colorbar(ims[i][j], cax = cax, orientation = "horizontal").ax.tick_params(labelsize = plot.get("cbar_fontsize", 7))

    # one colour bar per column, under the last row (all rows share its scale)
    if cbar == "shared":
        for j, c in enumerate(columns):
            if c not in cbar_cols:
                continue
            pos = axes[-1][j].get_position()
            h, pad = cbar_h * pos.height, cbar_pad * pos.height
            cax = fig.add_axes([pos.x0, pos.y0 - pad - h, pos.width, h])
            fig.colorbar(ims[-1][j], cax = cax, orientation = "horizontal").ax.tick_params(labelsize = plot.get("cbar_fontsize", 7))

    dpi = int(cfg.get("dpi", plot.get("dpi", 300)))
    return _savefig(fig, out / cfg.get("name", "fig_ensemble_panels_multiscene"), cfg.get("formats", ["pdf", "png"]), dpi)