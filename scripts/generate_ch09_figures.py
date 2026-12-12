"""Build Chapter 09 PNGs and numerical evidence from trusted Lab 05 definitions."""

import argparse
import json
from pathlib import Path

import nbformat

import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle


FIGURE_NAMES = [
    "ch09-01-attention-matrix-heatmap.png",
    "ch09-02-token-to-token-connectivity.png",
    "ch09-03-layerwise-attention-patterns.png",
    "ch09-04-attention-head-comparison.png",
    "ch09-05-attention-weight-vs-value-intervention.png",
]
_INK, _NEUTRAL, _RULE = "#0F172A", "#64748B", "#E2E8F0"
_QUERY, _VALUE, _WEIGHT, _NEGATIVE = "#2563EB", "#059669", "#7C3AED", "#DC2626"
_VIOLET = LinearSegmentedColormap.from_list(
    "attention", ["#FAF8FF", "#DDD6FE", "#AB8DF5", _WEIGHT, "#381078"]
)


def _axes(fig, x, y, width, height):
    """All page coordinates are in inches from the lower-left corner."""
    return fig.add_axes([x / 16, y / 9, width / 16, height / 9])


def _label(fig, x, y, text, size=14, color=_INK, *, bold=False, align="center"):
    fig.text(x / 16, y / 9, text, ha=align, va="center", fontsize=size,
             color=color, weight="bold" if bold else "normal")


def _line(fig, x0, y0, x1, y1):
    line = Line2D([x0 / 16, x1 / 16], [y0 / 9, y1 / 9],
                  color=_RULE, lw=1.1, transform=fig.transFigure)
    fig.add_artist(line)


def _page(title, subtitle):
    fig = plt.figure(figsize=(16, 9), dpi=300, facecolor="white")
    _label(fig, .8, 8.14, title, 30, bold=True, align="left")
    _label(fig, .82, 7.55, subtitle, 15.5, _NEUTRAL, align="left")
    _line(fig, .82, 7.18, 15.18, 7.18)
    return fig


def _heat(ax, matrix, labels, limits=(0., 1.), *, digits=6, focus=None, size=13, sources=None):
    """Keep unrounded data, Query rows and source columns in the image artist."""
    image = ax.imshow(matrix, cmap=_VIOLET, vmin=limits[0], vmax=limits[1],
                      interpolation="nearest", origin="upper", aspect="auto")
    rows, cols = matrix.shape
    ax.set_xticks(range(cols), labels=labels if sources is None else sources)
    ax.set_yticks(range(rows), labels=labels)
    ax.tick_params(axis="both", length=0, pad=6, labelsize=size, colors=_INK)
    ax.set_xticks(np.arange(cols - 1) + .5, minor=True)
    ax.set_yticks(np.arange(rows - 1) + .5, minor=True)
    ax.tick_params(which="minor", length=0)
    ax.grid(False)
    ax.grid(which="minor", color="white", lw=1)
    ax.spines[:].set_visible(False)
    for i, j in np.ndindex(matrix.shape):
        value = matrix[i, j]
        rgb = np.asarray(image.cmap(image.norm(value))[:3])
        linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055)**2.4)
        light = linear @ [.2126, .7152, .0722]
        ax.text(j, i, f"{value:.{digits}f}", ha="center", va="center",
                weight="bold" if i == focus else "normal", fontsize=size,
                color="white" if light < .2 else _INK)
    if focus is not None:
        ax.add_patch(Rectangle((-.5, focus - .5), cols, 1, fill=False, edgecolor=_QUERY,
                               lw=1.8, zorder=4, clip_on=False))
        ax.get_yticklabels()[focus].set(color=_QUERY, weight="bold")
    return image


def _scale(fig, image, bounds, *, vertical=False, ticks=None, size=12):
    scale = fig.colorbar(image, cax=_axes(fig, *bounds), ticks=ticks,
                         orientation="vertical" if vertical else "horizontal")
    scale.outline.set_visible(False)
    scale.ax.tick_params(labelsize=size, length=3, color=_NEUTRAL, labelcolor=_INK)
    if vertical:
        scale.set_label("Attention Weight", size=13, labelpad=8)


def _matrix_comparison(data):
    a, tokens = data["A"], data["tokens"]
    fig = _page("Reading an Attention Matrix",
                "Both panels show the same nine weights. The outline marks the Query at position 2 (robot).")
    _line(fig, 8, 1.09, 8, 6.93)
    for shift, title, limits in [(0, "Fixed scale", (0, 1)),
                                 (7.47, "Enhanced contrast", (a.min(), a.max()))]:
        x = shift + 2.04
        _label(fig, x + 2.08, 6.70, title, 18, bold=True)
        text = "[0, 1]" if not shift else f"[{limits[0]:.6f}, {limits[1]:.6f}]"
        _label(fig, x + 2.08, 6.31, text, 13.5, _WEIGHT)
        ax = _axes(fig, x, 1.90, 4.16, 4.16)
        image = _heat(ax, a, tokens, limits, focus=1)
        ax.set_xlabel("Key / Value Source Position", fontsize=14, labelpad=10)
        ax.set_ylabel("Query Position", fontsize=14, labelpad=9)
        ticks = np.linspace(*limits, 5)
        _scale(fig, image, (x + 4.43, 1.90, .20, 4.16), vertical=True, ticks=ticks)
    _line(fig, .82, .98, 15.18, .98)
    _label(fig, .82, .54, "Row sums", 15, bold=True, align="left")
    for i, (token, total) in enumerate(zip(tokens, a.sum(axis=1))):
        _label(fig, 4.65 + 4.36 * i, .54, f"{token}    {total:.6f}", 15,
               _QUERY if i == 1 else _INK, bold=(i == 1))
    return fig


def _connectivity(data, lab):
    a, tokens = data["A"], data["tokens"]
    fig = _page("Attention as Directed Weighted Connectivity",
                "Arrows follow Value aggregation from source to target. Line width in points equals 12 × attention weight.")
    _line(fig, 8, 1.10, 8, 6.89)
    for left, tau in ((.82, 0.), (8.28, .3)):
        view = lab["edges"](a, 1, threshold=tau)
        heading = "All three sources" if tau == 0 else rf"Threshold  $\tau = {tau:.1f}$"
        _label(fig, left + 3.45, 6.70, heading, 18, bold=True)
        ax = _axes(fig, left, 1.60, 6.90, 4.70)
        ax.set(xlim=(0, 6.9), ylim=(0, 4.7))
        ax.set_axis_off()
        ax.text(1.00, 4.39, "Source Values", ha="center", color=_VALUE, size=14, weight="bold")
        ax.text(5.85, 4.39, "Query output", ha="center", color=_QUERY, size=14, weight="bold")
        ax.add_patch(Rectangle((4.91, 1.52), 1.88, 1.14, facecolor="#EFF6FF", edgecolor=_QUERY))
        ax.text(5.85, 2.29, tokens[1], ha="center", va="center", size=17, color=_QUERY, weight="bold")
        ax.text(5.85, 1.88, r"$\mathbf{z}_2$", ha="center", va="center", size=17, color=_VALUE)
        for j, token in enumerate(tokens):
            y = 2.09 + (1-j) * 1.50
            visible = j in view["indices"]
            ax.add_patch(Rectangle((.12, y-.40), 1.76, .80, facecolor="#ECFDF5" if visible else "#F8FAFC",
                                   edgecolor=_VALUE if visible else _RULE))
            ax.text(1., y, rf"$\mathbf{{v}}_{j+1}$   {token}", va="center", ha="center",
                    size=15, color=_INK if visible else _NEUTRAL)
            if visible:
                # The target index is 1 in Python, i = 2 in the printed equations.
                end_y = 2.09 + (1-j) * .35
                arrow = FancyArrowPatch((1.94, y), (4.82, end_y), arrowstyle="-|>",
                                        lw=12*a[1, j], mutation_scale=17, color=_WEIGHT,
                                        shrinkA=0, shrinkB=0, gid=f"edge-{j}-1")
                ax.add_patch(arrow)
                ax.text(3.38, (y + end_y)/2 + (.34 if j == 1 else .46), f"{a[1, j]:.6f}", ha="center",
                        va="center", color=_WEIGHT, size=14.5, weight="bold")
            else:
                ax.text(3.38, y, "Hidden by threshold", size=12.5, color=_NEUTRAL,
                        ha="center", va="center")
        _label(fig, left + 3.45, 1.32,
               f"Retained mass   {view['retained']:.6f}     Hidden mass   {view['omitted']:.6f}", 13.8, bold=True)
    _line(fig, .82, .98, 15.18, .98)
    _label(fig, .82, .54, "Visualization filtering only.", 14, _QUERY, bold=True, align="left")
    _label(fig, 15.18, .54, "Both outputs still include all three sources, including robot itself.",
           14, _NEUTRAL, align="right")
    return fig


def _pattern_comparison(demo, *, heads):
    if heads:
        title = "Different Attention Heads, Different Patterns"
        subtitle = "These synthetic heads differ in position preference. The patterns alone cannot establish linguistic functions."
        titles = ("Head 1", "Head 2", "Head 3")
        names = ("Self-position preference", "Previous-position preference", "First-position preference")
        arrays = demo["heads"]
    else:
        title = "Comparing Attention Patterns Across Layers"
        subtitle = "Synthetic illustrative attention patterns; not measurements from a pretrained model."
        titles = ("Illustrative Layer A", "Illustrative Layer B", "Illustrative Layer C")
        names = ("Local", "Broad", "Position-focused")
        arrays = demo["layers"]
    fig = _page(title, subtitle)
    labels = [f"{i}  {token}" for i, token in enumerate(demo["tokens"])]
    sources = [f"{i}\n{token}" for i, token in enumerate(demo["tokens"])]
    for i, matrix in enumerate(arrays):
        x = 1.74 + i * 4.86
        _label(fig, x + 1.86, 6.77, titles[i], 17, bold=True)
        _label(fig, x + 1.86, 6.40, names[i], 14.4, _WEIGHT)
        ax = _axes(fig, x, 2.44, 3.72, 3.72)
        image = _heat(ax, matrix, labels, digits=3, size=11, sources=sources)
        if i == 0:
            ax.set_ylabel("Query Position", labelpad=6, fontsize=13)
        ax.set_xlabel("Key / Value Source Position", fontsize=13, labelpad=6)
    _line(fig, .82, 1.28, 15.18, 1.28)
    _label(fig, .82, .76, "Attention Weight", 14, bold=True, align="left")
    _scale(fig, image, (3.08, .70, 4.22, .19))
    note = ("For repaired, the preferred sources are 3, 2 and 0." if heads else
            "The three examples imply no fixed order across layers.")
    _label(fig, 15.18, .74, note, 14, _NEUTRAL, align="right")
    return fig


def _comparison(data, lab):
    a, v, tokens = data["A"], data["V"], data["tokens"]
    a_new = lab["transfer_attention_weight"](a, 1, 2, 0, .1)
    v_new = lab["modify_value_feature"](v, 0, 0, 1.)
    fig = _page("The Attention Matrix Does Not Tell the Whole Story",
                "Rows are Queries. Columns are sources. The outline marks robot.")
    _label(fig, 10.60, 7.56, "Attention Weight", 12.5, bold=True)
    for x in (5.50, 10.50):
        _line(fig, x, .94, x, 6.96)
    columns = [
        ("Canonical baseline", "Original A and V", a, v),
        ("Attention Weight Intervention", "A changes, V stays fixed", a_new, v),
        ("Value Intervention", "A stays fixed, V changes", a, v_new),
    ]
    for index, (title, condition, weights, values) in enumerate(columns):
        center = 3 + index * 5
        _label(fig, center, 6.78, title, 15.6, bold=True)
        _label(fig, center, 6.44, condition, 13.4, (_NEUTRAL, _WEIGHT, _VALUE)[index], bold=True)
        ax = _axes(fig, center - 1.54, 4.45, 3.69, 1.71)
        image = _heat(ax, weights, tokens, digits=6, size=11.7, focus=1)
        features = ",   ".join(f"{x:.1f}" for x in values[0]).replace("-", "−")
        _label(fig, center, 3.74, rf"$\mathbf{{v}}_1$   [ {features} ]", 14.2, _VALUE, bold=(index == 2))

        z = lab["weighted_value_aggregation"](weights, values)[1]
        delta = z - data["Z"][1]
        _label(fig, center, 3.29, r"Output $\mathbf{z}_2$ by feature", 13.5, bold=True)
        ax = _axes(fig, center - 1.69, 1.74, 3.83, 1.33)
        ax.barh(np.arange(3), z, height=.48, color=_NEUTRAL if index == 0 else _VALUE)
        ax.set(xlim=(-.22, 1.20), ylim=(2.55, -.55))
        ax.set_xticks([0, .5, 1.])
        ax.set_yticks(range(3), labels=["1", "2", "3"])
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=_RULE, lw=.9)
        ax.axvline(0., color=_INK, lw=1.1)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=11.5, pad=4, colors=_INK)
        for k, value in enumerate(z):
            inside = value > .8
            ax.text(value-.035 if inside else max(0., value)+.035, k, f"{value:.8f}".replace("-", "−"),
                    ha="right" if inside else "left", va="center", color="white" if inside else _INK,
                    fontsize=11.7, weight="bold" if inside else "normal")
        _label(fig, center - 1.94, 1.11, r"$\Delta\mathbf{z}_2$", 15, bold=True)
        for i, change in enumerate(delta):
            color = _QUERY if change > 0 else _NEGATIVE if change < 0 else _NEUTRAL
            number = f"{change:+.8f}".rstrip("0").rstrip(".").replace("-", "−") if change else "0"
            _label(fig, center - .61 + i*1.18, 1.11, number, 13.2, color, bold=True)
    _scale(fig, image, (11.86, 7.53, 3.32, .16), size=10.5)
    _line(fig, .82, .79, 15.18, .79)
    _label(fig, 8, .40, "These interventions operate on internal numerical representations and do not establish final prediction causality.",
           13.5, _NEUTRAL)
    return fig


def make_figure(number, lab):
    """Render a numbered figure from a namespace of trusted notebook definitions."""
    font = "Inter" if any(f.name == "Inter" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
    with plt.rc_context({"font.family": font, "text.color": _INK, "axes.labelcolor": _INK,
                         "axes.facecolor": "white", "figure.autolayout": False,
                         "figure.constrained_layout.use": False}):
        if number == 1:
            return _matrix_comparison(lab["canonical"]())
        if number == 2:
            return _connectivity(lab["canonical"](), lab)
        if number in (3, 4):
            return _pattern_comparison(lab["patterns"](), heads=(number == 4))
        if number == 5:
            return _comparison(lab["canonical"](), lab)
        raise ValueError("Figure number must be 1 through 5")


def generate_figures(lab, output):
    """Write full 16 × 9 inch canvases without tight cropping."""
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"savefig.bbox": None}):
        for number, name in enumerate(FIGURE_NAMES, start=1):
            fig = make_figure(number, lab)
            try:
                fig.savefig(output / name, dpi=300, facecolor="white")
            finally:
                plt.close(fig)

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/lab05-visualizing-and-interpreting-self-attention.ipynb"
FIGURES = ROOT / "assets/figures/ch09"
REPORT = ROOT / "reports/lab05-intervention-results.json"


def load_lab():
    """Only execute definition cells from this project's own notebook."""
    book = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(book)
    lab = {}
    for cell in book.cells:
        if cell.cell_type == "code" and "lab-definition" in cell.metadata.get("tags", []):
            exec(compile(cell.source, f"{NOTEBOOK.name}:{cell.id}", "exec"), lab)
    return lab


def _plain(x):
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def build_results(lab):
    """Raise on any failed numerical check before producing an exportable result."""
    c = lab["canonical"]()
    A, V, Z = c["A"], c["V"], c["Z"]
    c.update(row_sums=A.sum(1), column_sums=A.sum(0))
    demo = lab["patterns"]()
    layers, heads = demo["layers"], demo["heads"]
    view = lab["edges"](A, 1, threshold=.3)
    checks = {}
    close = lab["close"]

    def check(key, actual, expected, tol=1e-12):
        close(actual, expected, tol)
        checks[key] = dict(max_abs_error=float(np.max(np.abs(np.asarray(actual) - expected))),
                           atol=tol, rtol=0)

    for key, expected in lab["references"]().items():
        check(key, c[key], expected, 1e-8 if key in ("A", "Z", "column_sums") else 1e-12)
    check("row_sums", c["row_sums"], np.ones(3))
    check("K_T", c["K_T"], c["K"].T)
    check("L", c["L"], c["S"]/np.sqrt(2.))
    check("aggregation", lab["weighted_contributions"](A, V).sum(1), Z)
    check("filtered_mass", [view["retained"], view["omitted"]], [.71908953, .28091047], 1e-8)
    if np.allclose(A, A.T) or view["indices"] != [0, 1]:
        raise AssertionError("Check attention direction and visible sources")
    for key, a in (("layers", layers), ("heads", heads), ("head_mean", demo["mean"])):
        check(key+"_rows", a.sum(-1), np.ones(a.shape[:-1]))
    rollout = lab["attention_rollout"](layers)
    t1, t2, t3 = (layers + np.eye(6)) / 2
    check("rollout", rollout, t3 @ t2 @ t1)
    check("rollout_rows", rollout.sum(-1), np.ones(6))
    entropy = np.stack([lab["attention_entropy"](h) for h in heads])
    normalized = np.stack([lab["normalized_attention_entropy"](h) for h in heads])
    check("normalized_entropy", normalized, entropy/np.log(6))
    undefined = lab["normalized_attention_entropy"]([[1., 0.]], [[True, False]])[0]
    if not np.isnan(undefined):
        raise AssertionError("Single-source entropy must be marked N/A")

    w, v, joint = (lab["analyze"](mode) for mode in "ABC")
    cf = lab["counterfactual"]()
    check("weight_row", w["A_new"][1], [.50004994, .31903959, .18091047], 1e-8)
    check("weight_Z", w["Z_new"][1], [.66285937, -.07144560, .28093044], 1e-8)
    check("weight_delta", w["delta_Z"], w["delta_A"] @ V)
    check("weight_fixed_V", w["V_new"], V)
    check("value_Z", v["Z_new"][1], [1.07290931, -.06144560, .34093044], 1e-8)
    check("value_delta", v["delta_Z"], A @ v["delta_V"])
    check("value_fixed_A", v["A_new"], A)
    pieces = lab["joint_terms"](joint)
    joint["decomposition"] = {**pieces, "sum": sum(pieces.values())}
    check("joint_delta", joint["delta_Z"], joint["decomposition"]["sum"])
    check("interaction", pieces["interaction"][1], [.1, 0., 0.])
    cf["delta"] = cf["delta_A"][0]
    cf["null_product"] = cf["V"].T @ cf["delta"]
    check("null_product", cf["null_product"], np.zeros(2))
    check("mass_change", cf["delta"].sum(), 0.)
    check("cf_output", cf["Z"], [[.8, .4]])
    check("cf_change", cf["delta_Z"], np.zeros((1, 2)))
    records = dict(weight_intervention=w, value_intervention=v, joint_intervention=joint,
                   counterfactual_distributions=cf)
    for name, record, tv in zip(records, records.values(), [.1, 0., .1, .6]):
        i = record["query_index"]
        check(name+"_TV", record["metrics"]["D_A"][i], tv)
        check(name+"_L2", record["metrics"]["D_Z"], np.linalg.norm(record["delta_Z"], axis=1))
        check(name+"_maximum", record["metrics"]["D_max"], np.abs(record["delta_Z"]).max(axis=1))
        record["selected_query"] = {k: record[k][i] for k in ("A", "A_new", "Z", "Z_new", "delta_Z")}
        record["selected_query"].update({k: values[i] for k, values in record["metrics"].items()})

    arrays = {**c, "layers": layers, "heads": heads, "head_mean": demo["mean"],
              "contributions": lab["weighted_contributions"](A,V), "rollout": rollout,
              "entropy": entropy, "delta_Z": joint["delta_Z"], "V_cf": cf["V"]}
    shapes = dict(X=(3,4), W_Q=(4,2), W_K=(4,2), W_V=(4,3), Q=(3,2), K=(3,2), K_T=(2,3),
                  V=(3,3), S=(3,3), L=(3,3), A=(3,3), Z=(3,3), layers=(3,6,6), heads=(3,6,6),
                  head_mean=(6,6), contributions=(3,3,3), rollout=(6,6), entropy=(3,6),
                  delta_Z=(3,3), V_cf=(3,2))
    shape_checks = {}
    for key, expected in shapes.items():
        actual = arrays[key].shape
        if actual != expected:
            raise AssertionError(f"{key}: {actual} != {expected}")
        shape_checks[key] = dict(actual=actual, expected=expected, passed=True)

    return _plain(dict(
        canonical_example=c,
        connectivity=dict(query_index=1, threshold=.3, retained_attention_mass=view["retained"],
                          omitted_attention_mass=view["omitted"], links=view["links"],
                          top_k_2=lab["edges"](A, 1, top_k=2),
                          convention="Zero-based [source, target, weight]. Display only."),
        layer_patterns=dict(tokens=demo["tokens"], labels=["local", "broad", "position-focused"],
                            synthetic=True, logits=demo["layer_logits"], weights=layers, rollout=rollout),
        head_patterns=dict(tokens=demo["tokens"], labels=["self", "previous", "first"],
                           synthetic=True, logits=demo["head_logits"], weights=heads),
        head_mean=demo["mean"],
        entropy_results=dict(max_weights=heads.max(-1), entropy_nats=entropy, normalized=normalized,
                             single_source_example=dict(weights=[1.,0.], valid_mask=[True,False],
                                                        normalized=None, reason="m=1, log(m)=0")),
        **records,
        intervention_metrics={k: r["metrics"] for k, r in records.items()},
        shape_checks=shape_checks,
        validation=dict(status="PASS", scope="Numerical and shape checks only", dtype="float64",
                        indices="zero-based", checks=checks, check_count=len(checks),
                        shape_count=len(shape_checks))))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=FIGURES, help="PNG directory")
    cli.add_argument("--results", type=Path, default=REPORT, help="Numerical JSON path")
    cli.add_argument("--results-only", action="store_true", help="Skip PNG generation")
    args = cli.parse_args()
    lab = load_lab()
    result = build_results(lab)
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if not args.results_only:
        generate_figures(lab, args.output)
        print(f"{len(FIGURE_NAMES)} PNGs in {args.output}")
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(payload + "\n", encoding="utf-8")
    report = result["validation"]
    print(f"PASS · {report['check_count']} numerical checks, {report['shape_count']} shapes · {args.results}")


if __name__ == "__main__":
    main()
