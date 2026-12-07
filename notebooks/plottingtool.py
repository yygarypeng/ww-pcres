from pathlib import Path

import mplhep as hep
import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, PercentFormatter
from scipy.stats import sem, wasserstein_distance

hep.style.use(hep.style.ATLAS)
ATLAS_LABEL_TEXT = "Work-in-Progress"


def save_figure(fig, directory, filename):
    """Save a figure as a tightly cropped PDF and return its path."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    output_path = directory / Path(filename).with_suffix(".pdf").name
    fig.savefig(output_path, format="pdf", bbox_inches="tight")
    return output_path


def _rel_err_func(a, b):
    if np.isnan(a).any() or np.isnan(b).any():
        print("Warning: NaN values detected in input arrays.")
    if np.any(b == 0):
        print("Warning: Zero values detected in denominator array.")
    mask = ~np.isnan(a) & ~np.isnan(b) & (b != 0)
    return (a[mask] - b[mask]) / b[mask]


def _rmse(pred, truth):
    mask = np.isfinite(pred) & np.isfinite(truth)
    if np.sum(mask) != len(pred):
        print(f"Warning: {len(pred) - np.sum(mask)} invalid entries found")
    pred = pred[mask]
    truth = truth[mask]
    return np.sqrt(np.mean((pred - truth) ** 2))


def _fmt_metric(value, threshold=1e-2):
    """Fixed-point for typical magnitudes, scientific notation once that would round to 0.00."""
    if value == 0 or abs(value) >= threshold:
        return f"{value:.2f}"
    return f"{value:.2e}"


def _emd_title(pred, truth):
    pred, truth = np.asarray(pred), np.asarray(truth)
    pred, truth = pred[np.isfinite(pred)], truth[np.isfinite(truth)]
    if pred.size == 0 or truth.size == 0:
        return "(EMD = n/a)"
    return f"(EMD = {_fmt_metric(wasserstein_distance(pred, truth))})"


def _hist2d_kwargs(bins_edges, vmax, log):
    kwargs = {"bins": [bins_edges, bins_edges], "cmap": "viridis"}
    if log:
        kwargs["norm"] = LogNorm(vmin=1, vmax=vmax)
    else:
        kwargs.update(vmin=1, vmax=vmax)
    return kwargs


def _apply_atlas_label(ax):
    hep.atlas.label(ATLAS_LABEL_TEXT, data=True, loc=2, rlabel="", ax=ax)


def _add_atlas_header(ax, xy, xycoords, fontsize=12, **kwargs):
    """One-line ATLAS label for multi-panel figures, left-aligned at xy."""
    exp = ax.annotate(
        "ATLAS",
        xy,
        xycoords=xycoords,
        fontsize=1.3 * fontsize,
        fontweight="bold",
        fontstyle="italic",
        annotation_clip=False,
        **kwargs,
    )
    ax.annotate(
        ATLAS_LABEL_TEXT,
        (1, 0),
        xycoords=exp,
        xytext=(0.3 * fontsize, 0),
        textcoords="offset points",
        fontsize=fontsize,
        va="bottom",
        annotation_clip=False,
    )


def _add_atlas_header_above_title(ax, offset=8):
    """ATLAS header just above the axes title, left-aligned with the axes."""
    _add_atlas_header(
        ax, (0, 1), (ax, ax.title), xytext=(0, offset), textcoords="offset points", va="bottom"
    )


def _set_square_ticks(ax, bins_edges):
    ax.tick_params(axis="both", which="major", pad=10)
    ticks = np.linspace(bins_edges[0], bins_edges[-1], 5)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.set_aspect("equal", adjustable="box")


def _plot_hist_ratio(
    ax,
    pred_counts,
    truth_counts,
    bin_edges,
    *,
    ratio_ylim=(0.5, 1.5),
    ratio_text="Pred/True",
    show_ylabel=True,
):
    pred_counts = np.asarray(pred_counts, dtype=float)
    truth_counts = np.asarray(truth_counts, dtype=float)
    bin_edges = np.asarray(bin_edges)
    bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])

    valid = (pred_counts > 0) & (truth_counts > 0)
    ratio = np.full_like(pred_counts, np.nan, dtype=float)
    ratio_err = np.full_like(pred_counts, np.nan, dtype=float)
    ratio[valid] = pred_counts[valid] / truth_counts[valid]
    ratio_err[valid] = ratio[valid] * np.sqrt(1.0 / pred_counts[valid] + 1.0 / truth_counts[valid])

    truth_rel_err = np.full_like(truth_counts, np.nan, dtype=float)
    truth_mask = truth_counts > 0
    truth_rel_err[truth_mask] = 1.0 / np.sqrt(truth_counts[truth_mask])
    band_low = 1.0 - truth_rel_err
    band_high = 1.0 + truth_rel_err
    ax.fill_between(
        np.repeat(bin_edges, 2)[1:-1],
        np.repeat(band_low, 2),
        np.repeat(band_high, 2),
        color="gray",
        alpha=0.25,
        linewidth=0,
    )

    y_min, y_max = ratio_ylim
    span = y_max - y_min
    in_view = valid & (ratio >= y_min) & (ratio <= y_max)
    overflow_high = valid & (ratio > y_max)
    overflow_low = valid & (ratio < y_min)

    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1.3)
    errorbar = ax.errorbar(
        bin_centers[in_view],
        ratio[in_view],
        yerr=ratio_err[in_view],
        fmt="o",
        color="black",
        markersize=3,
        linewidth=1,
        capsize=0,
        label=ratio_text,
    )
    errorbar.lines[0].set_label(ratio_text)

    # Arrows at the frame edge mark ratios outside the view.
    for overflow, edge, start in (
        (overflow_high, y_max, y_max - 0.15 * span),
        (overflow_low, y_min, y_min + 0.15 * span),
    ):
        for x in bin_centers[overflow]:
            ax.annotate(
                "",
                xy=(x, edge),
                xytext=(x, start),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=0.5),
                clip_on=False,
            )

    ax.set_ylabel(ratio_text if show_ylabel else "")
    ax.set_ylim(*ratio_ylim)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.tick_params(axis="both", which="major", pad=10)


def _prepare_angular_data(observable):
    pred = np.asarray(observable["pred"]) / np.pi
    truth = np.asarray(observable["truth"]) / np.pi
    if pred.shape != truth.shape:
        raise ValueError(
            f"{observable['label']}: prediction shape {pred.shape} "
            f"does not match truth shape {truth.shape}"
        )

    finite = np.isfinite(pred) & np.isfinite(truth)
    if not finite.any():
        raise ValueError(f"{observable['label']}: no finite prediction/truth pairs")
    return pred[finite], truth[finite]


def _prepare_angular_observables(observables):
    if len(observables) != 4:
        raise ValueError("angular grid plotting requires exactly four observables")
    return [_prepare_angular_data(observable) for observable in observables]


def plot_angular_1d_grid(observables, share_axes=False, pred_label="Pred", truth_label="True"):
    prepared_data = _prepare_angular_observables(observables)
    fig = plt.figure(figsize=(10, 10))
    outer_grid = fig.add_gridspec(
        2,
        2,
        left=0.1,
        right=0.96,
        bottom=0.08,
        top=0.86,
        wspace=0.22,
        hspace=0.32,
    )
    hist_axes = np.empty((2, 2), dtype=object)
    ratio_axes = np.empty((2, 2), dtype=object)

    first_hist_ax = None
    for index, (observable, (pred, truth)) in enumerate(zip(observables, prepared_data)):
        row, column = divmod(index, 2)
        panel_grid = outer_grid[row, column].subgridspec(2, 1, height_ratios=(3.5, 1), hspace=0.02)
        shared_hist_ax = first_hist_ax if share_axes else None
        ax = fig.add_subplot(panel_grid[0], sharex=shared_hist_ax, sharey=shared_hist_ax)
        if first_hist_ax is None:
            first_hist_ax = ax
        rax = fig.add_subplot(panel_grid[1], sharex=ax)
        hist_axes[row, column] = ax
        ratio_axes[row, column] = rax

        bins = observable["bins"]
        pred_counts, _ = np.histogram(pred, bins=bins)
        truth_counts, _ = np.histogram(truth, bins=bins)
        ax.hist(pred, bins=bins, linewidth=2, color="red", histtype="step", label=pred_label)
        ax.hist(truth, bins=bins, linewidth=2, color="blue", histtype="step", label=truth_label)
        ax.set_xlim(bins[0], bins[-1])
        ax.set_title(_emd_title(pred, truth), fontsize=14, pad=7)
        ax.set_ylabel("Events" if column == 0 else "", fontsize=12)
        ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
        ax.tick_params(axis="y", labelsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.25)
        if share_axes:
            ax.label_outer()

        _plot_hist_ratio(
            rax,
            pred_counts,
            truth_counts,
            bins,
            ratio_text=f"{pred_label}/{truth_label}",
            show_ylabel=column == 0,
        )
        if column == 0:
            rax.yaxis.label.set_fontsize(12)
        rax.tick_params(axis="both", labelsize=10)

    handles, labels = hist_axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.95),
        frameon=False,
        fontsize=12,
        ncols=2,
    )
    # Bottom-aligned with the legend text, left-aligned with the panels.
    _add_atlas_header(hist_axes[0, 0], (0.1, 0.909), "figure fraction", va="bottom")
    fig.supxlabel(r"Observable [rad/$\pi$]", fontsize=12)
    plt.show()
    return fig, (hist_axes, ratio_axes)


def plot_angular_2d_grid(
    observables,
    shared_colorbar=False,
    share_axes=False,
    pred_label="Pred",
    truth_label="True",
):
    prepared_data = _prepare_angular_observables(observables)
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(8, 8.5) if shared_colorbar else (8, 9.7),
        sharex=share_axes,
        sharey=share_axes,
        constrained_layout=True,
    )
    shared_mappable = None
    for ax, observable, (pred, truth) in zip(axes.flat, observables, prepared_data):
        bins = observable["bins"]
        rmse = _rmse(pred, truth)
        image = ax.hist2d(
            pred, truth, **_hist2d_kwargs(bins, observable["vmax"], observable["log"])
        )[3]
        ax.plot(
            [bins[0], bins[-1]],
            [bins[0], bins[-1]],
            color="gainsboro",
            linestyle="--",
            linewidth=1.3,
        )
        ax.set_xlim(bins[0], bins[-1])
        ax.set_ylim(bins[0], bins[-1])
        ax.set_title(f"{observable['label']}  (RMSE = {_fmt_metric(rmse)})", fontsize=13, pad=7)
        ax.tick_params(axis="both", labelsize=10)
        ax.set_aspect("equal", adjustable="box")
        if share_axes:
            ax.label_outer()

        if shared_colorbar:
            shared_mappable = image
        else:
            colorbar = fig.colorbar(image, ax=ax, label="Events", location="bottom", pad=0.02)
            colorbar.ax.tick_params(labelsize=10)
            colorbar.set_label("Events", fontsize=11)

    _add_atlas_header_above_title(axes[0, 0], offset=6)
    fig.supxlabel(rf"{pred_label} [rad/$\pi$]", fontsize=12)
    fig.supylabel(rf"{truth_label} [rad/$\pi$]", fontsize=12)
    if shared_colorbar:
        colorbar = fig.colorbar(
            shared_mappable,
            ax=axes.ravel().tolist(),
            label="Events",
            location="bottom",
            shrink=0.88,
            pad=0.02,
        )
        colorbar.ax.tick_params(labelsize=10)
        colorbar.set_label("Events", fontsize=11)
    plt.show()
    return fig, axes


def plot_1d_hist(
    pred,
    truth,
    name,
    bins_edges=np.linspace(-200, 200, 51),
    unit="GeV",
    pred_label="Pred",
    truth_label="True",
):
    fig, (ax, rax) = plt.subplots(
        2,
        1,
        figsize=(7, 7),
        sharex=True,
        gridspec_kw={"height_ratios": [3.5, 1.0], "hspace": 0.1},
    )

    pred_counts, _ = np.histogram(pred, bins=bins_edges)
    truth_counts, _ = np.histogram(truth, bins=bins_edges)

    ax.hist(pred, bins=bins_edges, linewidth=2, color="red", histtype="step", label=pred_label)
    ax.hist(truth, bins=bins_edges, linewidth=2, color="blue", histtype="step", label=truth_label)
    ax.legend(frameon=False, loc="upper right")
    ax.set_ylabel("Events", loc="top")
    ax.set_title(_emd_title(pred, truth), loc="right")

    _apply_atlas_label(ax)
    ax.set_ylim(0, 1.15 * max(pred_counts.max(), truth_counts.max(), 1))
    ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax.tick_params(axis="y", which="major", pad=12)

    _plot_hist_ratio(
        rax, pred_counts, truth_counts, bins_edges, ratio_text=f"{pred_label}/{truth_label}"
    )
    rax.set_xlabel(f"{name} [{unit}]", loc="right")

    plt.show()
    return fig


def plot_2d_hist(
    pred,
    truth,
    name,
    bins_edges=np.linspace(-200, 200, 51),
    log=False,
    unit="GeV",
    vmax=1e2,
    pred_label="Pred",
    truth_label="True",
):
    within_20_percent = np.abs(_rel_err_func(pred, truth)) <= 0.2
    fig, ax = plt.subplots()
    ax.hist2d(pred, truth, **_hist2d_kwargs(bins_edges, vmax, log))
    ax.plot(bins_edges, bins_edges, color="gainsboro", linestyle="--")

    ax.set_xlabel(f"{pred_label} [{unit}]")
    ax.set_ylabel(f"{truth_label} [{unit}]")
    ax.set_title(f"{name} (RMSE: {_fmt_metric(_rmse(pred, truth))})", loc="right")
    print(f"Rel err < 20%: {100 * np.sum(within_20_percent) / len(truth):.2f} %")

    _apply_atlas_label(ax)
    _set_square_ticks(ax, bins_edges)
    low, high = bins_edges[0], bins_edges[-1]
    ax.set_xlim(low, high + 0.02 * (high - low))
    ax.set_ylim(low, high)

    fig.colorbar(ax.collections[0], ax=ax, label="Events")
    plt.show()
    return fig


def plot_pair(
    pred,
    truth,
    name,
    bins_edges,
    unit="GeV",
    log=True,
    vmax=2e3,
    pred_label="Pred",
    truth_label="True",
):
    """The 1D comparison plus the 2D pred-vs-truth correlation, for one observable."""
    fig_1d = plot_1d_hist(
        pred,
        truth,
        name,
        bins_edges=bins_edges,
        unit=unit,
        pred_label=pred_label,
        truth_label=truth_label,
    )
    fig_2d = plot_2d_hist(
        pred,
        truth,
        name,
        bins_edges=bins_edges,
        log=log,
        unit=unit,
        vmax=vmax,
        pred_label=pred_label,
        truth_label=truth_label,
    )
    return fig_1d, fig_2d


def plot_spin_density_matrices(truth, reco=None):
    """Plot real and imaginary parts of truth and optional reconstruction on one scale."""
    matrices = np.asarray([truth] if reco is None else [truth, reco])
    if matrices.shape != (len(matrices), 9, 9) or not np.isfinite(matrices).all():
        raise ValueError("Expected finite (9, 9) spin density matrices.")

    projections = ("+", "0", "-")
    states = [rf"$|{pos}{neg}\rangle$" for pos in projections for neg in projections]
    ticks = np.arange(9)
    limit = max(np.abs(matrices.real).max(), np.abs(matrices.imag).max()) or 1.0
    norm = Normalize(vmin=-limit, vmax=limit)
    figures = []
    for values, label in zip(
        (matrices.real, matrices.imag), (r"$\mathrm{Re}\,\rho$", r"$\mathrm{Im}\,\rho$")
    ):
        width = 6 if reco is None else 10
        fig, grid = plt.subplots(
            1, len(matrices), figsize=(width, 5), sharey=True, layout="constrained", squeeze=False
        )
        axes = grid[0]
        for ax, matrix, title in zip(axes, values, (r"Truth $W$ bosons", "PCRes reconstruction")):
            image = ax.imshow(matrix, origin="upper", cmap="RdBu_r", norm=norm)
            ax.set_title(title)
            ax.set_xticks(ticks, states)
            ax.set_yticks(ticks, states)
            ax.tick_params(which="both", length=0, labelsize=11)
        fig.colorbar(image, ax=axes, label=label, shrink=0.86)
        fig.supxlabel("Column spin state")
        fig.supylabel("Row spin state")
        figures.append(fig)
    return tuple(figures)


# 4D lepton angles (theta+, phi+, theta-, phi-) binned as on slides 12/14, flattened as note Eq. K.185.
ANGULAR_4D_SHAPE = (2, 4, 2, 4)  # cos theta split at 0, phi in steps of pi/2
ANGULAR_4D_BINS = int(np.prod(ANGULAR_4D_SHAPE))
_COS_BINS = ("[-1, 0]", "[0, 1]")
_UNROLLED_LABEL = (
    r"$\cos\theta^\ast_{\ell^+}\otimes\phi^\ast_{\ell^+}"
    r"\otimes\cos\theta^\ast_{\ell^-}\otimes\phi^\ast_{\ell^-}$ bin"
)


def angular_4d_bins(angles):
    """Flattened 4D bin of each (theta+, phi+, theta-, phi-) row; cos theta+ slowest, phi- fastest."""
    angles = np.asarray(angles, dtype=float)
    if angles.ndim != 2 or angles.shape[1] != 4 or not np.isfinite(angles).all():
        raise ValueError("Expected finite (events, 4) rows of (theta+, phi+, theta-, phi-).")
    cos_bin = (np.cos(angles[:, ::2]) >= 0).astype(int)
    phi_bin = np.clip((angles[:, 1::2] + np.pi) // (np.pi / 2), 0, 3).astype(int)
    return np.ravel_multi_index(
        (cos_bin[:, 0], phi_bin[:, 0], cos_bin[:, 1], phi_bin[:, 1]), ANGULAR_4D_SHAPE
    )


def _angular_4d_counts(bins):
    return np.bincount(bins, minlength=ANGULAR_4D_BINS).astype(float)


def _angular_4d_grid(counts):
    """Slide-14 layout: columns run over cos theta+ then phi+, rows over cos theta- then phi-."""
    return np.asarray(counts).reshape(8, 8).T


def _mark_unrolled_edges(ax, color, directions="x"):
    """Dotted lines at the phi+ edges (every 8 bins), a solid one at the cos theta+ edge."""
    for edge in range(8, ANGULAR_4D_BINS, 8):
        major = edge == ANGULAR_4D_BINS // 2
        style = {"color": color, "linewidth": 1.4 if major else 0.6, "ls": "-" if major else ":"}
        for direction in directions:
            (ax.axvline if direction == "x" else ax.axhline)(edge, zorder=0.5, **style)


def plot_angular_4d_unrolled(pred_bins, truth_bins, pred_label="Pred", truth_label="True"):
    """Slide-12 view: pred and truth in the 64 flattened bins, above their ratio."""
    edges = np.arange(ANGULAR_4D_BINS + 1)
    pred, truth = _angular_4d_counts(pred_bins), _angular_4d_counts(truth_bins)
    fig, (ax, rax) = plt.subplots(
        2,
        1,
        figsize=(12, 7),
        sharex=True,
        gridspec_kw={"height_ratios": [3.5, 1.0], "hspace": 0.1},
    )
    ax.stairs(pred, edges, color="red", linewidth=2, label=pred_label)
    ax.stairs(truth, edges, color="blue", linewidth=2, label=truth_label)
    ax.set_ylim(0, 1.3 * max(pred.max(), truth.max(), 1))
    ax.set_ylabel("Events", loc="top")
    ax.legend(frameon=False, loc="upper right", ncol=2)
    ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    _apply_atlas_label(ax)
    halves = ax.secondary_xaxis("top")
    halves.set_xticks([16, 48], [rf"$\cos\theta^\ast_{{\ell^+}}\in{c}$" for c in _COS_BINS])
    halves.tick_params(which="both", length=0)

    _plot_hist_ratio(
        rax, pred, truth, edges, ratio_ylim=(0.7, 1.3), ratio_text=f"{pred_label}/{truth_label}"
    )
    for axis in (ax, rax):
        _mark_unrolled_edges(axis, "gray")
    rax.set_xlim(0, ANGULAR_4D_BINS)
    rax.set_xticks(edges[::8])
    rax.set_xticks(edges, minor=True)
    rax.set_xlabel(_UNROLLED_LABEL, loc="right")
    plt.show()
    return fig


def _annotated_grid(ax, values, cmap, norm, fmt):
    """One slide-14 panel: the colour map with each cell's value written on it."""
    image = ax.imshow(values, origin="lower", cmap=cmap, norm=norm)
    for (row, col), value in np.ndenumerate(values):
        if np.isfinite(value):
            red, green, blue, _ = image.cmap(norm(value))
            dark = 0.299 * red + 0.587 * green + 0.114 * blue < 0.5
            ax.text(
                col,
                row,
                fmt.format(value),
                ha="center",
                va="center",
                fontsize=9,
                color="white" if dark else "black",
            )
    ax.axhline(3.5, color="black", linewidth=2)
    ax.axvline(3.5, color="black", linewidth=2)
    ax.set_xticks([1.5, 5.5], _COS_BINS)
    ax.set_yticks([1.5, 5.5], _COS_BINS, rotation=90, va="center")
    ax.set_xticks(np.arange(-0.5, 8), minor=True)
    ax.set_yticks(np.arange(-0.5, 8), minor=True)
    ax.tick_params(which="major", length=0, labelsize=11)
    ax.tick_params(which="minor", length=4, top=False, right=False)
    return image


def plot_angular_4d_grids(pred_bins, truth_bins, pred_label="Pred", truth_label="True"):
    """Slide-14 view: truth and pred as 8x8 grids, then pred/truth per cell."""
    truth = _angular_4d_grid(_angular_4d_counts(truth_bins))
    pred = _angular_4d_grid(_angular_4d_counts(pred_bins))
    ratio = np.divide(pred, truth, out=np.full_like(truth, np.nan), where=truth > 0)
    # Counts share one scale; the ratio scale is symmetric about 1 and at least +-5%.
    count_norm = Normalize(vmin=0, vmax=max(truth.max(), pred.max(), 1))
    spread = np.nanmax(np.abs(ratio - 1), initial=0.05)
    panels = [
        (truth, truth_label, "Reds", count_norm, "{:.0f}"),
        (pred, pred_label, "Reds", count_norm, "{:.0f}"),
        (
            ratio,
            f"{pred_label} / {truth_label}",
            "RdBu_r",
            Normalize(1 - spread, 1 + spread),
            "{:.2f}",
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(19, 6.8), layout="constrained")
    images = []
    for ax, (values, title, cmap, norm, fmt) in zip(axes, panels):
        images.append(_annotated_grid(ax, values, cmap, norm, fmt))
        ax.set_title(title, fontsize=15)
    fig.colorbar(images[0], ax=axes[:2], label="Events", shrink=0.85)
    fig.colorbar(images[2], ax=axes[2], label="Ratio", shrink=0.85)
    _add_atlas_header_above_title(axes[0])
    for set_label, charge in ((fig.supxlabel, "+"), (fig.supylabel, "-")):
        set_label(
            rf"outer: $\cos\theta^\ast_{{\ell^{charge}}}\in[-1,1]$ | "
            rf"inner: $\phi^\ast_{{\ell^{charge}}}\in[-\pi,\pi]$",
            fontsize=14,
        )
    plt.show()
    return fig


def plot_angular_4d_migration(pred_bins, truth_bins, pred_label="Pred", truth_label="True"):
    """Binned response (note Eq. 6.22): where each truth bin's events land among the pred bins."""
    edges = np.arange(ANGULAR_4D_BINS + 1)
    migration = np.histogram2d(truth_bins, pred_bins, bins=[edges, edges])[0]
    migration /= np.maximum(migration.sum(axis=1, keepdims=True), 1)
    # Cells PCRes never fills stay white instead of taking the colour of a small fraction.
    migration = np.ma.masked_equal(migration, 0)

    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    image = ax.imshow(
        migration,
        origin="lower",
        cmap=colormaps["viridis"].with_extremes(bad="white"),
        vmin=0,
        extent=(0, ANGULAR_4D_BINS, 0, ANGULAR_4D_BINS),
    )
    _mark_unrolled_edges(ax, (1, 1, 1, 0.6), directions="xy")
    ax.set_xticks(edges[::8])
    ax.set_yticks(edges[::8])
    ax.tick_params(which="minor", bottom=False, top=False, left=False, right=False)
    ax.set_xlabel(f"{pred_label} bin", loc="right")
    ax.set_ylabel(f"{truth_label} bin", loc="top")
    same_bin = np.mean(np.asarray(pred_bins) == np.asarray(truth_bins))
    ax.set_title(f"(Same bin: {same_bin:.1%})", loc="right", fontsize=13)
    _add_atlas_header(ax, (0, 1.015), "axes fraction", va="bottom")
    fig.colorbar(image, ax=ax, label=f"Fraction of the {truth_label} bin")
    plt.show()
    return fig


# Per-angle resolution panels: label, azimuthal, axis in ANGULAR_4D_SHAPE (None: not a binning axis).
_RESOLUTION_PANELS = (
    (r"$\cos\theta^\ast_{\ell^+}$", False, 0),
    (r"$\cos\theta^\ast_{\ell^-}$", False, 2),
    (r"$\phi^\ast_{\ell^+}$", True, 1),
    (r"$\phi^\ast_{\ell^-}$", True, 3),
    (r"$\Delta\phi^\ast = \phi^\ast_{\ell^+} - \phi^\ast_{\ell^-}$", True, None),
)
_LO_LABELS = {"h_T1": r"$h_{T1}$", "h_T2": r"$h_{T2}$", "h_L2": r"$h_{L2}$"}


def _resolution_residuals(pred_angles, truth_angles):
    """Pred - truth for each panel; azimuthal differences wrapped to (-pi, pi], in units of pi."""
    observables = [
        np.column_stack([np.cos(a[:, 0]), np.cos(a[:, 2]), a[:, 1], a[:, 3], a[:, 1] - a[:, 3]])
        for a in (pred_angles, truth_angles)
    ]
    residuals = observables[0] - observables[1]
    azimuthal = np.array([panel[1] for panel in _RESOLUTION_PANELS])
    residuals[:, azimuthal] = ((residuals[:, azimuthal] + np.pi) % (2 * np.pi) - np.pi) / np.pi
    return residuals


def _half_width_68(values):
    low, high = np.quantile(values, [0.16, 0.84])
    return (high - low) / 2


def plot_angular_resolution(pred_angles, truth_angles, pred_label="Pred", seed=0):
    """Pred - truth per angle, against half an analysis bin and a no-information baseline."""
    pred, truth = np.asarray(pred_angles, dtype=float), np.asarray(truth_angles, dtype=float)
    # Each prediction paired with a random event's truth: the residual of a guess with no information.
    shuffled = truth[np.random.default_rng(seed).permutation(len(truth))]
    residuals = _resolution_residuals(pred, truth)
    baseline = _resolution_residuals(pred, shuffled)
    bins = [np.unravel_index(angular_4d_bins(a), ANGULAR_4D_SHAPE) for a in (pred, truth, shuffled)]
    weights = np.full(len(pred), 100 / len(pred))

    fig, axes = plt.subplots(1, len(_RESOLUTION_PANELS), figsize=(22, 5.2), layout="constrained")
    for column, (ax, (label, azimuthal, axis)) in enumerate(zip(axes, _RESOLUTION_PANELS)):
        # Half a bin: 1/N of the [-1, 1] cos range, or 1/N of pi for phi.
        half_bin = 1 / ANGULAR_4D_SHAPE[1 if azimuthal else 0]
        edges = np.linspace(-1, 1, 73) if azimuthal else np.linspace(-2, 2, 81)
        ax.axvspan(-half_bin, half_bin, color="0.88", label=r"$\pm\frac{1}{2}$ analysis bin")
        no_info = ax.hist(
            baseline[:, column],
            edges,
            weights=weights,
            histtype="step",
            color="black",
            ls="--",
            lw=1.5,
            label="No information",
        )[0]
        counts = ax.hist(
            residuals[:, column],
            edges,
            weights=weights,
            histtype="step",
            color="red",
            lw=2,
            label=pred_label,
        )[0]
        text = (
            rf"$\sigma_{{68}}$ = {_half_width_68(residuals[:, column]):.2f}"
            f"  (no info {_half_width_68(baseline[:, column]):.2f})"
        )
        if axis is not None:
            same, chance = (np.mean(bins[0][axis] == other[axis]) for other in bins[1:])
            text += f"\nSame bin: {same:.0%}  (no info {chance:.0%})"
        ax.text(0.04, 0.96, text, transform=ax.transAxes, va="top", fontsize=11)
        ax.set_ylim(0, 1.45 * max(counts.max(), no_info.max()))
        ax.set_xlim(edges[0], edges[-1])
        ax.set_title(label, fontsize=14)
        ax.set_xlabel(f"{pred_label} − True" + (r" [rad/$\pi$]" if azimuthal else ""), fontsize=12)
        ax.tick_params(labelsize=10)
    axes[0].set_ylabel("Events per bin [%]", fontsize=12)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside upper right",
        ncol=3,
        frameon=False,
        fontsize=12,
    )
    _add_atlas_header_above_title(axes[0])
    plt.show()
    return fig


def linear_response_slope(pred, truth):
    """Least-squares slope of pred against truth: 1 passes the truth on fully, 0 ignores it."""
    pred, truth = np.asarray(pred, dtype=float), np.asarray(truth, dtype=float)
    return np.cov(pred, truth)[0, 1] / np.var(truth, ddof=1)


def plot_spin_response(pred_terms, truth_terms, n_groups=20, pred_label="Pred", truth_label="True"):
    """Mean pred per-event term in equal-size groups of the truth term, with the straight-line slope."""
    fig, axes = plt.subplots(
        1,
        len(truth_terms),
        figsize=(6.2 * len(truth_terms), 5.6),
        layout="constrained",
        squeeze=False,
    )
    for ax, (name, truth) in zip(axes[0], truth_terms.items()):
        truth, pred = np.asarray(truth), np.asarray(pred_terms[name])
        groups = np.array_split(np.argsort(truth), n_groups)
        x = np.array([truth[group].mean() for group in groups])
        y = np.array([pred[group].mean() for group in groups])
        y_err = np.array([pred[group].std() / np.sqrt(len(group)) for group in groups])
        slope = linear_response_slope(pred, truth)

        span = np.array([x[0], x[-1]])
        ax.plot(span, span, color="gray", ls="--", label="Perfect (slope 1)")
        ax.axhline(pred.mean(), color="black", ls=":", label="No information (slope 0)")
        ax.plot(span, pred.mean() + slope * (span - truth.mean()), color="red", lw=1)
        ax.errorbar(x, y, yerr=y_err, fmt="o", color="red", ms=5, label=f"{pred_label}, group mean")
        ax.set_title(f"{_LO_LABELS.get(name, name)}  (slope {slope:.2f})", fontsize=14)
        ax.set_xlabel(f"{truth_label}: per-event term", fontsize=12)
        ax.tick_params(labelsize=10)
    axes[0, 0].set_ylabel(f"{pred_label}: mean per-event term", fontsize=12)
    axes[0, 0].legend(frameon=False, loc="upper left", fontsize=11)
    _add_atlas_header_above_title(axes[0, 0])
    plt.show()
    return fig


def plot_bij_means(pred_bij, true_bij, labels, bound=2.0):
    """<Bij> of pred and truth with their SEM, above the paired pred - truth difference."""
    pred_bij = [np.asarray(values) for values in pred_bij]
    true_bij = [np.asarray(values) for values in true_bij]
    x = np.arange(len(labels))

    fig, (ax, rax) = plt.subplots(
        2,
        1,
        figsize=(7, 7),
        sharex=True,
        gridspec_kw={"height_ratios": [3.5, 1.0], "hspace": 0.1},
    )

    ax.axhline(bound, color="gray", linestyle="--", linewidth=1.3)
    ax.annotate(
        rf"Local realism ($I_3 \leq {bound:g}$)",
        xy=(0.98, bound),
        xycoords=ax.get_yaxis_transform(),
        xytext=(0, -4),
        textcoords="offset points",
        ha="right",
        va="top",
        color="gray",
        fontsize=12,
    )
    edges = []
    for values, offset, color, marker, label in [
        (pred_bij, -0.1, "red", "o", "Pred"),
        (true_bij, 0.1, "blue", "s", "True"),
    ]:
        means = np.array([v.mean() for v in values])
        errors = np.array([sem(v) for v in values])
        ax.errorbar(
            x + offset,
            means,
            yerr=errors,
            fmt=marker,
            color=color,
            markersize=4,
            linewidth=1.5,
            capsize=4,
            label=label,
        )
        edges.extend([means - errors, means + errors])

    # Headroom above the points keeps the ATLAS label and legend clear of them.
    low, high = min(bound, np.min(edges)), np.max(edges)
    span = high - low
    ax.set_ylim(low - 0.2 * span, high + 0.5 * span)
    ax.set_ylabel(r"$\langle B_{ij} \rangle$", loc="top")
    # One row in the top corner, level with the ATLAS label and away from the points.
    ax.legend(frameon=False, loc="upper right", ncol=2)
    _apply_atlas_label(ax)

    # Pred and truth share events, so the difference carries the SEM of the per-event difference.
    diffs = [p - t for p, t in zip(pred_bij, true_bij)]
    diff_means = np.array([d.mean() for d in diffs])
    diff_errors = np.array([sem(d) for d in diffs])
    rax.axhline(0.0, color="gray", linestyle="--", linewidth=1.3)
    rax.errorbar(x, diff_means, yerr=diff_errors, fmt="o", color="black", markersize=6, capsize=3)
    limit = 1.3 * np.max(np.abs(diff_means) + diff_errors)
    rax.set_ylim(-limit, limit)
    rax.set_ylabel("Pred - True")

    rax.set_xticks(x, labels)
    rax.set_xlim(-0.5, len(labels) - 0.5)
    rax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)

    plt.show()
    return fig


LOSS_COMPONENTS = [
    ("w_fourvec", r"$W$ 4-vec L1"),
    ("fourvec_bias", r"$W$ 4-vec bias"),
    ("higgs_fourvec", r"$H$ 4-vec L1"),
    ("higgs_mass", r"$m_H$ L1"),
    ("alpha_mmd", r"$\alpha$ MMD"),
    ("w_mass_mmd", r"Joint $m_W$ MMD"),
    ("w_mass", r"$m_W$ L1"),
    ("angular_mmd", "Angular MMD"),
    ("dmet", r"$\Delta \mathrm{MET}$"),
]

DEFAULT_LOSS_WEIGHTS = {
    "w_fourvec": 1.0,
    "fourvec_bias": 0.0,
    "higgs_fourvec": 0.0,
    "higgs_mass": 0.0,
    "alpha_mmd": 0.0,
    "w_mass_mmd": 0.0,
    "w_mass": 0.0,
    "angular_mmd": 0.0,
    "dmet": 0.0,
}


def _metric_series(df, column):
    if "epoch" not in df.columns or column not in df.columns:
        return pd.Series(dtype=float, name=column)
    values = df.loc[df[column].notna() & df["epoch"].notna(), ["epoch", column]]
    values = values.drop_duplicates("epoch", keep="last").sort_values("epoch")
    return values.set_index("epoch")[column]


def _epoch_weights(df, name, epochs, initial_weight):
    result = pd.Series(float(initial_weight), index=epochs, dtype=float, name=name)
    logged = _metric_series(df, f"loss_weight/{name}")
    if logged.empty:
        return result
    combined_epochs = result.index.union(logged.index).sort_values()
    combined = logged.reindex(combined_epochs).ffill().fillna(float(initial_weight))
    return combined.reindex(epochs).rename(name)


def _prepare_loss_plot_data(df, cfg):
    if df.empty:
        raise ValueError("metrics.csv is empty")
    if "epoch" not in df.columns:
        raise ValueError("metrics.csv has no epoch column")

    totals = {
        "train": _metric_series(df, "loss"),
        "val": _metric_series(df, "val_loss"),
    }
    if totals["val"].empty:
        raise ValueError("metrics.csv has no populated val_loss")

    best_epoch = totals["val"].idxmin()
    params = cfg.get("parameters", {})
    configured_weights = {**DEFAULT_LOSS_WEIGHTS, **params.get("loss_weights", {})}
    raw = {"train": {}, "val": {}}
    weights = {}
    contributions = {"train": {}, "val": {}}
    unavailable = []

    for name, label in LOSS_COMPONENTS:
        train = _metric_series(df, f"{name}_loss")
        val = _metric_series(df, f"val_{name}_loss")
        if train.empty or val.empty:
            unavailable.append(label)
            continue
        raw["train"][name] = train
        raw["val"][name] = val
        component_epochs = (
            totals["train"]
            .index.union(totals["val"].index)
            .union(train.index)
            .union(val.index)
            .sort_values()
        )
        weights[name] = _epoch_weights(
            df,
            name,
            component_epochs,
            configured_weights.get(name, 0.0),
        )
        contributions["train"][name] = train * weights[name].reindex(train.index)
        contributions["val"][name] = val * weights[name].reindex(val.index)

    mismatches = []
    for stage in ("train", "val"):
        if not contributions[stage]:
            continue
        reconstructed = pd.concat(contributions[stage], axis=1).sum(axis=1, min_count=1)
        comparison = pd.concat(
            [reconstructed.rename("reconstructed"), totals[stage]], axis=1
        ).dropna()
        if not comparison.empty and not np.allclose(
            comparison["reconstructed"], comparison[totals[stage].name], rtol=1e-5, atol=1e-8
        ):
            mismatches.append(stage)

    return {
        "totals": totals,
        "best_epoch": best_epoch,
        "raw": raw,
        "weights": weights,
        "contributions": contributions,
        "unavailable": unavailable,
        "mismatches": mismatches,
    }


def _value_at(series, epoch):
    if epoch is None or epoch not in series.index:
        return None
    return float(series.loc[epoch])


def _fmt_value(value):
    return "n/a" if value is None else f"{value:.6g}"


def _top_right_visible_axis(axes):
    visible = [axis for axis in axes if axis.axison]
    return (
        max(visible, key=lambda axis: (axis.get_position().x0, axis.get_position().y1))
        if visible
        else axes[0]
    )


def _loss_panel_grid(panels, ncols=3):
    nrows = int(np.ceil(panels / ncols))
    figure, axes = plt.subplots(
        nrows, ncols, figsize=(14, 11 * nrows / 3), sharex=True, layout="constrained"
    )
    axes = axes.ravel()
    for axis in axes[panels:]:
        axis.set_axis_off()
    return figure, axes


def _label_lowest_visible_row(axes, ncols=3):
    # sharex labels only the bottom row, which is blank when panels do not fill it.
    for index, axis in enumerate(axes):
        below = index + ncols
        if axis.axison and (below >= len(axes) or not axes[below].axison):
            axis.xaxis.set_tick_params(labelbottom=True)


def plot_loss_curves(metrics_path, cfg):
    print(f"Using metrics file: {metrics_path}")
    if not metrics_path.exists():
        print(f"No metrics.csv found at {metrics_path}")
        return None
    try:
        data = _prepare_loss_plot_data(pd.read_csv(metrics_path), cfg)
    except (ValueError, pd.errors.EmptyDataError) as error:
        print(f"Cannot plot losses: {error}")
        return None

    best_epoch = data["best_epoch"]
    rows = [
        {
            "component": "total",
            "train": _fmt_value(_value_at(data["totals"]["train"], best_epoch)),
            "val": _fmt_value(_value_at(data["totals"]["val"], best_epoch)),
            "weighted_train": "",
            "weighted_val": "",
        }
    ]
    for name, label in LOSS_COMPONENTS:
        if name not in data["raw"]["val"]:
            continue
        rows.append(
            {
                "component": label,
                "train": _fmt_value(_value_at(data["raw"]["train"][name], best_epoch)),
                "val": _fmt_value(_value_at(data["raw"]["val"][name], best_epoch)),
                "weighted_train": _fmt_value(
                    _value_at(data["contributions"]["train"][name], best_epoch)
                ),
                "weighted_val": _fmt_value(
                    _value_at(data["contributions"]["val"][name], best_epoch)
                ),
            }
        )
    print(f"Best loss values at best epoch {best_epoch} (min val_loss):")
    print(pd.DataFrame(rows).to_string(index=False))
    # One panel per component; the raw figure adds the logged total after them.
    fig_raw, raw_axes = _loss_panel_grid(len(LOSS_COMPONENTS) + 1)
    fig_weighted, weighted_axes = _loss_panel_grid(len(LOSS_COMPONENTS))
    stages = (
        ("train", "Training", "tab:blue", "-"),
        ("val", "Validation", "tab:orange", "--"),
    )

    visible_raw_axes = []
    visible_weighted_axes = []
    for index, (name, label) in enumerate(LOSS_COMPONENTS):
        raw_axis = raw_axes[index]
        weighted_axis = weighted_axes[index]
        if name not in data["raw"]["train"]:
            raw_axis.set_axis_off()
            weighted_axis.set_axis_off()
            continue
        for stage, _, color, linestyle in stages:
            raw_series = data["raw"][stage][name]
            raw_axis.plot(
                raw_series.index,
                raw_series.values,
                color=color,
                linestyle=linestyle,
                linewidth=2.5,
                label=f"{name}:{stage}",
            )
            contribution = data["contributions"][stage][name]
            weighted_axis.plot(
                contribution.index,
                contribution.values,
                color=color,
                linestyle=linestyle,
                linewidth=2.5,
                label=f"{name}:{stage}",
            )
        raw_axis.set_title(label, loc="left")
        weighted_axis.set_title(label, loc="left")
        visible_raw_axes.append(raw_axis)
        visible_weighted_axes.append(weighted_axis)

    total_axis = raw_axes[len(LOSS_COMPONENTS)]
    for stage, _, color, linestyle in stages:
        total = data["totals"][stage]
        total_axis.plot(
            total.index,
            total.values,
            color=color,
            linestyle=linestyle,
            linewidth=2.5,
            label=f"total:{stage}",
        )
    total_axis.set_title("Logged Total", loc="left")
    visible_raw_axes.append(total_axis)
    _label_lowest_visible_row(raw_axes)
    _label_lowest_visible_row(weighted_axes)

    stage_handles = [
        Line2D([0], [0], color=color, linestyle=linestyle, linewidth=2.5, label=label)
        for _, label, color, linestyle in stages
    ]
    stage_handles.append(
        Line2D(
            [0], [0], color="0.35", linestyle=":", linewidth=1, label=f"Best epoch: {best_epoch:g}"
        )
    )
    raw_legend_axis = _top_right_visible_axis(raw_axes)
    weighted_legend_axis = _top_right_visible_axis(weighted_axes)

    for figure, axes, title, ylabel, legend_axis in (
        (fig_raw, visible_raw_axes, "Raw loss histories", "Loss", raw_legend_axis),
        (
            fig_weighted,
            visible_weighted_axes,
            "Weighted loss contributions",
            "Weighted loss",
            weighted_legend_axis,
        ),
    ):
        for axis in axes:
            axis.axvline(
                best_epoch,
                color="0.35",
                linestyle=":",
                linewidth=1,
                label="best_epoch",
            )
            axis.grid(axis="y", color="0.9", linewidth=0.7)
            axis.spines[["top", "right"]].set_visible(False)
        figure.get_layout_engine().set(rect=(0.0, 0.0, 1.0, 0.94))
        figure.suptitle(title, fontsize=16, fontweight="semibold", y=0.99)
        figure.supxlabel("Epoch")
        figure.supylabel(ylabel)
        legend_axis.legend(
            handles=stage_handles,
            frameon=False,
            loc="upper right",
            fontsize=9,
        )

    if data["unavailable"]:
        print("Unavailable train/validation pairs: " + ", ".join(data["unavailable"]))
    if data["mismatches"]:
        display_stages = ["validation" if stage == "val" else stage for stage in data["mismatches"]]
        print(
            "Warning: weighted contributions could not be reconstructed exactly for: "
            + ", ".join(display_stages)
            + ". Logger timing or aggregation may differ from epoch reconstruction."
        )

    plt.show()
    data["figures"] = [fig_raw, fig_weighted]
    return data


def _plot_grad_cos_heatmap(heatmap, x_col, ylabel, title):
    fig, ax = plt.subplots(figsize=(16, max(8, 0.35 * len(heatmap))))
    image = ax.imshow(
        heatmap, aspect="auto", cmap="coolwarm", vmin=-1, vmax=1, interpolation="nearest"
    )
    fig.colorbar(image, ax=ax, label="Gradient cosine")
    ax.set_yticks(range(len(heatmap.index)), heatmap.index)
    tick_positions = np.linspace(
        0, len(heatmap.columns) - 1, min(10, len(heatmap.columns)), dtype=int
    )
    ax.set_xticks(tick_positions, heatmap.columns[tick_positions])
    ax.set_xlabel(x_col.capitalize())
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    plt.show()
    return fig


def plot_gradient_cosine_heatmaps(df):
    grad_cols = sorted(col for col in df.columns if col.startswith("grad_cos/"))
    if not grad_cols:
        print(
            "No grad_cos columns found in metrics. Enable parameters.log_loss_gradient_cosines and rerun training."
        )
        return {}
    populated_counts = df[grad_cols].notna().sum()
    grad_cols = sorted(populated_counts[populated_counts > 0].index)
    if not grad_cols:
        print(
            f"Found {len(populated_counts)} grad_cos columns in metrics, but all values are empty."
        )
        return {}

    df_grad = df[df[grad_cols].notna().any(axis=1)].copy()
    x_col = "epoch" if "epoch" in df_grad.columns else "step"
    figures = {}
    counts = {}
    for kind, title in (("total", "Loss-vs-Total"), ("rest", "Loss-vs-Rest")):
        suffix = f"__{kind}"
        cols = [col for col in grad_cols if col.endswith(suffix)]
        counts[kind] = len(cols)
        heatmap = df_grad.set_index(x_col)[cols].ffill().T.dropna(how="all")
        if heatmap.empty:
            print(f"No populated loss-vs-{kind} grad_cos metrics found.")
            continue
        heatmap.index = [col.replace("grad_cos/", "").replace(suffix, "") for col in heatmap.index]
        figures[f"gradient_cosine_{kind}_history"] = _plot_grad_cos_heatmap(
            heatmap, x_col, "Loss", f"{title} Similarity Over Training"
        )

    print(
        f"Visualized {counts['total']} total and {counts['rest']} rest grad_cos metrics "
        f"across {len(df_grad)} logged rows."
    )
    return figures


def plot_gradient_norms(df):
    norm_cols = sorted(col for col in df.columns if col.startswith("grad_norm/"))
    if norm_cols:
        populated = df[norm_cols].notna().sum()
        norm_cols = sorted(populated[populated > 0].index)
    if not norm_cols:
        print(
            "No populated grad_norm columns found. "
            "Enable parameters.log_loss_gradient_cosines and rerun training."
        )
        return

    df_norm = df[df[norm_cols].notna().any(axis=1)]
    x_col = "epoch" if "epoch" in df_norm.columns else "step"
    norms = df_norm.set_index(x_col)[norm_cols].ffill()
    norms.columns = [col.replace("grad_norm/", "") for col in norms.columns]
    shares = norms.div(norms.sum(axis=1), axis=0)

    # Same colour per term in both panels; dash patterns keep lines apart without hue.
    palette = colormaps["tab10"].colors
    dashes = ("-", "--", "-.", ":")
    styles = {
        name: (palette[index % len(palette)], dashes[index % len(dashes)])
        for index, name in enumerate(norms.columns)
    }

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for name in norms.columns:
        color, dash = styles[name]
        axes[0].plot(
            norms.index,
            norms[name],
            label=name,
            color=color,
            linestyle=dash,
            linewidth=2,
        )
    axes[0].set_yscale("log")
    axes[0].set_xlabel(x_col.capitalize())
    axes[0].set_ylabel(r"$\|w\,\nabla_{\theta} L\|$")
    axes[0].set_title("Weighted gradient per loss")
    axes[0].grid(alpha=0.2, which="both")

    axes[1].stackplot(
        shares.index,
        *(shares[name] for name in shares.columns),
        labels=list(shares.columns),
        colors=[styles[name][0] for name in shares.columns],
    )
    if shares.index.min() < shares.index.max():
        axes[1].set_xlim(shares.index.min(), shares.index.max())
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_xlabel(x_col.capitalize())
    axes[1].set_ylabel("Share of total gradient")
    axes[1].set_title("Gradient budget")
    axes[1].yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    axes[1].grid(axis="y", alpha=0.2)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncols=min(4, len(labels)),
        fontsize=16,
        frameon=False,
        handlelength=3,
    )
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    plt.show()

    latest = shares.iloc[-1].sort_values(ascending=False)
    print(f"Gradient budget at {x_col} {shares.index[-1]}:")
    for name, share in latest.items():
        print(f"  {name:>15}: {100 * share:5.1f}%   |w*grad| = {norms.iloc[-1][name]:.6g}")
    return fig
