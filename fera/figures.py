"""Every figure in the README and the walkthrough notebook.

Conventions, kept identical across figures so they can be read together:
  * colour = policy family (fixed order, never reassigned), line style = grid
    (solid = a3fe's 20-window vanish grid, dashed = dense 39-window grid);
  * kcal/mol for energies, ns of simulation (both legs together) for budgets;
  * every function returns the matplotlib Figure and optionally saves it.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from . import diagnostics as dx
from . import evaluation as ev
from .estimators import trapezoid_weights

INK, MUTED, GRID, SURFACE = "#262624", "#6b6a63", "#e6e5df", "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
FAMILY_COLORS = dict(zip(["uniform", "a3fe rule", "Neyman", "SAMTI", "GP", "Thompson", "UCB", "UCB+drift"], SERIES))
GRID_STYLE = {"a3fe": "-", "dense": "--"}
LEG_COLORS = {"bound": SERIES[0], "free": SERIES[1]}
SYSTEM_TITLES = {"mdm2_pip2_5ns": "MDM2–Pip2 (charged ligand)", "t4l_benzene": "T4 lysozyme L99A–benzene"}


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.size": 9, "axes.titlesize": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2, "lines.markersize": 4,
        "legend.frameon": False, "legend.fontsize": 8})


style()


def _save(fig, path):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


def policy_line(label, spec):
    return dict(color=FAMILY_COLORS[spec["family"]], ls=GRID_STYLE[spec["grid"]])


# ---------------------------------------------------------------- 1. the thermodynamic cycle
def thermodynamic_cycle(path=None):
    """Schematic of the alchemical cycle used to compute dG_bind."""
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.set_xlim(0, 10); ax.set_ylim(0, 5); ax.axis("off")

    def box(x, y, text, w=2.6, h=0.9, color=INK):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.05,rounding_size=0.12",
                                    fc="white", ec=color, lw=1.4))
        ax.text(x, y, text, ha="center", va="center", fontsize=9)

    def arrow(a, b, text, color, side="left", dx=0.0, dy=0.0):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, lw=1.8, color=color))
        mx, my = (a[0] + b[0]) / 2 + dx, (a[1] + b[1]) / 2 + dy
        ax.text(mx, my, text, ha="right" if side == "left" else "left", va="center", fontsize=8.5, color=INK)

    box(1.7, 4.2, "ligand in water\n+ protein")
    box(8.3, 4.2, "ligand bound\nto protein")
    box(1.7, 0.8, "non-interacting ligand\n+ protein")
    box(8.3, 0.8, "non-interacting ligand,\nrestrained in the site")
    arrow((3.1, 4.2), (6.9, 4.2), "", INK)
    ax.text(5.0, 4.45, "ΔG_bind", ha="center", fontsize=10, color=INK)
    ax.text(5.0, 3.85, "what we want; too slow to simulate directly", ha="center", fontsize=8.5, color=MUTED)
    arrow((1.7, 3.7), (1.7, 1.3), "free leg\ndischarge → vanish\nΔG_free (simulated)  ", LEG_COLORS["free"], "left", dx=-0.15)
    arrow((8.3, 3.7), (8.3, 1.3), "  bound leg\n  restrain → discharge → vanish\n  ΔG_bound (simulated)", LEG_COLORS["bound"], "right", dx=0.15)
    arrow((6.9, 0.8), (3.1, 0.8), "", MUTED)
    ax.text(5.0, 1.1, "release restraint: analytical correction", ha="center", fontsize=8.5, color=INK)
    ax.text(5.0, 2.5, "ΔG_bind = ΔG_free − (ΔG_bound + ΔG_correction)", ha="center", fontsize=11, color=INK,
            bbox=dict(fc=SURFACE, ec=GRID, boxstyle="round,pad=0.4"))
    return _save(fig, path)


# ---------------------------------------------------------------- 2. what was recorded
def lambda_grids(s, path=None):
    """Every recorded window, per leg and stage; a3fe's default windows highlighted."""
    fig, ax = plt.subplots(figsize=(9, 2.8))
    rows = list(s.keys)
    for i, key in enumerate(rows):
        lam = s.lams[key]
        is_a3fe = np.isin(np.arange(len(lam)), s.a3fe[key])
        ax.scatter(lam[~is_a3fe], np.full((~is_a3fe).sum(), i), s=22, facecolor="white", edgecolor=LEG_COLORS[key[0]], lw=1.2,
                   label="extra (dense grid only)" if i == 0 else None, zorder=3)
        ax.scatter(lam[is_a3fe], np.full(is_a3fe.sum(), i), s=22, color=LEG_COLORS[key[0]],
                   label="a3fe default window" if i == 0 else None, zorder=3)
        ax.text(1.03, i, f"{len(lam)} windows ({is_a3fe.sum()} a3fe)", va="center", fontsize=8, color=MUTED)
    ax.set_yticks(range(len(rows)), [f"{leg} · {st}" for leg, st in rows])
    ax.set(xlabel="λ", xlim=(-0.03, 1.25), ylim=(-0.7, len(rows) - 0.3))
    ax.spines["left"].set_visible(False); ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.2), ncol=2)
    return _save(fig, path)


def landscape(systems, path=None):
    """Top: <dH/dlambda> across the vanish stage (band = replicate range). Bottom: w_k s_k, the
    weight x noise product that Neyman and a3fe allocate in proportion to."""
    fig, axes = plt.subplots(2, len(systems), figsize=(5.5 * len(systems), 6), sharex=True, squeeze=False)
    for col, (name, s) in enumerate(systems.items()):
        for leg in ("bound", "free"):
            key = (leg, "vanish")
            lam, g = s.lams[key], s.grad[key]
            rm = g.mean(axis=2)
            axes[0, col].plot(lam, rm.mean(axis=1), color=LEG_COLORS[leg], marker="o", label=f"{leg} leg")
            axes[0, col].fill_between(lam, rm.min(axis=1), rm.max(axis=1), color=LEG_COLORS[leg], alpha=0.15, lw=0)
            s_k = rm.std(axis=1, ddof=1) * np.sqrt(s.T[key] * s.dt_ns)
            axes[1, col].plot(lam, trapezoid_weights(lam) * s_k, color=LEG_COLORS[leg], marker="o", label=f"{leg} leg")
        axes[0, col].set(title=f"{SYSTEM_TITLES.get(name, name)}: vanish stage")
        axes[1, col].set(xlabel="λ")
        axes[0, col].legend()
    axes[0, 0].set_ylabel("⟨dH/dλ⟩ (kcal/mol)\nline = mean, band = replicate range")
    axes[1, 0].set_ylabel("w_k · s_k (kcal/mol · √ns)\nshare of the uncertainty")
    fig.tight_layout()
    return _save(fig, path)


# ---------------------------------------------------------------- 3. estimators
def overlaps(systems, path=None):
    """Adjacent-window MBAR overlap for every discharge/vanish stage; below ~0.03 MBAR is unreliable."""
    fig, axes = plt.subplots(1, len(systems), figsize=(5.5 * len(systems), 3.6), sharey=True, squeeze=False)
    keys = [("bound", "discharge"), ("bound", "vanish"), ("free", "discharge"), ("free", "vanish")]
    for ax, (name, s) in zip(axes[0], systems.items()):
        for i, key in enumerate(keys):
            o = dx.neighbour_overlaps(s, key)
            mid = (s.lams[key][:-1] + s.lams[key][1:]) / 2
            ax.plot(mid, o, color=SERIES[i], marker="o", ls="-" if key[1] == "vanish" else ":", label=f"{key[0]} {key[1]}")
        ax.axhline(0.03, color=MUTED, ls="--", lw=1)
        ax.text(0.01, 0.034, "0.03 rule of thumb", color=MUTED, fontsize=8)
        ax.set(yscale="log", xlabel="λ (midpoint of the window pair)", title=SYSTEM_TITLES.get(name, name))
    axes[0, 0].set_ylabel("overlap between neighbouring windows")
    axes[0, -1].legend(loc="lower right")
    fig.tight_layout()
    return _save(fig, path)


# ---------------------------------------------------------------- 4. drift and burn-in
def burn_in(systems, path=None, lengths=np.linspace(0.5, 5.0, 10), starts=np.arange(0.0, 4.6, 0.5), width=0.5):
    """Top: dG_bind from the first t ns of every tape (how a policy reading t ns per tape sees it).
    Bottom: dG_bind from equal 0.5 ns slices [t, t + 0.5) of every tape. Equal sample counts, so an
    outlying first slice means the system was still relaxing, not that the estimator is biased."""
    fig, axes = plt.subplots(2, len(systems), figsize=(5.5 * len(systems), 6.4), squeeze=False)
    out = {}
    for col, (name, s) in enumerate(systems.items()):
        per, pooled = dx.prefix_curve(s, lengths)
        per2, pooled2 = dx.slice_curve(s, starts, width)
        out[name] = dict(prefix=(per, pooled), slices=(per2, pooled2))
        mid = starts + width / 2
        for row, (x, p, pl, xl) in enumerate([(lengths, per, pooled, "t (ns): use the first t ns of every tape"),
                                               (mid, per2, pooled2, f"t (ns): centre of the {width:g} ns slice of every tape")]):
            ax = axes[row, col]
            for r in range(len(p)):
                ax.plot(x, p[r], color=MUTED, lw=1, alpha=0.8, label="one replicate" if r == 0 else None)
            ax.plot(x, pl, color=SERIES[0], marker="o", label="all 4 replicates")
            ax.set(xlabel=xl)
            ax.legend()
        axes[0, col].set_title(SYSTEM_TITLES.get(name, name))
    axes[0, 0].set_ylabel("ΔG_bind (kcal/mol)")
    axes[1, 0].set_ylabel("ΔG_bind (kcal/mol)\nfrom one 0.5 ns slice per tape")
    fig.tight_layout()
    _save(fig, path)
    return fig, out


# ---------------------------------------------------------------- 5. where policies spend time
def allocation(s, envs, specs, budget, path=None):
    """ns read per vanish window (all replicates) for each policy at one budget."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, leg in zip(axes, ("bound", "free")):
        key = (leg, "vanish")
        for lab, env in envs.items():
            ns = env.read_n[key].sum(axis=1) * s.dt_ns
            used = ns > 0
            ax.plot(s.lams[key][used], ns[used], marker="o", label=lab, **policy_line(lab, specs[lab]))
        ax.axhline(s.R * s.T[key] * s.dt_ns, color=MUTED, ls=":", lw=1)
        ax.set(title=f"{leg} leg, vanish stage", xlabel="λ")
    axes[0].set_ylabel(f"ns read per window (4 replicates)\nat {budget:.0f} ns total; dotted = all tape")
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="lower center", ncol=len(labs), bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return _save(fig, path)


# ---------------------------------------------------------------- 6. evaluation
def circular_vs_heldout(res, labels, path=None):
    """Why the in-sample metric misleads: it collapses to 0 as the budget approaches all the data."""
    cps = res["checkpoints"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
    for lab in labels:
        st = policy_line(lab, res["specs"][lab])
        axes[0].plot(cps, np.nanmedian(ev.circular_errors(res, lab), axis=0), marker="o", label=lab, **st)
        axes[1].plot(cps, np.sqrt(np.nanmean(ev.held_out_sq_errors(res, lab), axis=0)), marker="o", label=lab, **st)
    axes[1].axhline(np.sqrt(ev.reference_floor(res)), color=MUTED, ls=":", lw=1.2)
    axes[1].text(cps[0], np.sqrt(ev.reference_floor(res)) * 1.05, "floor: noise of a 1-replicate reference", color=MUTED, fontsize=8)
    axes[0].set(xscale="log", yscale="log", xlabel="budget (ns)", ylabel="|ΔG − ΔG_ref| (kcal/mol)",
                title="in-sample: reference built from the same tapes")
    axes[1].set(xscale="log", yscale="log", xlabel="budget (ns)", ylabel="RMS error vs held-out replicate (kcal/mol)",
                title="held-out: reference the policy never saw")
    axes[0].legend()
    fig.tight_layout()
    return _save(fig, path)


def held_out_curves(results, labels, grid="dense", path=None):
    """Held-out RMS error vs budget, one panel per system."""
    fig, axes = plt.subplots(1, len(results), figsize=(5.5 * len(results), 4), squeeze=False)
    for ax, (name, res) in zip(axes[0], results.items()):
        cps = res["checkpoints"]
        for lab in labels:
            rmse = np.sqrt(np.nanmean(ev.held_out_sq_errors(res, lab, grid), axis=0))
            ok = np.isfinite(rmse)
            ax.plot(cps[ok], rmse[ok], marker="o", label=lab, **policy_line(lab, res["specs"][lab]))
        floor = np.sqrt(ev.reference_floor(res, grid))
        ax.axhline(floor, color=MUTED, ls=":", lw=1.2)
        ax.text(cps[0], floor * 1.04, "noise floor of the held-out reference", color=MUTED, fontsize=8)
        ax.axvspan(*ev.WINDOW, color=GRID, alpha=0.35, lw=0)
        ax.set(xscale="log", yscale="log", xlabel="simulation budget (ns, both legs)", title=SYSTEM_TITLES.get(name, name))
    axes[0, 0].set_ylabel("RMS error vs held-out replicate (kcal/mol)\nmean over 4 folds")
    handles, labs = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return _save(fig, path)


def summary(results, labels, grid="dense", path=None):
    """Headline figure: held-out MSE over the budget window for every policy, per fold and mean."""
    fig, axes = plt.subplots(1, len(results), figsize=(5.5 * len(results), 0.32 * len(labels) + 1.6), squeeze=False)
    for ax, (name, res) in zip(axes[0], results.items()):
        rows = {r["label"]: r for r in ev.table(res, labels, grid)}
        order = sorted(labels, key=lambda l: rows[l]["mse"], reverse=True)
        for y, lab in enumerate(order):
            r, c = rows[lab], FAMILY_COLORS[res["specs"][lab]["family"]]
            ax.scatter(r["folds"], np.full(len(r["folds"]), y), s=14, color=c, alpha=0.45, lw=0)
            hollow = res["specs"][lab]["grid"] == "dense"
            ax.scatter([r["mse"]], [y], s=55, facecolor="white" if hollow else c, edgecolor=c, lw=1.6, zorder=3)
        floor = ev.reference_floor(res, grid)
        ax.axvline(floor, color=MUTED, ls=":", lw=1.2)
        ax.set_yticks(range(len(order)), order)
        ax.set(xscale="log", xlabel="held-out MSE (kcal²/mol²), budgets 100–700 ns", title=SYSTEM_TITLES.get(name, name))
        ax.grid(axis="y", visible=False)
    handles = [Line2D([], [], marker="o", ls="", color=INK, markersize=7, label="mean over folds (filled: a3fe grid, hollow: dense grid)"),
               Line2D([], [], marker="o", ls="", color=INK, alpha=0.45, markersize=4, label="one fold (held-out replicate)"),
               Line2D([], [], ls=":", color=MUTED, label="floor: noise of a 1-replicate reference")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return _save(fig, path)
