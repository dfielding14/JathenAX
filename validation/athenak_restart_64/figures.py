"""Render the diagnostic atlas from the tested arrays and numerical ledgers."""

import csv
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from .common import FIG, OUT, WORK, X, fields, snapshot, spectra
from .verify_forcing import MODES, raw_file, reference

INK, TEAL, RED, GOLD, PURPLE = "#19364B", "#007970", "#C54A30", "#B87A08", "#7253A0"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.edgecolor": "#aebfc7",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "figure.titlesize": 16,
        "figure.titleweight": "bold",
        "axes.formatter.use_mathtext": True,
        "lines.linewidth": 1.8,
        "savefig.dpi": 190,
        "pdf.fonttype": 42,
    }
)


def rows(name, **filters):
    with (OUT / (name + ".csv")).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in filters.items())]


def arr(rr, k):
    return np.array([float(r[k]) for r in rr])


def grid(ax):
    ax.grid(axis="y", color="#d9e3e7", linewidth=0.65)
    ax.set_axisbelow(True)
    ax.margins(x=0.025)


def save(fig, name, pdf):
    fig.savefig(FIG / (name + ".png"), bbox_inches="tight")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def spatial(pdf, n, keys):
    ic = n == 21
    V = snapshot()[0] if ic else np.load(WORK / f"jax{n}.npy")
    truth = np.load(WORK / f"dns{n}.npz")["U"]
    a, b = fields(V), fields(truth)
    fig, axes = plt.subplots(
        len(keys), 3, figsize=(9.4, 2.46 * len(keys) + 0.7), layout="constrained"
    )
    fig.suptitle(
        "Conservative filtering at the restart"
        if ic
        else "First matched forecast at t = 22.00000308"
    )
    names = ["Published 64²" if ic else "JathenAX 64²", "Filtered 4096² DNS", "Difference"]
    labels = dict(
        rho=r"$\rho$",
        mx=r"$m_x$",
        my=r"$m_y$",
        ux=r"$\tilde{u}_x$",
        uy=r"$\tilde{u}_y$",
        vorticity=r"$\omega$",
        divergence=r"$\nabla\cdot\tilde{u}$",
    )
    for i, k in enumerate(keys):
        center = 1 if k == "rho" else 0
        m = max(abs(a[k] - center).max(), abs(b[k] - center).max())
        delta = a[k] - b[k]
        for j, q in enumerate((a[k], b[k], delta)):
            ax = axes[i, j]
            mid = center if j < 2 else 0
            span = m if j < 2 else abs(delta).max()
            if not span:
                ax.text(0.5, 0.5, "Exactly equal", ha="center", va="center", transform=ax.transAxes)
                span = 1.0
            im = ax.imshow(
                q,
                extent=(-0.5, 0.5, -0.5, 0.5),
                origin="lower",
                cmap="RdBu_r",
                vmin=mid - span,
                vmax=mid + span,
                interpolation="nearest",
            )
            if j == 1 or (j == 2 and delta.any()):
                cb = fig.colorbar(im, ax=ax, fraction=0.047, pad=0.035, shrink=0.91)
                cb.ax.tick_params(labelsize=8)
                if ic and j == 2:
                    cb.formatter.set_powerlimits((0, 0))
                    cb.ax.yaxis.get_offset_text().set_fontsize(8)
            ax.set(xticks=[-0.5, 0, 0.5], yticks=[-0.5, 0, 0.5])
            ax.tick_params(labelbottom=i == len(keys) - 1, labelleft=j == 0, labelsize=9)
            if j == 0:
                ax.set_ylabel(labels[k] + "    y", fontsize=12)
            if i == len(keys) - 1:
                ax.set_xlabel("x")
            if i == 0:
                ax.set_title(names[j], loc="center", pad=11)
    save(fig, "coarsening" if ic else "forecast", pdf)


def driving(pdf):
    ref = reference()
    C = np.fromfile(ref / "coeff.bin").reshape(-1, len(MODES), 2, 2)
    raw = raw_file(ref / "raw_1.bin")
    # Use the actual restarted JAX table for both the shifted and reset panels.
    import jax.numpy as jnp

    from jathenax.forcing import render_force
    from jathenax.run import prepare_forcing

    from .verify_forcing import D

    t0 = snapshot()[1]
    B, basis = prepare_forcing(dict(D, tdriv_start=-t0), (X, X), 1.1, jnp.float64)
    correct, reset = [np.asarray(render_force(B[i], basis)) for i in (2800, 0)]
    fig = plt.figure(figsize=(11, 7.3), layout="constrained")
    fig.suptitle("Forcing phase and independent synchronization checks")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.1, 1])
    axes = top.subplots(1, 3, sharey=True)
    lim = max(abs(f[..., 0]).max() for f in (raw, correct, reset))
    for ax, f, name in zip(
        axes,
        (raw, correct, reset),
        ("AthenaK replay · 2800", "JathenAX restart · 2800", "Deliberate reset · 0"),
    ):
        im = ax.imshow(
            f[..., 0],
            extent=(-0.5, 0.5, -0.5, 0.5),
            origin="lower",
            cmap="RdBu_r",
            vmin=-lim,
            vmax=lim,
            interpolation="nearest",
        )
        ax.set(title=name, xlabel="x", xticks=[-0.5, 0, 0.5], yticks=[-0.5, 0, 0.5])
    axes[0].set_ylabel("y")
    top.colorbar(im, ax=axes, shrink=0.78, label=r"Raw $a_x$ before normalization")
    ax, other = bottom.subplots(1, 2)
    data = rows("athenak_raw")
    ax.plot(arr(data, "index"), arr(data, "rel_l2") * 1e15, color=TEAL, label="Raw acceleration")
    d = np.asarray(B)[2800 : len(C)] - C[2800:]
    err = np.linalg.norm(d.reshape(len(d), -1), axis=1) / np.linalg.norm(
        C[2800:].reshape(len(d), -1), axis=1
    )
    ax.plot(arr(data, "index"), err * 1e15, color=INK, label="Fourier coefficients")
    ax.set(
        title="Compiled source vs. JathenAX",
        xlabel="OU update index",
        ylabel=r"Relative $L_2$ error  ($\times 10^{-15}$)",
        ylim=(0, 1.8),
    )
    ax.legend(loc="lower left")
    for case, color, label, mark in (
        ("last_cycle", TEAL, "Last cycle", "o"),
        ("next_index", GOLD, "One update ahead", "^"),
        ("reset", RED, "Reset", "s"),
    ):
        data = rows("dns_history", case=case)
        other.semilogy(
            arr(data, "time"),
            arr(data, "relative_error"),
            color=color,
            marker=mark,
            label=label,
            ms=5,
            lw=1.3,
        )
    other.set(
        title="Historical DNS forcing diagnostic",
        xlabel="Snapshot time",
        ylabel="Relative error in enstrophy input",
        xticks=np.arange(21, 46, 3),
        ylim=(1e-13, 10),
    )
    other.legend(loc="center", fontsize=9)
    grid(ax)
    grid(other)
    save(fig, "forcing", pdf)


def evolution(pdf):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), layout="constrained", sharex=True)
    fig.suptitle("Unclosed 64² restart against the filtered DNS")
    a, b, c, d = axes.flat
    for key, label, col in (
        ("rho", "Density", INK),
        ("ux", "x velocity", TEAL),
        ("uy", "y velocity", GOLD),
        ("vorticity", "Vorticity", PURPLE),
        ("divergence", "Divergence", RED),
    ):
        r = rows("dns_comparison", kind="field", field=key, case="jax")
        for ax, q in ((a, "rel_l2"), (b, "corr")):
            ax.plot(arr(r, "elapsed"), arr(r, q), ".-", color=col, label=label, ms=5, lw=1.5)
    a.set(title="Field error", ylabel=r"Relative $L_2$ error")
    a.legend(ncol=2, fontsize=8.5, loc="upper left")
    b.set(title="Spatial agreement", ylabel="Pearson correlation", ylim=(-0.35, 1.08))
    for name, col, label in (("dns", INK, "Filtered DNS"), ("jax", TEAL, "JathenAX")):
        r = rows("evolution", case=name)
        for ax, q in ((c, "ke"), (d, "enstrophy")):
            ax.plot(arr(r, "elapsed"), arr(r, q), "o-", color=col, label=label, ms=3.2)
    c.set(title="Resolved kinetic energy", ylabel="Box mean", xlabel="Elapsed time")
    d.set(title="Enstrophy", ylabel=r"$\langle\omega^2\rangle/2$", xlabel="Elapsed time")
    c.legend(ncol=2, fontsize=9)
    for ax in axes.flat:
        grid(ax)
        ax.set_xticks(np.arange(0, 25, 4))
    save(fig, "evolution", pdf)


def power(pdf):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.4), layout="constrained")
    fig.suptitle("Spatial power in complete integer shells")
    a = spectra(snapshot()[0])
    b = spectra(np.load(WORK / "dns21.npz")["U"])
    for ax, key, name in zip(
        axes.flat,
        a.keys(),
        ("Density fluctuations", "Total velocity", "Solenoidal velocity", "Compressive velocity"),
    ):
        k = np.arange(1, 32)
        for series, label, color, ls, lw in (
            (a[key], "Published · 21", "#98A5B3", "-", 3.8),
            (b[key], "Rebuilt · 21", INK, "--", 1.2),
            (
                arr(rows("spectra", nominal=22, case="dns"), key),
                "Filtered DNS · 22",
                TEAL,
                "-",
                1.7,
            ),
            (arr(rows("spectra", nominal=22, case="jax"), key), "JathenAX · 22", RED, "-", 1.7),
        ):
            ax.loglog(k, series[k], label=label, color=color, ls=ls, lw=lw)
        ax.set(title=name, xlabel="Mode radius", ylabel="Shell power")
        ax.set_xticks([1, 2, 4, 8, 16, 31], ["1", "2", "4", "8", "16", "31"])
        grid(ax)
    axes[0, 0].legend(fontsize=8.5, loc="lower left")
    save(fig, "spectra", pdf)


def ledger(pdf):
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.1), layout="constrained")
    fig.suptitle("One time unit of forcing and restart diagnostics")
    a, b, c, d = axes.flat
    r = rows("steps", case="baseline")
    t = arr(r, "start") - float(r[0]["start"])
    a.plot(t, arr(r, "dt") * 1e3, color=INK)
    a.set(title="Adaptive timestep", ylabel=r"$\Delta t\; (\times 10^{-3})$")
    b.plot(t, arr(r, "scale"), color=TEAL, drawstyle="steps-post")
    b.set(title="Applied forcing scale", ylabel="Multiplier")
    c.plot(t, arr(r, "energy_error") * 1e19, color=INK, lw=0.9)
    c.set(title="Energy added minus target", ylabel=r"Energy error  ($\times 10^{-19}$)")
    for key, label, col in (("impulse_x", "x", TEAL), ("impulse_y", "y", RED)):
        d.plot(t, arr(r, key) * 1e19, color=col, label=label, lw=0.85)
    d.set(title="Mean momentum added per kick", ylabel=r"Impulse  ($\times 10^{-19}$)")
    d.legend(ncol=2, fontsize=9)
    info = json.loads((OUT / "restart.json").read_text())
    for ax in axes.flat:
        for tag in ("middle", "near"):
            ax.axvline(info[tag]["split_time"] - info["t0"], ls=":", lw=1.1, color=PURPLE)
        ax.set_xlabel("Elapsed time")
        grid(ax)
    save(fig, "budgets", pdf)


if __name__ == "__main__":
    assert len(rows("evolution", case="jax")) == 25
    with PdfPages(FIG / "diagnostics.pdf") as pdf:
        spatial(pdf, 21, ["rho", "mx", "my", "ux", "uy"])
        driving(pdf)
        ledger(pdf)
        spatial(pdf, 22, ["rho", "ux", "vorticity", "divergence"])
        power(pdf)
        evolution(pdf)
