"""Portable source lookup, diagnostics and checks shared by the seed-1618 tests."""

import csv
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("SGS_ROOT", "/scratch/dbf233/SGS_SHARE/SGS_share_v1"))
DECK = HERE / "input.toml"
WORK = HERE / "work"
OUT = HERE / "results"
FIG = HERE / "figures"
for path in (WORK, OUT, FIG):
    path.mkdir(exist_ok=True)
RUN = "ppm4_train100_4096_seed1618_t45"
ATH = DATA / "inputs" / (RUN + ".athinput")
N = 64
DX = 1 / N
X = (np.arange(N) + 0.5) * DX - 0.5


def index():
    with (DATA / "native_index.csv").open() as f:
        rows = {int(r["nominal_time"]): r for r in csv.DictReader(f) if r["seed"] == "1618"}
    assert list(rows) == list(range(21, 46))
    return rows


def snapshot(n=21):
    row = index()[n]
    with np.load(DATA / row["coarse_64_path"], allow_pickle=False) as f:
        meta = json.loads(f["metadata_json"].item())
        assert meta["actual_time"] == float(row["actual_time"])
        assert meta["run"] == RUN and meta["seed"] == 1618 and meta["nominal_time"] == n
        assert meta["coarse_grid"] == N and meta["units"] == dict(cs=1, L=1, rho0=1, delta=DX)
        r, u, v = (f[k] for k in ("rhobar", "ux", "uy"))
        assert all(a.dtype == np.float64 and a.shape == (N, N) for a in (r, u, v))
        U = np.stack([r, r * u, r * v], axis=-1)
    return U, meta["actual_time"]


def write(name, obj):
    (OUT / name).write_text(
        json.dumps(obj, indent=2, allow_nan=False, default=lambda x: x.tolist()) + "\n"
    )


def table(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def errors(actual, ref):
    a, b = (np.asarray(x, dtype=float).ravel() for x in (actual, ref))
    diff = a - b
    x, y = a - a.mean(), b - b.mean()
    norm = np.linalg.norm
    return dict(
        max_abs=np.max(abs(diff)),
        rms=np.sqrt(np.mean(diff**2)),
        rel_l2=norm(diff) / norm(b) if norm(b) else None,
        corr=np.clip((x @ y) / (norm(x) * norm(y)), -1, 1) if norm(x) * norm(y) else None,
    )


def fields(U):
    r, mx, my = np.moveaxis(U, -1, 0)
    u, v = mx / r, my / r

    def diff(q, axis):
        return (np.roll(q, -1, axis) - np.roll(q, 1, axis)) / (2 * DX)

    return dict(
        rho=r,
        mx=mx,
        my=my,
        ux=u,
        uy=v,
        vorticity=diff(v, 1) - diff(u, 0),
        divergence=diff(u, 1) + diff(v, 0),
        ke=(mx * u + my * v) / 2,
    )


def summary(U):
    f = fields(U)
    return {k: f[k].mean() for k in ("rho", "mx", "my", "ke")} | dict(
        enstrophy=0.5 * np.mean(f["vorticity"] ** 2),
        mach=np.sqrt(2 * f["ke"].mean() / f["rho"].mean()),
    )


def spectra(U):
    """Unit-normalized shell sums. Use signed FFT wave numbers, including Nyquist."""
    f = fields(U)
    kx, ky = np.meshgrid(*([np.fft.fftfreq(N, d=DX)] * 2))
    k = np.hypot(kx, ky)
    shell = np.rint(k).astype(int).ravel()
    rho, u, v = [np.fft.fft2(f[a] - f[a].mean(), norm="forward") for a in ("rho", "ux", "uy")]
    den = np.where(k > 0, k, 1)
    vals = dict(
        density=abs(rho) ** 2,
        velocity=abs(u) ** 2 + abs(v) ** 2,
        solenoidal=abs(kx * v - ky * u) ** 2 / den**2,
        compressive=abs(kx * u + ky * v) ** 2 / den**2,
    )
    return {name: np.bincount(shell, weights=p.ravel()) for name, p in vals.items()}
