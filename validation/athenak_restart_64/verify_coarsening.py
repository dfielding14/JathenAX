"""Independent binary 1.1 reader for this uniform 4096-square dataset only."""

import hashlib
import json
import struct
from configparser import ConfigParser

import numpy as np

from jathenax.input import read_input

from .common import (
    ATH,
    DATA,
    DECK,
    HERE,
    RUN,
    WORK,
    N,
    errors,
    fields,
    index,
    snapshot,
    spectra,
    summary,
    table,
    write,
)


def parse(s):
    c = ConfigParser(interpolation=None, inline_comment_prefixes=("#",))
    c.read_string(s.replace("<", "[").replace(">", "]"))
    return c


def read_native(row, config):
    path = DATA / row["native_path"]
    with path.open("rb") as f:
        header = [f.readline().decode().strip() for _ in range(9)]
        assert header[0].endswith("version=1.1") and header[7].split()[1:] == [
            "dens",
            "velx",
            "vely",
            "velz",
        ]
        values = [s.split("=")[-1] for s in header]
        t, cycle = float(values[2]), int(values[3])
        assert values[4:7] == ["8", "4", "4"] and t == float(row["actual_time"])
        deck = parse(f.read(int(values[8])).decode())
        for s in ("mesh", "meshblock", "hydro", "hydro_srcterms", "problem", "turb_driving"):
            assert dict(deck[s]) == dict(config[s]), (s, path)
        for key in ("integrator", "cfl_number"):
            assert deck["time"][key] == config["time"][key]
        assert not deck.getboolean("output2", "ghost_zones")
        # Use physical bounds for placement, with an independent logical-index check.
        data = np.empty((3, 4096, 4096), dtype=np.float64)
        seen = set()
        for _ in range(256):
            block = struct.unpack("<10i6d", f.read(88))
            assert block[:6] == (3, 258, 3, 258, 0, 0)
            x0, x1, y0, y1, z0, z1 = block[10:]
            i, j = int((x0 + 0.5) * 16), int((y0 + 0.5) * 16)
            assert 0 <= i < 16 and 0 <= j < 16 and (i, j) not in seen
            assert block[6:10] == (i, j, 0, 0)
            assert (x0, y0, x1 - x0, y1 - y0, z0, z1) == (
                i / 16 - 0.5,
                j / 16 - 0.5,
                1 / 16,
                1 / 16,
                -0.5,
                0.5,
            )
            seen.add((i, j))
            chunk = np.frombuffer(f.read(4 * 4 * 256**2), "<f4").reshape(4, 256, 256)
            assert np.all(chunk[3] == 0)
            data[:, j * 256 : (j + 1) * 256, i * 256 : (i + 1) * 256] = chunk[:3]
        assert not f.read(1) and np.isfinite(data).all() and data[0].min() > 0
    return data, cycle, deck.getint("output3", "file_number")


def box(q):
    # Two independent one-dimensional reductions, never reshape a fine field into tiles.
    a = np.add.reduceat(q, np.arange(0, 4096, N), axis=1)
    return np.add.reduceat(a, np.arange(0, 4096, N), axis=0) / N**2


def low_modes(q):
    """Exact discrete integrals against exp(+ik.x), for the DNS history test."""
    x = (np.arange(4096) + 0.5) / 4096 - 0.5
    phase = 2 * np.pi * np.outer(np.arange(-10, 11), x)
    basis = np.vstack([np.cos(phase), np.sin(phase)]) / 4096
    c = (basis @ q) @ basis.T
    return c[:21, :21] - c[21:, 21:] + 1j * (c[:21, 21:] + c[21:, :21])


def main():
    config = parse(ATH.read_text())
    defaults = read_input(None, "turbulence")
    example = read_input(HERE.parents[1] / "inputs/turbulence.toml")
    used = read_input(DECK)
    assert all(defaults[k] == example[k] for k in defaults if k != "output")
    for section in ("turb_driving", "hydro", "hydro_srcterms", "time"):
        for key, val in used[section].items():
            if key in ("nlim", "tlim", "smagorinsky_cs"):
                continue
            assert type(val)(config[section][key]) == val == defaults[section][key]
    assert used["hydro"]["smagorinsky_cs"] == 0
    launch = json.loads((DATA / "analysis/training100_launch.json").read_text())
    case = next(c for c in launch["cases"] if c["seed"] == 1618)
    assert hashlib.sha256(ATH.read_bytes()).hexdigest() == case["input_sha256"]
    write(
        "configuration.json",
        dict(
            root=str(DATA),
            inputs=case,
            defaults=defaults,
            experiment=used,
            original={k: dict(config[k]) for k in config.sections()},
            build=json.loads(
                next((DATA / "analysis/build_logs").glob("*provenance.json")).read_text()
            ),
        ),
    )
    history = np.loadtxt(DATA / "data" / RUN / (RUN + ".hydro.hst"))
    stats, diagnostics = [], []
    for n, row in index().items():
        (r, u, v), cycle, rst = read_native(row, config)
        published, t = snapshot(n)
        with np.load(DATA / row["coarse_64_path"]) as archive:
            meta = json.loads(archive["metadata_json"].item())
            assert cycle == meta["source_cycle"] and row["native_path"].endswith(
                meta["source"].split("/")[-1]
            )
            tau = archive["tau_trace"]
        U = np.stack([box(r), box(r * u), box(r * v)], axis=-1)
        fine_ke = box(r * (u * u + v * v)) / 2
        sgs = fine_ke - fields(U)["ke"]
        assert abs(sgs - tau / 2).max() < 1e-14
        fine = [r.mean(), (r * u).mean(), (r * v).mean(), fine_ke.mean()]
        assert np.max(abs(U - published)) < 5e-15
        a, b = fields(published), fields(U)
        for k in a:
            stats.append(dict(nominal=n, field=k, **errors(a[k], b[k])))
        for k, p in spectra(U).items():
            stats.append(dict(nominal=n, field="power_" + k, **errors(spectra(published)[k], p)))
        diagnostics.append(
            dict(
                nominal=n,
                time=t,
                cycle=cycle,
                rst_counter=rst,
                native=row["native_path"],
                coarse=row["coarse_64_path"],
                fine_mass=fine[0],
                fine_mx=fine[1],
                fine_my=fine[2],
                fine_ke=fine[3],
                sgs_mean=sgs.mean(),
                sgs_min=sgs.min(),
                sgs_max=sgs.max(),
                sgs_fraction=sgs.mean() / fine[3],
                **{"published_" + k: w for k, w in summary(published).items()},
                **{"rebuilt_" + k: w for k, w in summary(U).items()},
            )
        )
        if n == 21:
            mis = {
                "primitive_average": np.stack([box(u), box(v)], -1),
                "transpose": np.stack([a["ux"].T, a["uy"].T], -1),
                "swap": np.stack([a["uy"], a["ux"]], -1),
            }
            uv = np.stack([a["ux"], a["uy"]], -1)
            for axis in (0, 1):
                mis[f"offset_axis_{axis}"] = np.roll(uv, 1, axis)
            write("negative_coarsening.json", {k: errors(m, uv) for k, m in mis.items()})
        np.savez(WORK / f"dns{n}.npz", U=U, sgs=sgs)
        hit = history[history[:, 0] == t]
        if len(hit):
            proj = np.stack([low_modes(q) for q in (r, r * u, r * v, u, v)])
            np.savez(WORK / f"projection{n}.npz", moments=proj, history=hit[0])
        print(n, t, "maximum conserved error", abs(U - published).max(), flush=True)
    table("coarsening.csv", stats)
    table("snapshots.csv", diagnostics)


if __name__ == "__main__":
    main()
