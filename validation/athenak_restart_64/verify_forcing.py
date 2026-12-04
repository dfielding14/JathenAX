"""Compare independent compiled AthenaK, two production JAX clocks and DNS history."""

import jax
import jax.numpy as jnp
import numpy as np

from jathenax.forcing import (
    cartesian_modes,
    normalize_force,
    ran_gaussian_st,
    ran_st,
    render_force,
    update_force,
)
from jathenax.input import read_input
from jathenax.run import prepare_forcing

from .common import DECK, WORK, N, X, errors, snapshot, table, write

D = read_input(DECK)["turb_driving"]
H = D["dt_update"]
MODES = cartesian_modes(D["nlow"], D["nhigh"], (-5, 5), (-5, 5))


def reference(case="reference"):
    return WORK / (WORK / (case + ".path")).read_text().strip()


def raw_file(f, nc=2):
    return np.fromfile(f).reshape(N, N, nc)


def audit_kick(U, raw, a, dt, after=None):
    r, m = U[..., :1], U[..., 1:]
    avg = lambda x: x.mean(axis=(0, 1))
    mu = avg(r * raw) / r.mean()
    z = raw - mu
    scale = (z * a).sum() / (z * z).sum()
    impulse = dt * r * a
    applied = impulse if after is None else after[..., 1:] - m
    energy = np.mean(np.sum(dt * m * a + 0.5 * dt**2 * r * a**2, axis=-1))
    measured = np.mean(np.sum(applied * (2 * m + applied) / (2 * r), axis=-1))
    return dict(
        mean_ax=mu[0],
        mean_ay=mu[1],
        scale=scale,
        dt=dt,
        raw_rms=np.sqrt(np.mean(np.sum(raw**2, axis=-1))),
        accel_rms=np.sqrt(np.mean(np.sum(a**2, axis=-1))),
        impulse_rms=np.sqrt(np.mean(np.sum(applied**2, axis=-1))),
        impulse_x=avg(applied)[0],
        impulse_y=avg(applied)[1],
        scale_residual=abs(a - scale * z).max(),
        impulse_residual=abs(applied - impulse).max(),
        delta_ke=measured,
        identity_ke=energy,
        power=measured / dt,
        power_error=measured / dt - D["dedt"],
        energy_error=measured - dt * D["dedt"],
    )


def fine_stats(P, amp, dt):
    """Evaluate fine-grid inner products in the finite Fourier support of the force."""
    kx, ky = MODES.T
    c = amp[:, :, 0] + 1j * amp[:, :, 1]
    rho = P[0, 10, 10].real
    mu = (P[0, ky + 10, kx + 10] @ c).real / rho
    work = (P[1:3, ky + 10, kx + 10].T * c).sum().real - P[1:3, 10, 10].real @ mu
    # <rho Re(F)^2> = Re <rho (F F + F F*)>/2, summed over the two directions.
    plus = P[0, ky[:, None] + ky + 10, kx[:, None] + kx + 10]
    minus = P[0, ky[:, None] - ky + 10, kx[:, None] - kx + 10]
    sq = 0.5 * np.real(np.sum(plus * (c @ c.T) + minus * (c @ c.conj().T))) - rho * (mu @ mu)
    # The history uses centered curl(curl u). Move the stencil to a plane wave.
    k = 4096 * np.sin(2 * np.pi * MODES / 4096)
    cross = k[:, 0] * c[:, 1] - k[:, 1] * c[:, 0]
    curlwork = np.real(
        np.sum(cross * (k[:, 0] * P[4, ky + 10, kx + 10] - k[:, 1] * P[3, ky + 10, kx + 10]))
    )
    scale = 2 * D["dedt"] / (work + np.sqrt(work**2 + 2 * dt * sq * D["dedt"]))
    return mu, work, curlwork, scale, sq


def history(coeff):
    rows = []
    for path in sorted(WORK.glob("projection*.npz")):
        with np.load(path) as z:
            P, h = z["moments"], z["history"]
        t, dt = h[:2]
        last = int((t - dt) / H)
        for label, i in (("last_cycle", last), ("next_index", last + 1), ("reset", 0)):
            mu, work, enst, scale, _ = fine_stats(P, coeff[i], dt)
            # The unknown multiplicative scale cancels in force-enst / force-KE.
            # The saved velocity is post-step, so mean removal uses a density proxy.
            predicted = h[14] * enst / work
            rows.append(
                dict(
                    time=t,
                    dt=dt,
                    case=label,
                    index=i,
                    force_ke=h[14],
                    force_enst=h[15],
                    pred_enst=predicted,
                    relative_error=abs(predicted / h[15] - 1),
                    implied_scale=h[14] / work,
                    proxy_mean_x=mu[0],
                    proxy_mean_y=mu[1],
                    proxy_scale=scale,
                )
            )
    table("dns_history.csv", rows)
    return rows


def main():
    assert jax.config.x64_enabled
    U, t0 = snapshot()
    ref = reference()
    modes = np.loadtxt(ref / "modes.txt", dtype=int)
    np.testing.assert_array_equal(modes, MODES)
    C = np.fromfile(ref / "coeff.bin").reshape(-1, len(modes), 2, 2)
    steps = np.loadtxt(ref / "steps.txt")
    assert steps[0, 1] == t0 and int(steps[0, 3]) == 2800
    np.testing.assert_array_equal(steps[:, 3], np.floor(steps[:, 1] / H))
    A, ba = prepare_forcing(D, (X, X), 45.0, jnp.float64)
    B, bb = prepare_forcing(dict(D, tdriv_start=-t0), (X, X), 45.0 - t0, jnp.float64)
    a, b = np.asarray(A), np.asarray(B)
    assert np.array_equal(a, b)
    info = dict(
        modes=len(modes),
        draws_per_update=4 * len(modes),
        updates=len(C),
        f=np.exp(-H / D["tcorr"]),
        g=np.sqrt(1 - np.exp(-2 * H / D["tcorr"])),
        first_index=int(steps[0, 3]),
        last_index=int(steps[-1, 3]),
        all_coeff=errors(a[: len(C)], C),
        at_restart=errors(a[2800], C[2800]),
        solenoidal_residual=abs(np.einsum("md,umdi->umi", modes, a)).max(),
    )
    for name, rng, values in (
        ("uniform", ran_st, np.loadtxt(ref / "uniform.txt")),
        ("gaussian", ran_gaussian_st, np.fromfile(ref / "gaussian.bin")),
    ):
        info[name] = dict(
            count=len(values), **errors(np.fromiter(rng(1618), float, len(values)), values)
        )
    print(info)
    render = jax.jit(render_force)
    replay = []
    for cycle, t, dt, i in steps:
        p = ref / f"raw_{int(cycle)}.bin"
        if p.exists():
            replay.append(dict(time=t, index=int(i), **errors(render(A[int(i)], ba), raw_file(p))))
    table("athenak_raw.csv", replay)
    reset_rows = []
    for i in range(2800, 2935):
        q = dict(index=i, reset_index=i - 2800)
        for name, left, right in (
            ("coeff", b[i - 2800], a[i]),
            ("raw", render(B[i - 2800], bb), render(A[i], ba)),
        ):
            q.update({name + "_" + k: v for k, v in errors(left, right).items()})
        reset_rows.append(q)
    table("reset_by_update.csv", reset_rows)
    info["raw_max_abs"] = max(r["max_abs"] for r in replay)
    info["raw_max_rel_l2"] = max(r["rel_l2"] for r in replay)
    info["raw_min_corr"] = min(r["corr"] for r in replay)
    info["raw_count"] = len(replay)
    info["coeff_abs_vs_shifted"] = errors(a, b)
    info["reset_coeff"] = errors(b[0], a[2800])
    info["reset_field"] = errors(render(B[0], bb), render(A[2800], ba))

    def clock(start):
        @jax.jit
        def call(t, previous, raw, coeff, basis):
            return update_force(t, previous, raw, coeff, basis, H, start)

        return call

    abs_clock, shifted = clock(0.0), clock(-t0)
    zero = jnp.zeros_like(jnp.asarray(U[..., 1:]))
    old = jax.jit(lambda elapsed: jnp.floor((elapsed + t0) / H).astype(jnp.int32))
    probes = [(t0, "snapshot"), (21.0, "nominal"), (22.0, "end"), (45.0, "last")]
    for i in range(2800, 2935):
        t = i * H
        probes.extend(
            [
                (np.nextafter(t, -np.inf), "below"),
                (t, "product"),
                (np.nextafter(t, np.inf), "above"),
            ]
        )
    checks = []
    for t, label in probes:
        ia, ra = abs_clock(t, -1, zero, A, ba)
        ib, rb = shifted(t - t0, -1, zero, B, bb)
        ia, ib = int(ia), int(ib)
        assert ia == ib == int(t / H)
        row = dict(
            time=float(t),
            probe=label,
            expected=int(t / H),
            absolute=ia,
            shifted=ib,
            old_jit=int(old(t - t0)),
        )
        for k, x, y in (("coeff", b[ib], a[ia]), ("raw", rb, ra)):
            row.update({k + "_" + name: v for name, v in errors(x, y).items()})
        checks.append(row)
    table("clock.csv", checks)
    info["old_mismatches"] = sum(r["old_jit"] != r["expected"] for r in checks)
    info["clock_probes"] = len(checks)
    for k in ("coeff", "raw"):
        info[k + "_clock"] = dict(
            max_abs=max(r[k + "_max_abs"] for r in checks),
            max_rel=max(r[k + "_rel_l2"] for r in checks),
            min_corr=min(r[k + "_corr"] for r in checks),
        )
    # Jump across many intervals while retaining an earlier cached field.
    i, raw = shifted(0.0, -1, zero, B, bb)
    j, raw = shifted(0.117, i, raw, B, bb)
    info["jump"] = dict(
        start=int(i), end=int(j), **errors(raw, render(A[int((t0 + 0.117) / H)], ba))
    )
    hist = history(a)
    info["history_max_relative_error"] = max(
        r["relative_error"] for r in hist if r["case"] == "last_cycle"
    )
    info["history_min_off_by_one_error"] = min(
        r["relative_error"] for r in hist if r["case"] == "next_index"
    )
    print("history", hist[:3])
    dt = steps[0, 2]
    r0 = np.asarray(render(A[2800], ba))
    # Discrete average of 64 fine-center samples per direction, not continuum sinc alone.
    weights = np.prod(np.sinc(modes / N) / np.sinc(modes / 4096), axis=1)
    box = np.asarray(render(A[2800] * weights[:, None, None], ba))
    empirical = np.mean(
        np.exp(2j * np.pi * modes[:, :, None] * ((np.arange(64) + 0.5) / 4096 - 0.5 / N)), axis=-1
    ).prod(axis=1)
    assert abs(empirical - weights).max() < 2e-15
    info["box_vs_centers"] = errors(box, r0)
    initial = raw_file(ref / "initial_1.bin", 3)
    assert np.array_equal(initial, U)
    ra = raw_file(ref / "raw_1.bin")
    acc = raw_file(ref / "acceleration_1.bin")
    info["reference_cycle_start"] = audit_kick(U, ra, acc, dt)
    info["same_state_acceleration"] = errors(
        normalize_force(jnp.asarray(U), r0, dt, D["dedt"]), acc
    )
    with np.load(WORK / "projection21.npz") as p:
        P, dtfine = p["moments"], p["history"][1]
    mu, w, _, s, sq = fine_stats(P, a[2800], dtfine)
    info["fine_proxy"] = dict(
        dt=dtfine,
        mean=mu,
        scale=s,
        power=w * s + 0.5 * sq * dtfine * s * s,
        box_accel_vs_coarse=errors((box - mu) * s, acc),
    )
    for name, raw, d in (("center", r0, dt), ("box", box, dt), ("center_fine_dt", r0, dtfine)):
        applied = np.asarray(normalize_force(jnp.asarray(U), raw, d, D["dedt"]))
        info[name] = audit_kick(U, raw, applied, d)
    write("forcing.json", info)
    print("clocks", info["old_mismatches"], info["raw_max_rel_l2"])
    assert info["uniform"]["max_abs"] == 0 and info["gaussian"]["max_abs"] < 1e-13
    assert info["all_coeff"]["rel_l2"] < 1e-12 and info["raw_max_rel_l2"] < 1e-12
    assert info["raw_count"] == 135 and info["history_max_relative_error"] < 1e-8
    assert info["history_min_off_by_one_error"] > 1e-5
    assert info["raw_clock"]["max_abs"] == info["jump"]["max_abs"] == 0
    assert info["reset_field"]["rel_l2"] > 0.5 and info["reset_field"]["corr"] < 0.8
    assert info["same_state_acceleration"]["rel_l2"] < 1e-12


if __name__ == "__main__":
    main()
