"""Exercise the public helper, observing the production loop at trace time."""

import platform
import subprocess
import sys
from contextlib import contextmanager
from unittest.mock import patch

import jax
import jax.numpy as jnp
import jaxlib
import numpy as np

from examples import restart_2d as helper
from jathenax import run
from jathenax.fluxes import flux_divergence, viscous_momentum_flux
from jathenax.forcing import render_force
from jathenax.input import read_input

from .common import (
    DECK,
    DX,
    WORK,
    X,
    errors,
    fields,
    snapshot,
    summary,
    table,
    write,
)
from .verify_forcing import D, H, audit_kick, raw_file, reference

SET = read_input(DECK)
NU = SET["hydro"]["viscosity"]
DRAG = SET["hydro_srcterms"]["drag_rate"]
FLOOR = SET["hydro"]["dfloor"]


def restart(U, t, end, deck=DECK, **kw):
    return np.asarray(helper.restart(*np.moveaxis(U, -1, 0), t, end, deck, **kw))


def env():
    return dict(
        python=sys.version,
        platform=platform.platform(),
        numpy=np.__version__,
        jax=jax.__version__,
        jaxlib=jaxlib.__version__,
        device=jax.devices()[0].device_kind,
        dtype=str(jnp.ones(1).dtype),
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    )


def state(U):
    f = fields(U)
    return dict(
        **summary(U),
        rho_min=f["rho"].min(),
        rho_max=f["rho"].max(),
        rms_speed=np.sqrt((f["ux"] ** 2 + f["uy"] ** 2).mean()),
        mass_rms_speed=summary(U)["mach"],
    )


@contextmanager
def observer():
    """Add ordered, read-only callbacks to the actual solver, with no copied time loop."""
    step, update, evolve = run.isothermal_step, run.update_force, run.evolve_isothermal
    samples = []
    meta = {}

    def record_clock(t, i):
        samples.append(dict(elapsed=float(t), index=int(i)))

    def clock(*args):
        i, raw = update(*args)
        jax.debug.callback(record_clock, args[0], i, ordered=True)
        return i, raw

    def record_step(dt, U, raw, pre, acc, minima, bad, visc):
        samples[-1].update(
            dt=float(dt),
            U=np.array(U),
            raw=np.array(raw),
            pre=np.array(pre),
            acc=np.array(acc),
            stage_min=float(minima),
            nonfinite=bool(bad),
            viscous_loss=float(visc),
        )

    def traced(*args, **kwargs):
        U, stages = step(*args, trace=True, **kwargs)
        last = stages[-1]
        W = last["primitives"]
        # Instantaneous physical viscous loss at the input to stage 3.
        vx, vy = [viscous_momentum_flux(W, DX, DX, NU, 0.0, a) for a in (1, 0)]
        loss = jnp.mean(jnp.sum(W[..., 1:] * flux_divergence(vx, vy, DX, DX), axis=-1))
        states = jnp.stack([s["conserved"] for s in stages])
        jax.debug.callback(
            record_step,
            args[1],
            U,
            kwargs["raw_force"],
            last["before_kick"],
            last["acceleration"],
            jnp.min(states[..., 0]),
            ~jnp.all(jnp.isfinite(states)),
            loss,
            ordered=True,
        )
        return U

    def capture(*args, **kwargs):
        meta["initial"] = np.asarray(args[0])
        out = evolve(*args, **kwargs)
        jax.block_until_ready(out)
        jax.effects_barrier()
        meta.update(elapsed=float(out[1]), last_dt=float(out[2]), steps=int(out[3]))
        return out

    evolve.clear_cache()
    try:
        with (
            patch.object(run, "update_force", clock),
            patch.object(run, "isothermal_step", traced),
            patch.object(helper, "evolve_isothermal", capture),
        ):
            yield samples, meta
    finally:
        evolve.clear_cache()


def collect(samples, meta, initial, t0, end, tag):
    samples.clear()
    U = restart(initial, t0, end)
    assert np.array_equal(meta["initial"], initial)
    assert meta["steps"] == len(samples) and meta["elapsed"] == end - t0
    assert np.array_equal(U, samples[-1]["U"])
    rows = []
    for k, s in enumerate(samples):
        assert s["stage_min"] > FLOOR and not s["nonfinite"]
        t = t0 + s["elapsed"]
        assert int(t / H) == s["index"]
        a = audit_kick(s["pre"], s["raw"], s["acc"], s["dt"], s["U"])
        q = state(s["U"])
        rows.append(
            dict(
                case=tag,
                step=k + 1,
                start=t,
                end=t0 + (s["elapsed"] + s["dt"]),
                index=s["index"],
                **q,
                **a,
                stage_min=s["stage_min"],
                floor=int(s["stage_min"] < FLOOR),
                nonfinite=s["nonfinite"],
                drag_loss=2 * DRAG * q["ke"],
                viscous_loss=s["viscous_loss"],
            )
        )
    assert max(abs(r["energy_error"]) for r in rows) < 2e-16
    assert max(max(abs(r["impulse_x"]), abs(r["impulse_y"])) for r in rows) < 2e-16
    assert max(r["scale_residual"] for r in rows) < 2e-13
    assert max(r["impulse_residual"] for r in rows) < 1e-15
    return U, list(samples), rows


def budget(rows, initial):
    start = summary(initial)
    end = rows[-1]
    summed = {k: sum(r[k] for r in rows) for k in ("delta_ke", "impulse_x", "impulse_y")}
    return dict(
        **summed,
        drag_quadrature=sum(r["drag_loss"] * r["dt"] for r in rows),
        visc_quadrature=sum(r["viscous_loss"] * r["dt"] for r in rows),
        mass_change=end["rho"] - start["rho"],
        ke_change=end["ke"] - start["ke"],
        mx_change=end["mx"] - start["mx"],
        my_change=end["my"] - start["my"],
        nonkick_ke_change=end["ke"] - start["ke"] - summed["delta_ke"],
    )


def split_test(samples, meta, U0, t0, end, base, ledger, near):
    candidates = []
    for i in range(8, len(base) - 8):
        e = base[i]["elapsed"]
        t = t0 + e
        # Round down if needed. This avoids a tiny extra terminal step.
        if t - t0 > e:
            t = np.nextafter(t, -np.inf)
        distance = abs(t - round(t / H) * H)
        if near or 0.35 < e < 0.65:
            candidates.append((distance if near else abs(e - 0.5), i, t))
    _, i, t1 = min(candidates)
    tag = "near" if near else "middle"
    saved, prefix, first = collect(samples, meta, U0, t0, t1, tag + "_prefix")
    assert len(prefix) == i
    np.save(WORK / (tag + ".npy"), saved)
    resumed, suffix, second = collect(
        samples, meta, np.load(WORK / (tag + ".npy")), t1, end, tag + "_suffix"
    )
    both = prefix + suffix
    assert len(both) == len(base)
    b = budget(first + second, U0)
    budget_a = budget(ledger, U0)
    checks = dict(
        split_time=t1,
        cycle=i,
        ou_distance=abs(t1 - round(t1 / H) * H),
        time_roundoff=t1 - t0 - base[i]["elapsed"],
        prev_dt=prefix[-1]["dt"],
        continuous_next_dt=base[i]["dt"],
        restarted_next_dt=suffix[0]["dt"],
        growth_limit_active=base[i]["dt"] >= 2 * base[i - 1]["dt"],
        prefix=errors(saved, base[i - 1]["U"]),
        first=errors(suffix[0]["U"], base[i]["U"]),
        final=errors(resumed, base[-1]["U"]),
        max_dt_diff=max(abs(a["dt"] - c["dt"]) for a, c in zip(base, both)),
        index_mismatches=sum(a["index"] != c["index"] for a, c in zip(base, both)),
        max_raw_diff=max(np.max(abs(a["raw"] - c["raw"])) for a, c in zip(base, both)),
        interrupted_budget=b,
        budget_diff={k: b[k] - budget_a[k] for k in b},
    )
    # Replay the continuous dt list and time stamps from an exact checkpoint.
    # Start with the raw field cache empty and the helper's translated origin.
    coeff, basis = run.prepare_forcing(dict(D, tdriv_start=-t1), (X, X), end - t1, jnp.float64)

    @jax.jit
    def fixed(U, t, dt, prev, raw, coeff, basis):
        idx, raw = run.update_force(t, prev, raw, coeff, basis, H, -t1)
        V = run.isothermal_step(
            U,
            dt,
            DX,
            DX,
            1.0,
            FLOOR,
            "rk3",
            viscosity=NU,
            drag_rate=DRAG,
            raw_force=raw,
            dedt=D["dedt"],
        )
        return V, idx, raw

    V = jnp.asarray(base[i - 1]["U"])
    prev, raw = jnp.int32(-1), jnp.zeros_like(V[..., 1:])
    for j, s in enumerate(base[i:]):
        V, prev, raw = fixed(V, (t0 + s["elapsed"]) - t1, s["dt"], prev, raw, coeff, basis)
        assert int(prev) == s["index"]
        if not j:
            checks["fixed_first"] = errors(V, s["U"])
    checks["fixed_final"] = errors(V, base[-1]["U"])
    table("split_" + tag + ".csv", first + second)
    print(tag, checks)
    assert max(abs(v) for v in checks["budget_diff"].values()) < 1e-12
    assert checks["max_raw_diff"] == checks["index_mismatches"] == 0
    assert checks["max_dt_diff"] < 1e-12 and checks["first"]["max_abs"] < 1e-12
    assert checks["final"]["max_abs"] < 1e-10 and checks["fixed_final"]["max_abs"] < 1e-10
    return checks


def main():
    assert jax.default_backend() == "cpu" and jax.config.x64_enabled
    U0, t0 = snapshot()
    # The helper deliberately rejects a zero interval. Capture its exact initial U.
    try:
        restart(U0, t0, t0)
    except ValueError as exc:
        assert "snapshot time" in str(exc)
    else:
        raise AssertionError("unexpected zero-duration contract")
    ref = reference()
    dt = np.loadtxt(ref / "steps.txt")[0, 2]
    ends = {
        "single": np.nextafter(t0 + dt, -np.inf),
        "short": t0 + 0.01,
        "intermediate": t0 + 0.1,
        "baseline": t0 + 1.0,
        "absolute22": 22.0,
    }
    result = dict(env=env(), initial=state(U0), t0=t0, zero_duration_rejected=True, cases={})
    full = []
    with observer() as (samples, meta):
        for tag, end in ends.items():
            U, steps, rows = collect(samples, meta, U0, t0, end, tag)
            full += rows
            result["cases"][tag] = dict(
                end=end,
                elapsed=meta["elapsed"],
                steps=len(rows),
                initial_max_abs=abs(U0 - meta["initial"]).max(),
                final=state(U),
                first_index=rows[0]["index"],
                last_index=rows[-1]["index"],
                budget=budget(rows, U0),
            )
            print(tag, len(rows), summary(U))
            np.save(WORK / (tag + ".npy"), U)
            if tag == "single":
                assert len(steps) == 1
            if tag == "baseline":
                base, ledger = steps, rows
        table("steps.csv", full)
        result["maximum_errors"] = {
            k: max(abs(r[k]) for r in full)
            for k in (
                "energy_error",
                "power_error",
                "impulse_x",
                "impulse_y",
                "impulse_residual",
                "scale_residual",
            )
        }
        result["stage_min"] = min(r["stage_min"] for r in full)
        result["old_clock_changes"] = sum(int(r["start"] * (1 / H)) != r["index"] for r in full)
        s = base[0]
        unforced = raw_file(reference("unforced") / "final_1.bin", 3)
        forced = raw_file(ref / "final_1.bin", 3)
        direct = raw_file(ref / "acceleration_1.bin")
        # Independent finite kick from AthenaK's unforced step and the traced raw field.
        raw = raw_file(ref / "raw_1.bin")
        r = unforced[..., :1]
        z = raw - (r * raw).sum(axis=(0, 1)) / r.sum()
        linear = np.mean(np.sum(z * unforced[..., 1:], axis=-1))
        quad = dt * 0.5 * np.mean(r[..., 0] * np.sum(z * z, axis=-1))
        scale = np.roots([quad, linear, -D["dedt"]]).max()
        expected = unforced.copy()
        expected[..., 1:] += dt * r * z * scale
        result["first"] = dict(
            dt=s["dt"],
            athenak_dt=dt,
            pre_kick=errors(s["pre"], unforced),
            independent_kick=errors(s["U"], expected),
            vs_stage_forced=errors(s["U"], forced),
            applied_acceleration=errors(s["acc"], direct),
            diagnostics=ledger[0],
        )
        print("first", result["first"])
        assert abs(s["dt"] - dt) < 1e-15
        assert result["first"]["independent_kick"]["max_abs"] < 1e-12
        write("restart.json", result)
        for near in (False, True):
            result["near" if near else "middle"] = split_test(
                samples, meta, U0, t0, ends["baseline"], base, ledger, near
            )
            write("restart.json", result)
    # Compare the traced baseline with a completely unmodified helper invocation.
    plain = restart(U0, t0, ends["baseline"])
    result["unobserved"] = errors(plain, base[-1]["U"])
    assert result["unobserved"]["max_abs"] < 1e-11
    # Compare every actual raw field with absolute-time coefficients from zero.
    A, basis = run.prepare_forcing(D, (X, X), ends["baseline"], jnp.float64)
    render = jax.jit(render_force)
    diffs = [errors(s["raw"], render(A[int((t0 + s["elapsed"]) / H)], basis)) for s in base]
    result["absolute_clock"] = dict(
        max_abs=max(r["max_abs"] for r in diffs),
        max_rel_l2=max(r["rel_l2"] for r in diffs),
        min_corr=min(r["corr"] for r in diffs),
    )
    assert result["absolute_clock"]["max_abs"] < 1e-12
    write("restart.json", result)


if __name__ == "__main__":
    main()
