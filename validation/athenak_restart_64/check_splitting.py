"""Isolate the effect of stage forcing in the campaign revision, for one step."""

from unittest.mock import patch

import jax.numpy as jnp
import numpy as np

from jathenax import hydro
from jathenax.forcing import normalize_force

from .common import DX, errors, snapshot, write
from .test_restart import DRAG, FLOOR, NU
from .verify_forcing import D, raw_file, reference


def main():
    U, t = snapshot()
    ref = reference()
    dt = np.loadtxt(ref / "steps.txt")[0, 2]
    raw = raw_file(ref / "raw_1.bin")
    a = normalize_force(jnp.asarray(U), jnp.asarray(raw), dt, D["dedt"])
    goal = raw_file(ref / "final_1.bin", 3)
    rk = hydro.rk_stage
    kicks = []

    def add_before_drag(V, save, div, dt, coeff):
        stage, save = rk(V, save, div, dt, coeff)
        dm = V[..., :1] * a * (dt * coeff[2])
        kicks.append(np.asarray(dm.mean(axis=(0, 1))))
        return stage.at[..., 1:].add(dm), save

    with patch.object(hydro, "rk_stage", add_before_drag):
        replay = hydro.isothermal_step(
            jnp.asarray(U), dt, DX, DX, 1.0, FLOOR, "rk3", viscosity=NU, drag_rate=DRAG
        )
    _, W = hydro.recover_isothermal(jnp.asarray(U), FLOOR)

    def selected(prev):
        return float(
            hydro.isothermal_timestep(
                W, DX, DX, 1.0, 0.4, prev, 0.0, 1.0, viscosity=NU, drag_rate=DRAG
            )
        )

    out = dict(
        start=t,
        replayed_vs_athenak=errors(replay, goal),
        stage_impulses=kicks,
        synthetic_previous_dt=dt / 8,
        with_growth=selected(dt / 8),
        fresh=selected(np.inf),
    )
    print(out)
    write("splitting.json", out)
    assert out["replayed_vs_athenak"]["max_abs"] < 1e-12
    assert out["with_growth"] == dt / 4 and abs(out["fresh"] - dt) < 1e-16


if __name__ == "__main__":
    main()
