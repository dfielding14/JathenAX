"""Test the actual restart predictor path and a manufactured periodic stress."""

import json

import jax
import jax.numpy as jnp
import numpy as np

from examples import sgs_model
from jathenax.hydro import isothermal_step

from .common import DECK, DX, OUT, WORK, X, errors, snapshot, summary, write
from .test_restart import DRAG, FLOOR, NU, restart


def main():
    U, t = snapshot()
    end = t + 0.1
    assert jax.config.x64_enabled
    expected = json.loads((OUT / "restart.json").read_text())
    base = restart(U, t, end)
    calls = []

    def zero(weights, W):
        jax.debug.callback(lambda v: calls.append(np.array(v)), W, ordered=True)
        return weights * jnp.zeros_like(W)

    zeros = restart(U, t, end, predict_stress=zero, sgs_weights=jnp.array(1.0))
    jax.effects_barrier()
    assert len(calls) == 3 * expected["cases"]["intermediate"]["steps"]
    prim = np.concatenate([U[..., :1], U[..., 1:] / U[..., :1]], axis=-1)
    np.testing.assert_allclose(calls[0], prim, rtol=0, atol=2e-16)
    assert all(x.shape == (64, 64, 3) and np.isfinite(x).all() for x in calls)
    smag = WORK / "smag.toml"
    smag.write_text(DECK.read_text().replace("smagorinsky_cs = 0.0", "smagorinsky_cs = 0.2"))
    sm = restart(U, t, end, smag)
    model = restart(
        U,
        t,
        end,
        predict_stress=sgs_model.predict_stress,
        sgs_weights=jax.device_put(sgs_model.load_weights(None)),
    )
    for V in (base, zeros, sm, model):
        assert np.isfinite(V).all() and V[..., 0].min() > 0
        np.testing.assert_allclose(V.mean((0, 1)), base.mean((0, 1)), atol=1e-12, rtol=0)
    # Distinguish xx, xy and yy with different harmonics, including periodic seams.
    x, y = np.meshgrid(X, X)
    tau = 0.001 * np.stack(
        [np.sin(2 * np.pi * x), np.sin(4 * np.pi * (x + y)), np.cos(6 * np.pi * y)], -1
    )
    dt = expected["first"]["dt"]

    def stages(fn):
        return isothermal_step(
            jnp.asarray(U),
            dt,
            DX,
            DX,
            1.0,
            FLOOR,
            "rk3",
            viscosity=NU,
            drag_rate=DRAG,
            trace=True,
            predict_stress=fn,
            sgs_weights=jnp.asarray(tau),
        )[1]

    no = stages(None)
    yes = stages(lambda weights, W: weights)
    max_prim = max(
        abs(calls[i] - np.asarray(stage["primitives"])).max() for i, stage in enumerate(no)
    )
    assert max_prim < 1e-12
    div = sum(
        (np.roll(q, -1, a) - np.roll(q, 1, a)) / (2 * DX)
        for q, a in ((tau[..., :2], 1), (tau[..., 1:], 0))
    )
    delta = np.asarray(yes[0]["conserved"] - no[0]["conserved"])
    assert np.max(abs(delta[..., 0])) == 0
    residual = errors(delta[..., 1:], -dt * div)
    assert residual["max_abs"] < 5e-16
    result = dict(
        duration=end - t,
        dx=DX,
        calls=len(calls),
        first_rk_primitive_error=max_prim,
        stage1_stress_increment=residual,
        states={
            k: summary(V)
            for k, V in (
                ("no_sgs", base),
                ("zero", zeros),
                ("smag_0.2", sm),
                ("example_eddy_viscosity", model),
            )
        },
        zero=errors(zeros, base),
        smag=errors(sm, base),
        example=errors(model, base),
        trained_checkpoint="unavailable",
    )
    assert result["zero"]["max_abs"] < 1e-13 and result["smag"]["rel_l2"] > 1e-6
    write("sgs.json", result)
    print(result)


if __name__ == "__main__":
    main()
