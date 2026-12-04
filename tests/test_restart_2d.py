from pathlib import Path

import jax.numpy as jnp
import numpy as np

from examples.restart_2d import restart
from jathenax.forcing import render_force
from jathenax.hydro import isothermal_step
from jathenax.input import read_input
from jathenax.run import prepare_forcing


def test_first_kick_uses_snapshot_time():
    deck = Path(__file__).resolve().parents[1] / "inputs/turbulence.toml"
    driving = read_input(deck)["turb_driving"]
    x = (np.arange(16) + 0.5) / 16 - 0.5
    rho = np.ones((16, 16))
    t0, end = 0.016, 0.017
    actual = restart(rho, rho*0.1, rho*0, t0, end, deck)
    coeff, basis = prepare_forcing(driving, (x, x), end, actual.dtype)
    initial = jnp.stack((rho, rho*0.1, rho*0), axis=-1)
    expected = isothermal_step(initial, end-t0, 1/16, 1/16, cs=1.,
                               dfloor=1.17549e-38, integrator="rk3", viscosity=1.5e-6,
                               drag_rate=0.3333335, raw_force=render_force(coeff[2], basis),
                               dedt=driving["dedt"])
    np.testing.assert_allclose(actual, expected, atol=5*np.finfo(actual.dtype).eps)


def test_compiled_ou_clock_matches_athenak_at_boundary():
    """Constant reciprocal multiplication can advance the forcing by one update."""
    import jax
    from jathenax.forcing import update_force

    # Use a tiny spatial basis. Only the cycle-start index matters here.
    with jax.enable_x64():
        c = jnp.zeros((2810, 1, 2, 2))
        b = (jnp.ones((1, 1)),) * 4

        @jax.jit
        def index(elapsed):
            return update_force(elapsed, -1, jnp.zeros((1, 1, 2)), c, b,
                                0.0075, -21.000000425088327)[0]

        for t in (21.014999999999997, 21.015, np.nextafter(21.015, np.inf)):
            assert int(index(t - 21.000000425088327)) == int(t / 0.0075)
