"""Continue a coarsened 2D isothermal unit-box snapshot with the original driving."""
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from jathenax.input import read_input
from jathenax.run import evolve_isothermal, prepare_forcing


def restart(rho, mx, my, t0, t_end, deck="inputs/turbulence.toml", *,
            predict_stress=None, sgs_weights=None):
    """Pass cell averages of density and momentum in [y, x] order and absolute times."""
    U = jnp.asarray(np.stack((rho, mx, my), axis=-1), dtype=float)
    if U.ndim != 3 or not np.isfinite(U).all() or np.any(U[..., 0] <= 0):
        raise ValueError("Expected finite 2D fields with positive density")
    if not 0 <= t0 < t_end < np.inf:
        raise ValueError("Expected 0 <= snapshot time < end time < infinity")
    ny, nx = U.shape[:2]
    settings = read_input(Path(deck), mesh_size=(nx, ny, 1))
    h, time = settings["hydro"], settings["time"]
    if settings["problem"]["name"] != "turbulence" or h["eos"] != "isothermal":
        raise ValueError("Expected an isothermal turbulence deck")
    coords = tuple((np.arange(n) + 0.5) / n - 0.5 for n in (nx, ny))
    d = settings["turb_driving"]
    # evolve starts at elapsed time zero. Keep the original age of the OU process.
    d["tdriv_start"] -= float(t0)
    duration = float(t_end - t0)
    forcing = prepare_forcing(d, coords, duration, U.dtype)
    final, elapsed, _, steps = evolve_isothermal(
        U, 1/nx, 1/ny, h["iso_sound_speed"], h["dfloor"], time["integrator"],
        time["cfl_number"], duration, time["nlim"], viscosity=h["viscosity"],
        smagorinsky_cs=h["smagorinsky_cs"], drag_rate=settings["hydro_srcterms"]["drag_rate"],
        forcing=forcing, dt_update=d["dt_update"], tdriv_start=d["tdriv_start"], dedt=d["dedt"],
        reconstruct=h["reconstruct"], rsolver=h["rsolver"],
        predict_stress=predict_stress, sgs_weights=sgs_weights,
    )
    if float(elapsed) != float(np.asarray(duration, dtype=U.dtype)) or not np.isfinite(final).all():
        raise RuntimeError(f"Run stopped at t={t0 + float(elapsed)} after {steps} steps")
    return final
