"""One independent helper call per actual DNS endpoint, reusing the full OU table."""

from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from examples import restart_2d as helper
from jathenax.run import prepare_forcing

from .common import (
    DECK,
    WORK,
    X,
    errors,
    fields,
    index,
    snapshot,
    spectra,
    summary,
    table,
)
from .test_restart import restart
from .verify_forcing import D


def main():
    assert jax.config.x64_enabled
    U, t0 = snapshot()
    forcing = prepare_forcing(dict(D, tdriv_start=-t0), (X, X), 45.0 - t0, jnp.float64)

    def reuse(d, coords, duration, dtype):
        assert d == dict(D, tdriv_start=-t0) and duration <= 45.0 - t0 and dtype == jnp.float64
        assert all(np.array_equal(x, X) for x in coords)
        return forcing

    metrics, powers, stats = [], [], []
    # Verify reuse against a completely ordinary call at the first matched endpoint.
    t22 = float(index()[22]["actual_time"])
    direct = restart(U, t0, t22)
    reset = WORK / "reset.toml"
    reset.write_text(DECK.read_text().replace("tdriv_start = 0.0", f"tdriv_start = {t0!r}"))
    bad = restart(U, t0, t22, reset)
    with patch.object(helper, "prepare_forcing", reuse):
        for n, row in index().items():
            t = float(row["actual_time"])
            truth = np.load(WORK / f"dns{n}.npz")["U"]
            J = U if n == 21 else restart(U, t0, t)
            if n == 22:
                np.testing.assert_allclose(J, direct, rtol=0, atol=1e-12)
            np.save(WORK / f"jax{n}.npy", J)
            assert np.isfinite(J).all() and J[..., 0].min() > 0
            assert abs(J[..., 0].mean() - U[..., 0].mean()) < 5e-12
            tag = dict(nominal=n, time=t, elapsed=t - t0)
            cases = dict(dns=truth, jax=J)
            if n == 22:
                cases["reset"] = bad
            for label, V in cases.items():
                q = summary(V)
                stats.append(
                    dict(**tag, case=label, **q, rho_min=V[..., 0].min(), rho_max=V[..., 0].max())
                )
                spec = spectra(V)
                for k in range(len(spec["density"])):
                    powers.append(
                        dict(**tag, case=label, shell=k, **{key: p[k] for key, p in spec.items()})
                    )
                if label == "dns":
                    continue
                for group, left, right in (
                    ("field", fields(V), fields(truth)),
                    ("spectrum", spec, spectra(truth)),
                ):
                    for key in left:
                        metrics.append(
                            dict(
                                **tag,
                                case=label,
                                kind=group,
                                field=key,
                                **errors(left[key], right[key]),
                            )
                        )
            print(n, t, summary(J), flush=True)
            for file, rows in (
                ("dns_comparison", metrics),
                ("spectra", powers),
                ("evolution", stats),
            ):
                table(file + ".csv", rows)


if __name__ == "__main__":
    main()
