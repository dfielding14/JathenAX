"""Check production float64 H200 helper outputs against the CPU reference."""

import json
import subprocess

import jax
import jax.numpy as jnp
import numpy as np

from jathenax.forcing import update_force

from .common import OUT, WORK, errors, snapshot, write
from .test_restart import env, restart


def main():
    device = jax.devices()[0]
    assert "H200" in device.device_kind and device.platform == "gpu" and jax.config.x64_enabled
    U, t = snapshot()
    record = dict(
        env=env(),
        driver=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True
        ).strip(),
    )
    cfg = json.loads((OUT / "restart.json").read_text())
    for case, params in cfg["cases"].items():
        V = restart(U, t, params["end"])
        record[case] = errors(V, np.load(WORK / (case + ".npy")))
        print(case, record[case])
        assert V.dtype == np.float64 and V[..., 0].min() > 0 and record[case]["max_abs"] < 1e-9
    c = jnp.zeros((3000, 1, 2, 2))
    b = (jnp.ones((1, 1)),) * 4

    @jax.jit
    def index(elapsed):
        return update_force(elapsed, -1, jnp.zeros((1, 1, 2)), c, b, 0.0075, -t)[0]

    times = np.arange(2800, 2935) * 0.0075
    probes = np.stack([np.nextafter(times, -np.inf), times, np.nextafter(times, np.inf)]).ravel()
    indices = np.array([int(index(x - t)) for x in probes])
    record["clock_errors"] = int(np.count_nonzero(indices != np.floor(probes / 0.0075)))
    record["boundary_probes"] = len(probes)
    write("hardware.json", record)
    assert not record["clock_errors"]


if __name__ == "__main__":
    main()
