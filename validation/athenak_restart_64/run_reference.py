"""Exercise the pinned AthenaK code directly, using the verified 64² IC."""

import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .common import ATH, WORK, snapshot


def main():
    U, t = snapshot()
    np.testing.assert_allclose(np.load(WORK / "dns21.npz")["U"], U, rtol=0, atol=5e-15)
    base = ATH.read_text().split("<output1>")[0]
    base = base.replace("start_time = 0", f"start_time = {t:.17g}")
    for m in (4096, 256):
        base = base.replace(f"= {m}\n", "= 64\n")
    # An independent unforced step isolates the hydrodynamics and drag.
    for case, overrides in (
        ("reference", ["time/tlim=22.012"]),
        ("unforced", ["time/nlim=2", "turb_driving/dedt=0"]),
    ):
        d = Path(tempfile.mkdtemp(dir=WORK, prefix=case + "-"))
        U.tofile(d / "initial.bin")
        (d / "input.athinput").write_text(base)
        with (d / "run.log").open("w") as f:
            subprocess.run(
                [WORK / "build/src/athena", "-i", "input.athinput", *overrides],
                cwd=d,
                check=True,
                stdout=f,
                stderr=subprocess.STDOUT,
            )
        assert (d / "final_1.bin").is_file()
        (WORK / (case + ".path")).write_text(d.name)
        print(d, (d / "steps.txt").read_text().splitlines()[0])


if __name__ == "__main__":
    main()
