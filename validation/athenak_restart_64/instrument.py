"""Add passive trace outputs and snapshot ICs to a disposable serial AthenaK tree."""

import sys
from pathlib import Path

src = Path(sys.argv[1]) / "src"


def patch(path, pairs):
    text = path.read_text()
    for old, new in pairs:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    path.write_text(text)


header = '#include "athenak_forcing_trace.hpp"\n'
patch(
    src / "pgen/turb.cpp",
    [
        ("#include <cmath>", "#include <cmath>\n#include <fstream>"),
        (
            "  // Initialize MHD variables",
            """
  // Single-block host-only reference. Emulate an already active cycle.
  std::ifstream f("initial.bin", std::ios::binary);
  f.exceptions(std::ios::failbit | std::ios::badbit);
  auto u = pmbp->phydro->u0;
  for (int j=js; j<=je; ++j) for (int i=is; i<=ie; ++i)
    for (int n=0; n<3; ++n)
      f.read(reinterpret_cast<char*>(&u(0,n,ks,j,i)), sizeof(Real));
  pmy_mesh_->ncycle = 1;

  // Initialize MHD variables""",
        ),
    ],
)
patch(
    src / "srcterms/turb_driver.cpp",
    [
        ('#include "globals.hpp"', '#include "globals.hpp"\n' + header),
        (
            "  rstate.iset = 0;",
            """  rstate.iset = 0;
  auto audit = rstate;
  auto uniforms = TraceText("uniform.txt");
  for (int i=0; i<1024; ++i) uniforms << RanSt(&audit) << '\\n';""",
        ),
        (
            "      for (int nmode = 0; nmode < mode_count; ++nmode) {",
            """
      static std::ofstream draws("gaussian.bin",std::ios::binary);
      auto audit = rstate;
      for (int i=0; i<4*mode_count; ++i) {
        Real g = RanGaussianSt(&audit);
        draws.write(reinterpret_cast<const char*>(&g),sizeof(g));
      }
      for (int nmode = 0; nmode < mode_count; ++nmode) {""",
        ),
        (
            "      mode_amp_real_.template modify<HostMemSpace>();",
            """
      static std::ofstream amps("coeff.bin",std::ios::binary);
      if (!i_turb_update) {
        auto list = TraceText("modes.txt");
        for (int n=0; n<mode_count; ++n)
          list << mode_indices_[n][0] << ' ' << mode_indices_[n][1] << '\\n';
      }
      for (int n=0; n<mode_count; ++n) for (int d=0; d<2; ++d) {
        Real pair[] = {mode_amp_real_.h_view(d,n), mode_amp_imag_.h_view(d,n)};
        amps.write(reinterpret_cast<const char*>(pair),sizeof(pair));
      }
      mode_amp_real_.template modify<HostMemSpace>();""",
        ),
        (
            "    RenderForce();",
            """    RenderForce();
    auto steps = TraceText("steps.txt");
    steps << pm->ncycle << ' ' << pm->time << ' ' << pm->dt << ' '
          << n_turb_updates_yet - 1 << '\\n';
    static int last = -1;
    if (last != n_turb_updates_yet && pm->time <= 22.01)
      TraceField(pm, force_, "raw", 2);
    last = n_turb_updates_yet;
    if (pm->ncycle == 1) TraceField(pm, u0, "initial", 3);""",
        ),
        (
            "  ApplyForcingWithStep(bdt);",
            """  if (pm->ncycle == 1) TraceField(pm, force, "acceleration", 2);
  ApplyForcingWithStep(bdt);""",
        ),
    ],
)
patch(
    src / "driver/driver.cpp",
    [
        (
            "    // increment time, ncycle, etc.",
            """    if (pmesh->ncycle == 1) {
        auto u = pmesh->pmb_pack->phydro->u0;
        TraceField(pmesh, u, "final", 3);
      }
      // increment time, ncycle, etc.""",
        ),
        (
            "Driver::Driver(ParameterInput *pin,",
            '#include "srcterms/athenak_forcing_trace.hpp"\nDriver::Driver(ParameterInput *pin,',
        ),
    ],
)
