# Can a 64² JathenAX run continue the seed-1618 DNS?

**Yes, for a coarse restart with the same underlying stochastic driving.** Start from the published density and Favre momenta at **21.000000425088327**, leave `tdriv_start = 0` in the deck and use the corrected float64 solver. The first new cycle selects OU index **2800**. An independent build of the campaign's AthenaK revision reproduces the random sequence to double-precision roundoff. Nine diagnostics from the original DNS support the same phase across the run.

The campaign applied acceleration at every RK stage. JathenAX applies one normalized kick after the final drag update. This accounts for a measurable first-step difference even on identical grids. The initial state, forcing sequence, restart logic and generic SGS interface passed. **The student's trained model remains unverified** because its adapter, training statistics and checkpoint were unavailable.

[Reproduction and student commands](README.md) · [Diagnostic atlas](figures/diagnostics.pdf) · [Machine-readable results](results/)

## 1. Source and configuration

The source root was `/scratch/dbf233/SGS_SHARE/SGS_share_v1`. The [106 verified checksums](results/source_checks.txt) cover the seed's snapshots, history, coarse products, records, input files, launch manifest, build provenance and index. `native_index.csv` maps label 21 to `data/ppm4_train100_4096_seed1618_t45/bin/ppm4_train100_4096_seed1618_t45.prim.00022.bin`, cycle **379340**, and `data/training100/coarse/64/seed1618_t0021.npz`. Native suffixes skip numbers. Each header time and cycle agrees with its coarse metadata.

I compared `inputs/ppm4_train100_4096_seed1618_t45.athinput` to the embedded parameters of all 25 native files, JathenAX's turbulence defaults and `inputs/turbulence.toml`. The [experiment deck](input.toml) changes the grid, nominal stop and output filename. The helper takes the shape and actual end time from its arguments. The [configuration record](results/configuration.json) contains the full input and launch provenance.

| Setting | Campaign AthenaK | JathenAX turbulence defaults | Used here |
|---|---|---|---|
| Grid | 4096 × 4096 × 1, 256² blocks | 256² | 64², one periodic grid |
| Domain and boundaries | Unit square [−0.5, 0.5)², periodic | Same | Same |
| Gas and sound speed | Isothermal, 1 | Same | Same |
| Initial state | Uniform density 1, at rest at time 0 | Same | Developed Favre state at 21.000000425088327 |
| Kinematic viscosity | 1.5 × 10⁻⁶ | 1.5 × 10⁻⁶ | 1.5 × 10⁻⁶ |
| Linear drag rate | 0.3333335 | 0.3333335 | 0.3333335 |
| Integration, reconstruction, solver, CFL | RK3, PPM4, Roe, 0.4 | Same | Same |
| Density floor | 1.17549 × 10⁻³⁸ | Same | Same |
| Smagorinsky coefficient | Off | 0 | 0 baseline, 0.2 control |
| `rseed` | 1618 | 1618 | 1618 |
| `tcorr`, `dt_update` | 0.75, 0.0075 | Same | Same |
| `tdriv_start` | 0 | 0 | 0 in deck, −21.000000425088327 internally |
| `dedt`, normalization | 0.03703705, edot | Same | Same |
| `nlow`, `nhigh`, `npeak` | 3, 5, 4 | Same | Same |
| `sol_fraction` | 1 | 1 | 1 |
| x and y mode bounds | −5 through +5 each | Same | Same |
| z modes | 0 only | Planar | Planar |
| Driving | Continuous, Cartesian, parabolic, no localization or tiling | Same, built in | Same |
| Kick | Cycle-start normalization, RK stage sources | Single post-drag kick | JathenAX default |
| Time and cycle limits | 45, unlimited cycles | 45, 100000 | Deck 22, 100000. Explicit endpoints through 45 |
| Precision | Solver float64, primitive files float32 | JAX configuration | Float64 on CPU and H200 |

JathenAX `main` and remote `main` resolved to `1fa4f58b3cc4e25918b32a64c1e529b0331897b7` before the local fix. The campaign recorded a clean AthenaK `85abcbbef3e117ad6179f8b7b8f99c7a6ef99daf` and Kokkos `08ceff92bcf3a828844480bc1e6137eb74028517`. Its Frontier executable used HIP, eight MPI ranks and unsafe FP atomics. I built those Git objects with GCC 13.3, Kokkos Serial and FMA enabled. The existing JathenAX validation fixture targets a later AthenaK revision, `c50d3d5e`. Using it alone would miss the stage-forcing difference.

The seed began fresh. The four-allocation campaign used native continuations. Header restart-output counters are 2 at label 21, 3 by 29 and 4 by 44. The launcher checks checkpoint parameters and adjusts output cadence. The pinned source saves and restores the RNG, mode amplitudes and count. There is no evidence of driving changes. The historical restart payloads, exact continuation times and original Frontier executable were unavailable for direct inspection.

## 2. Independent restriction

The [reader](verify_coarsening.py) decodes Athena binary 1.1 directly. It places 256 blocks using physical bounds, checks their logical indices, extents and uniqueness, and verifies zero out-of-plane velocity, positive density, finite values and no output ghosts. It promotes the native values to float64 before forming products. Two successive sums over 64 cells per axis yield the volume averages of density and each momentum. Division by coarse density gives Favre velocities. The arrays have layout `[y,x]` and cell centers `−0.5 + (i + 0.5)/64`. The published state was converted to `[rho, rho*ux, rho*uy]`.

| Initial field or shell power | Max absolute error | RMS error | Relative L2 |
|---|---:|---:|---:|
| Density | 0 | 0 | 0 |
| x momentum | 2.22e−16 | 4.33e−17 | 2.13e−16 |
| y momentum | 3.33e−16 | 5.52e−17 | 2.13e−16 |
| Favre x velocity | 2.78e−16 | 4.40e−17 | 2.15e−16 |
| Favre y velocity | 3.33e−16 | 5.70e−17 | 2.15e−16 |
| Density power | 0 | 0 | 0 |
| Velocity power | 6.94e−18 | 1.14e−18 | 1.38e−16 |

| Unit-area integral | Native | Independently filtered | Published |
|---|---:|---:|---:|
| Mass | 0.9999999999713651 | 0.9999999999713651 | 0.9999999999713651 |
| x momentum | −6.00950410025e−8 | −6.00950410060e−8 | −6.00950410060e−8 |
| y momentum | −7.58722114337e−8 | −7.58722114337e−8 | −7.58722114346e−8 |
| Kinetic energy at each resolution | 0.055572725914 | 0.055005199994 | 0.055005199994 |

Mean unresolved kinetic energy is **0.0005675259191**, or **1.02123%** of native kinetic energy. The cellwise range is 5.12e−6 to 0.00518846. Half the published stress trace agrees with the independently calculated energy difference within 1e−14 on all frames. It is a diagnostic only. The isothermal state carries three conserved fields.

Across all frames, the largest density, momentum or velocity discrepancy was 6.66e−16. Directly averaging primitive velocities gave a 4.18e−4 relative error at initialization. Transposition, swapping components and one-cell periodic shifts gave 1.29, 1.37 and 0.210–0.264 respectively. The correct alignment and units agree without rescaling. Float32 export remains a precision limit relative to the original solver state.

[Spatial comparison](figures/coarsening.png) · [All field errors](results/coarsening.csv) · [Integral checks](results/snapshots.csv) · [Misalignment controls](results/negative_coarsening.json)

## 3. Which forcing realization is present?

**Independent source replay.** I loaded the verified 64² state into a disposable, instrumented build of the campaign code and started its clock at the header time. Setting the cycle count to 1 enables the normal active-cycle path. AthenaK suppresses the kick on fresh cycle zero while initializing its modes. Starting from an empty sequence, AthenaK's own `InitializeModes` iterated through the required updates. The reference ran 281 coarse steps to 22.012. No DNS spin-up was rerun.

The source and the trace give the following checks.

- `RanSt` uses two multiplicative generators and a 32-entry shuffle, initialized with −1618. Polar Box–Muller returns the second variate first and caches the first. Rejection makes the uniform draw count variable.
- The 56 signed Cartesian modes satisfy \(9\le n_x^2+n_y^2\le25\), with x outermost and y innermost. Each consumes x-real, x-imaginary, y-real and y-imaginary draws, including at band edges. That gives 224 Gaussian values per update.
- For \(k=2\pi|\mathbf n|\), the amplitude weight is \(\sqrt{|1-4(k-k_p)^2/(k_h-k_l)^2|}\sqrt{k_p/k}\). Both complex parts use the transverse projection \(I-\mathbf k\mathbf k^\mathsf{T}/k^2\). The largest absolute integer-mode dot product was 7.99e−15.
- Index zero uses the full projected innovation. Later indices use \(a_n=f a_{n-1}+g\xi_n\) with \(f=0.990049833749168\), \(g=0.140717186914907\). Each cell samples the sum of real coefficients times cosine minus imaginary coefficients times sine at phase \(2\pi(n_x x+n_y y)\) using signed unit-box coordinates.
- AthenaK requests `int((time-start)/dt_update)+1` sets at cycle start. The last zero-based index is the quotient truncated toward zero for active times. JathenAX precomputes every intermediate set. A direct jump from index 2800 to 2815 gave exactly the same field as sequential generation.

| AthenaK replay vs. JathenAX | Max absolute error | Relative L2 | Correlation |
|---|---:|---:|---:|
| 1,024 uniforms | 0 | 0 | 1 |
| 657,440 Gaussian values | 5.56e−14 | 1.37e−16 | 1 |
| Coefficients 0–2934 together | 5.77e−15 | 1.16e−15 | 1 |
| Coefficients at 2800 | 2.89e−15 | 1.21e−15 | 1 |
| 135 raw fields, worst per-update metrics | 2.66e−14 | 1.32e−15 | ≥0.9999999999999996 |

**Historical DNS evidence.** At nine exact snapshot/history coincidences from 21 to 45, the recorded force work and force enstrophy input refer to the cycle just completed. At the initial snapshot, subtracting its completed timestep 5.597922034846054e−5 gives **2799** as the last applied index. The next cycle begins above 21 and requests **2800**. That distinction also explains why the archived history cannot be taken as the next kick.

I projected the full native fields onto the relevant plane waves. For candidate mean-removed raw forcing \(z\), I predicted the recorded enstrophy input from the measured work times \(\langle z\cdot\mathrm{curl}\,\mathrm{curl}\,u\rangle/\langle m\cdot z\rangle\). This cancels the unknown multiplier. The calculation uses AthenaK's centered-difference sine symbol, with post-step density as a proxy for the unavailable cycle-start mean removal. At label 21 it predicts **20.8290011861**, compared with **20.8290011856** recorded. The worst relative discrepancy across nine samples is **2.22e−11**. Going one update ahead gives at least **1.53e−3** error. These independent scalar diagnostics strongly support the reconstructed historical phase. They cannot uniquely identify every original coefficient or prove bitwise equality of saved RNG states.

**Internal clock and defect.** Absolute and shifted tables match exactly through index 6000. The shifted and absolute clocks agree at all 409 CPU probes, including representable neighbors of 135 boundaries. Both coefficient and raw-field maximum and relative differences are zero. The production baseline agrees at every one of 278 cycle starts. The reset control at restart gives relative L2 1.544 and correlation −0.0284 for coefficients, and 1.690 and −0.0291 for raw fields.

Before the fix, XLA could multiply by a pre-rounded reciprocal of the static update interval. At `21.014999999999997` this selected 2802 instead of 2801. The original expression disagreed with division at 27 probes and zero actual cycle starts in the five logged runs. The [regression failed before the change](results/regression_before.txt). A single `jax.lax.optimization_barrier` on the interval in [update_force](../../jathenax/forcing.py) preserves the division. The helper's time translation, stochastic process and integration scheme are unchanged. All 31 tests passed.

[Source comparison](results/athenak_raw.csv) · [Clock probes](results/clock.csv) · [Historical diagnostics](results/dns_history.csv) · [Reset series](results/reset_by_update.csv) · [Forcing figure](figures/forcing.png)

## 4. Normalization and the first step

The first unrestricted timestep matches AthenaK exactly at **0.0036280108429808024**. The following values isolate changes in the input state, timestep and sampling. The fine proxy uses the stored 4096² snapshot, index 2800 and the last completed DNS timestep as an estimate. Its next actual timestep and accelerator reductions were unavailable.

| State and sampling | Removed x mean | Removed y mean | Multiplier |
|---|---:|---:|---:|
| Fine-grid proxy | −0.0317434 | 0.0117447 | 0.0759189 |
| Coarse initial state, center samples, fine timestep | −0.0315580 | 0.0116306 | 0.0763500 |
| Coarse initial state, center samples, coarse timestep | −0.0315580 | 0.0116306 | 0.0757106 |
| Coarse initial state, fine force averaged over cells | −0.0313737 | 0.0115137 | 0.0761405 |
| JathenAX after hydro and drag | −0.0316099 | 0.0110493 | 0.0764104 |

The exact discrete fine-center box average multiplies each mode by \(\prod_{d=x,y}\mathrm{sinc}(n_d/64)/\mathrm{sinc}(n_d/4096)\), using normalized sinc. Direct sums of 64 phases per direction confirmed this factor. The box-averaged raw force differs from the center samples by **0.626%** relative L2. The estimated averaged fine acceleration differs from the coarse cycle-start acceleration by 0.364%. With identical inputs and timestep the two codes' normalized accelerations agree to 1.10e−15 relative L2. Comparing the accelerations at their actual, different normalization stages gives 0.924% instead.

I measured each JathenAX impulse by differencing momentum before and after the final kick, then computed its kinetic-energy change independently and checked
\[
\Delta K=\langle m\cdot a\,\Delta t+\tfrac12\rho |a|^2\Delta t^2\rangle
         =0.03703705\,\Delta t .
\]
For the first unrestricted step, raw and applied acceleration RMS are 5.52720 and 0.422343, momentum-impulse RMS is 0.00152260 and injected energy is 0.000134370819. Across the five logged runs, maximum energy error was 2.98e−19, power error 9.02e−17 and absolute mean momentum impulse per component 6.64e−19.

An independent unforced AthenaK step including drag matched the JathenAX pre-kick state within **4.44e−16**. Solving the quadratic independently on that state and adding one kick reproduced the JathenAX result within **4.44e−16**. The original stage-forced AthenaK first step differs by **1.40e−4** maximum, or **3.21e−5** relative L2. Replaying its forcing schedule in a diagnostic JathenAX step reduced that maximum to **4.44e−16**. The historical driver normalized once at cycle start, then used changing RK stage densities. Its later stage impulses can have nonzero means. Its history work is an instantaneous diagnostic. The single-kick identity applies to the JathenAX kick and to the hypothetical whole-step kick on AthenaK's normalization state.

[Normalization results](results/forcing.json) · [Stage replay](results/splitting.json) · [Timestep and kick residuals](figures/budgets.png)

## 5. Restart trajectory and interruption controls

The public helper intentionally rejects equal times. The zero-evolution check captured its conserved state immediately before advancing. The conversion error was exactly zero. Read-only callbacks recorded production loop values and pre-floor RK states. The uninstrumented baseline was identical. The standalone single-step end was rounded down one representable value to avoid a spurious extra cycle. The independent step comparison above uses the unrestricted baseline step.

| Case | Actual end | Steps | Last index | Resolved KE | Mass-weighted Mach |
|---|---:|---:|---:|---:|---:|
| Initial | 21.000000425088327 | 0 | — | 0.05500520 | 0.331678 |
| Single step | 21.003628435931304 | 1 | 2800 | 0.05499149 | 0.331637 |
| +0.01 | 21.01000042508833 | 3 | 2800 | 0.05497279 | 0.331580 |
| +0.1 | 21.10000042508833 | 28 | 2813 | 0.05479736 | 0.331051 |
| +1 | 22.000000425088327 | 278 | 2933 | 0.05351810 | 0.327164 |
| Absolute 22 | 22.0 | 278 | 2933 | 0.05351811 | 0.327164 |

All endpoints were reached exactly in solver precision. The +0.01 case crosses the first update boundary **during** step three. Step four of the longer runs first uses 2801 at 21.01089326777346. Minimum pre-recovery stage density was 0.704096. There were no nonfinite stages or density-floor activations. H200 float64 agreed with CPU to **3.22e−15** maximum over all five endpoints, with zero errors in 405 boundary probes. CPU and GPU used Python 3.12.15, JAX/jaxlib 0.12.0.1 and NumPy 2.5.4. The H200 driver was 610.43.02. Other precisions were outside the tested production configuration.

The one-unit run injected 0.03703705. Net forcing impulses were −5.42e−19 and −3.04e−18. Mass drift was zero at the endpoint. Mean momenta changed by +1.70e−8 and +2.15e−8, consistent with linear drag on the initial residual momentum. KE changed by −0.00148710. Integrated drag and physical viscous losses were approximately 0.0360445 and 0.00007813. These use endpoint drag and third-stage input viscous face-flux work as quadratures. Pressure work, numerical losses and integration error remain in the balance. Enstrophy uses one half the mean squared centered curl.

| Interruption | Cycle | Time | Max Δdt | First state max error | Final state max error | Fixed-dt final max error |
|---|---:|---:|---:|---:|---:|---:|
| Middle | 137 | 21.498564049242788 | 2.83e−15 | 7.94e−15 | 3.57e−15 | 2.05e−15 |
| Near OU boundary | 159 | 21.577503986518796 | 3.05e−15 | 9.83e−15 | 3.77e−15 | 2.96e−15 |

Both prefixes were saved and loaded from disk. The second split is 3.99e−6 past a boundary. Both had zero index mismatches and exactly identical raw fields. Every integrated budget difference was below 1.4e−17. Representing the split as an absolute time shortened the prefix by at most 3.00e−15. A second replay from the exact saved continuous state used the original times and timesteps. Small arithmetic differences remain at roundoff.

The helper resets previous dt to infinity. Neither split activated the twofold growth cap. A synthetic previous dt of 0.0004535014 would constrain the next step to 0.0009070027, while a fresh start selects 0.0036280108. A restart after a deliberately tiny terminal step can therefore change the trajectory. Use full-step checkpoints or carry the previous dt and original clock for strict trajectory replay.

[Run records](results/restart.json) · [Every step](results/steps.csv) · [Middle split](results/split_middle.csv) · [Near-boundary split](results/split_near.csv) · [Hardware](results/hardware.json)

## 6. Filtered DNS comparison

All 24 later native states were independently filtered. Each forecast started from the same initial state and stopped at its target header time, without inserting intermediate output clips. Reusing the complete precomputed OU table was checked against an ordinary helper call at the first target. The archive contains no spatial snapshots at 21.01, 21.05, 21.1, 21.25 or 21.5. History diagnostics cannot supply those missing maps.

| Field at 22.00000307881121 | Relative L2 | Spatial correlation | Correlation with reset forcing |
|---|---:|---:|---:|
| Density | 0.00752 | 0.9943 | 0.0945 |
| Favre x velocity | 0.0875 | 0.9962 | 0.1633 |
| Favre y velocity | 0.0930 | 0.9957 | 0.5024 |
| x momentum | 0.0902 | 0.9960 | 0.1858 |
| y momentum | 0.0949 | 0.9955 | 0.5094 |
| Vorticity | 0.2006 | 0.9797 | 0.2136 |
| Divergence | 0.5750 | 0.8203 | 0.1070 |
| KE density | 0.0893 | 0.9917 | 0.0987 |

At this first target JathenAX has 1.88% less resolved KE. The reset trajectory still has a similar Mach number, 0.329, despite poor spatial agreement. Global energy alone is a weak synchronization test. Density L2 includes its mean. Pearson correlations are centered. All field errors divide by the reference norm.

The spectra sum squared forward-normalized FFT coefficients in rounded integer shells after removing means. Longitudinal and transverse projections separate compressive and solenoidal power. The plots use complete shells 1–31. CSVs retain all shells. The four relative spectral L2 errors at label 22 are 0.0513, 0.0269, 0.0268 and 0.0254 for density, velocity, solenoidal and compressive power. These totals hide substantial small-scale errors. At shell 31 compressive power reaches **7.04 times** the filtered DNS value, while at shell 16 it is 0.50 times the reference.

Over labels 22–45 the mean resolved KE is 0.052279 versus 0.054796 in the filtered DNS, a 4.59% deficit. Mean enstrophy is 24.12 versus 26.15, a 7.77% deficit. Mass-weighted Mach stays between 0.321 and 0.327. By 45, velocity correlations fall to 0.258 and 0.224. The unclosed run is stable and physically plausible at large scales, with clear spectral and derivative biases. Missing exact SGS stresses, numerical transport, different forcing sampling, normalization and stage splitting all contribute plausible errors. Their long-time contributions cannot be separated from chaotic growth using this one realization.

[First forecast](figures/forecast.png) · [Spectra](figures/spectra.png) · [Evolution](figures/evolution.png) · [Errors at all times](results/dns_comparison.csv) · [Global history](results/evolution.csv)

## 7. SGS workflow

At +0.1 the zero predictor matched the unclosed result within 1.12e−15. It received 84 calls in 28 RK3 steps. Inputs at all three first-step stages matched recovered primitives within 2.22e−16. A manufactured periodic tensor with distinct harmonics verified the `xx,xy,yy` ordering, face averaging and negative divergence, including the seams, within 1.13e−16. Smagorinsky with \(C_s=0.2\) and width 1/64 reduced KE from 0.0547974 to 0.0543657. The example constant-viscosity predictor gave 0.0506951. The evaluator also loaded an explicit synthetic scalar checkpoint and reproduced the stand-in's default forecast.

The student adapter must restore its own normalization, map `[64,64,3]` density and Favre velocities to the expected layout and return physical density-weighted stresses. Its learned convention, units, normalization, cell-width use and actual stability remain untested. No training or parameter updates were performed.

[SGS tests](results/sgs.json) · [Direct evaluation example](results/offline_example.csv) · [Forecast example](results/forecast_example.json)

## Practical answers

1. **Use the existing snapshot?** Yes. Use the exact timestamp, coarse density and density times Favre velocity, and the supplied deck.
2. **Earlier snapshots?** No. The deterministic OU sequence can be replayed from the seed and driving settings.
3. **Original restart files?** They are unnecessary here. They would allow direct inspection of the historical RNG and amplitudes and would be valuable for a bitwise native continuation audit.
4. **New JathenAX DNS?** No for this offline objective. A same-code reference would help isolate discretization and splitting effects in a different study.
5. **Remaining limitations?** Native float32 output, sparse spatial cadence, missing SGS stresses, different kick timing and normalization, finite-resolution spectral bias and eventual decorrelation limit trajectory claims.
6. **Production commands?** Use the [tested commands and model contract](README.md#run-offline-evaluation). For direct offline scoring run `"$v/cpu.sh" "$module" --model "$ADAPTER" --weights "$CHECKPOINT" --times 21 22 --output "$out/offline"` after the documented setup. The forecast is optional. Honor the actual training split.

## Final assessment

| Question | Verdict | Supporting evidence |
|---|---|---|
| Is the existing coarsened initial state correct? | PASS | Density exact, maximum initial conserved error 3.33e−16. |
| Does JathenAX reproduce the original AthenaK random sequence? | PASS | Pinned source replay, 657,440 Gaussian draws and 2,935 coefficient sets. Historical RNG bytes unavailable. |
| Are the OU coefficients synchronized at the restart time? | PASS | Index 2800, coefficient relative L2 1.21e−15. Completed cycle used 2799. |
| Does forcing synchronization persist after restarting? | PASS | All 278 baseline starts, 135 independent raw fields and nine historical projections agree. |
| Is the energy injection normalization correct? | PASS | Maximum single-kick energy residual 2.98e−19. Historical RK stage application differs. |
| Is the first hydrodynamic step correct? | PASS | Unforced hydrodynamics, independent final kick and separate stage replay each agree within 4.44e−16. |
| Does the controlled restart equivalence test pass? | PASS | Both splits agree within 3.78e−15 at the endpoint. Growth limiter inactive. |
| Is the subsequent coarse evolution physically reasonable? | PASS | Stable large-scale evolution through 45, with quantified energy and small-scale biases. |
| Does the SGS interface work correctly after restarting? | PASS | Correct stage calls, zero predictor, manufactured stress, Smagorinsky and example adapter. |
| Is the workflow ready for offline SGS model evaluation? | PASS | Frozen evaluation and optional forecasts exercised. The student's individual model is **UNVERIFIED**. |
