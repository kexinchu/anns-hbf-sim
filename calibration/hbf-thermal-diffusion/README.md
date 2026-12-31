# Vertical thermal diffusion audit

This test exercises the actual C++ thermal kernel used for HBF NAND energy, die temperature, and downstream thermal and retention feedback. Three comparisons use different numerical methods. The parameters describe a uniform silicon column. Real HBF stack parameters, laterally confined hotspots, package interfaces, the sink location and per-operation energies remain unmeasured.

## EPFL 3D-ICE comparison

The external executable is the unmodified EPFL 3D-ICE 3.1 release, commit `e215fdbf57502740eef77f6393a0ec22b20ab4cb`, linked to SuperLU 4.3 and system BLAS. The compact-cell equations and the reference example's material values come from the original authors. [3D-ICE paper, §4.1, equations 4–5](https://www.epfl.ch/labs/esl/wp-content/uploads/2018/12/3D-ICE_ICCAD2010.pdf) · [EPFL source tag](https://github.com/esl-epfl/3d-ice/tree/e215fdbf57502740eef77f6393a0ec22b20ab4cb) · [EPFL material inputs](https://github.com/esl-epfl/3d-ice/blob/e215fdbf57502740eef77f6393a0ec22b20ab4cb/bin/example_transient.stk)

The column measures 10 × 10 × 0.8 mm. Each height has one lateral cell. For conductivity `k = 130 W/(m K)`, volumetric capacity `Cv = 1.628e6 J/(m³ K)`, thickness `h` and footprint `A`, the shared capacity is `C=Cv*A*h` and the conductance between centers is `Gv=k*A/h`. In 3D-ICE the first declared die `d0` touches the top sink, matching HBF layer 0. Its finite film coefficient `2k/h` in series with the half-cell resistance gives `Gs=Gv`. A zero-HTC bottom boundary and the missing lateral neighbors impose insulation. The entire column starts 20 K above a fixed 300 K ambient. Ten samples at 1–10 ms check every height. 3D-ICE prints temperatures to 0.001 K.

| Layers | Largest difference with 8 µs step | 2 µs | 0.5 µs |
|---:|---:|---:|---:|
| 4 | 0.01957 K | 0.00457 K | 0.00157 K |
| 16 | 0.02098 K | 0.00498 K | 0.00163 K |

## Analytic diffusion and heat balance

A separate Dirichlet-face test sets `Gs=2 Gv`, because the fixed-temperature surface lies half a cell from the first node. The far face remains insulated. A unit elevated initial state cools for Fourier time `(k/Cv)t/H²=0.1`. The continuous mixed-boundary sine modes have wave numbers `w=(m+1/2)π/H` and rates `(k/Cv)w²`. The comparison uses the exact mean temperature over each cell. The corresponding discrete modes have rates `4(k/Cv)sin²(wh/2)/h²`.

| Cells | Max error to the continuous cell averages | Nearest sink, ΔK | Insulated end, ΔK |
|---:|---:|---:|---:|
| 2 | 0.11855 K | 0.52316 | 0.90210 |
| 4 | 0.02764 K | 0.23415 | 0.93512 |
| 8 | 0.006499 K | 0.11263 | 0.94556 |
| 16 | 0.001624 K | 0.05589 | 0.94836 |

The maximum error to the exact discrete solution was 2.23e−16 K. Starting in the fundamental eigenmode and measuring its decay recovered the imposed diffusivity 7.98526e−5 m²/s at all four resolutions. A separate 16-cell check adds 12.5 W at the insulated end for 1.024 ms. Initial stored energy 0.13024 J plus input 0.01280 J balances 0.05274837 J lost through the sink and 0.09029163 J remaining. The residual was −7.36e−12 J using composite Simpson integration of the actual C++ sink temperature.

## Solver defect and distinguishable measurements

The original constructor rejected both 16-layer cases at opposite legal profile conductance endpoints, `1` and `10¹² µW/K`. One global Jacobi tolerance discarded small internal couplings when the sink dominated. At the other end, the diagonalized conductance lost significant digits for the near-isothermal slow mode. The repair uses each pair's diagonal scale in the Jacobi stopping criterion and obtains the modal conductance from dissipated energy across physical edges. The previous analytical resistance checks still guard the result. These endpoints stress numerical range and have no claim to represent typical HBF materials.

For both extremes, a 1 µW far-end heater gave a maximum steady-state relative temperature-rise error of 2.23e−16 over all nodes. Two transient snapshots per profile were checked against a separate 70-decimal-digit nodal matrix exponential. The largest absolute error was 1.12e−16 K. The regression is part of the existing `hbf_stack_thermal_contract` target.

Scaling `C`, `Gv`, `Gs`, every power and every impulse energy by eight produced identical temperature traces through a pulse and a load change. Absolute joule calibration needs an independent energy, power or thermal scale. Even at known far-end 1 W, two 8-layer networks with `(Gv,Gs)=(2,1)` and `(3.5,0.4) W/K` both gave a 4.5 K far-end steady rise. Their sink-nearest rises were 1.0 and 2.5 K, and far-end readings at 3 ms were 0.748 and 0.605 K. Those are concrete discriminating measurements for inferring sink and inter-die conductance. An HBF retention or throttling policy still requires measured device parameters and the sensor sampling model.

## Reproduce

Use Python 3.10+, a C++20 compiler and `patch`. Building the 3D-ICE donor also needs GCC, make, git, curl, flex, bison, m4 and Linux BLAS. On this host the three lexer/generator tools were extracted beneath the build directory from the signed Ubuntu package index. No system change was needed. From the repository root:

```sh
base="$PWD/build/hbf-ftl-audit/thermal-diffusion"
# On the archived host, locate the locally extracted tools.
if [ -d "$base/tools/usr/bin" ]; then
    export PATH="$base/tools/usr/bin:$PATH"
    export BISON_PKGDATADIR="$base/tools/usr/share/bison"
    export M4="$base/tools/usr/bin/m4"
fi
bash calibration/hbf-thermal-diffusion/build_reference.sh "$base"
python3 calibration/hbf-thermal-diffusion/audit.py \
    --build "$base" --ice "$base/3d-ice-3.1/bin/3D-ICE-Emulator" \
    --out "$base/recheck.json"
```

The audit reconstructs the old header from the reverse patch and checks its SHA-256 before compiling both probes. Each generated donor stack, floorplan, layer trace and run log is under `ice-N-step/` in the build directory. The archived result includes the compiler, both header hashes, donor binary hash and per-check maxima. A compiled binary hash can depend on the local build tools.
