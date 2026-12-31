"""Compile the real HBF kernel, exercise a matched 3D-ICE binary, and verify heat diffusion."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

from ice_reference import ice_column

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PS = 10**12
AREA = 1e-4
HEIGHT = 8e-4
K = 130.0
CV = 1.628e6
ALPHA = K / CV


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compile_probe(build, inc, name):
    probe = build / name
    subprocess.run(['c++', '-std=c++20', '-O2', '-I', str(inc), HERE / 'probe.cpp', '-o', probe], check=True)
    return probe


def run(exe, n, capacity, gv, gs, events):
    process = subprocess.run([exe, str(n), '0', str(capacity), str(gv), str(gs)], text=True,
                             input=''.join(f'{event}\n' for event in events), capture_output=True)
    if process.returncode:
        raise RuntimeError(process.stderr.strip())
    rows = [r.split() for r in process.stdout.splitlines()]
    times = [int(e.split()[1]) for e in events if e.startswith('sample ')]
    assert times == [int(r[0]) for r in rows] and all(len(r) == n+1 for r in rows)
    return [list(map(float, r[1:])) for r in rows]


def solid(layers):
    h = HEIGHT / layers
    return CV * AREA * h, K * AREA / h


def uniform(cap, n, rise):
    return [f'deposit {i} {cap * rise}' for i in range(n)]


def maxdiff(left, right):
    return max(abs(a-b) for r, s in zip(left, right, strict=True) for a, b in zip(r, s, strict=True))


def slab(n, ps, discrete):
    # Unit-temperature initial state. The continuous reference reports a cell average.
    t = ps / PS
    h = HEIGHT / n
    temperatures = [0.0] * n
    for m in range(n if discrete else 100):
        wave = (m + 0.5) * math.pi / HEIGHT
        if discrete:
            shape = [math.sin(wave * (i+0.5) * h) for i in range(n)]
            amplitude = sum(shape) / sum(x*x for x in shape)
            rate = 4 * ALPHA / h**2 * math.sin(wave * h/2)**2
        else:
            shape = [(math.cos(wave*i*h) - math.cos(wave*(i+1)*h)) / (h*wave) for i in range(n)]
            amplitude = 2 / (HEIGHT * wave)
            rate = ALPHA * wave**2
        decay = math.exp(-rate * t)
        for i in range(n):
            temperatures[i] += amplitude * shape[i] * decay
    return temperatures


def diffusion(probe, n):
    cap, gv = solid(n)
    ps = round(0.1 * HEIGHT**2 / ALPHA * PS)
    (row,) = run(probe, n, cap, gv, 2*gv, uniform(cap, n, 1) + [f'sample {ps}'])
    discrete_error = maxdiff([row], [slab(n, ps, True)])
    continuum_error = maxdiff([row], [slab(n, ps, False)])
    shape = [math.sin((i+0.5)*math.pi/(2*n)) for i in range(n)]
    one_mode = [f'deposit {i} {cap*x}' for i, x in enumerate(shape)]
    one = run(probe, n, cap, gv, 2*gv, one_mode + [f'sample {ps}', f'sample {2*ps}'])
    alpha_from_cooling = (math.log(sum(one[0])/sum(one[1])) / (ps/PS) *
                          (HEIGHT/n)**2 / (4*math.sin(math.pi/(4*n))**2))
    assert all(a < b for a, b in zip(row, row[1:]))
    assert discrete_error < 2e-13 and abs(alpha_from_cooling/ALPHA - 1) < 1e-12
    return dict(layers=n, elapsed_ps=ps, sink_nearest_K=row[0], insulated_end_K=row[-1],
                discrete_max_error_K=discrete_error, continuum_cell_average_max_error_K=continuum_error,
                recovered_diffusivity_m2_s=alpha_from_cooling)


def energy(probe):
    # The equal-length Simpson panels start and end exactly on picosecond ticks.
    n, panels, final_ps = 16, 4096, 1_024_000_000
    cap, gv = solid(n)
    gs = 2*gv
    initial = cap * n
    times = [i*(final_ps//panels) for i in range(panels+1)]
    p = 12.5
    events = uniform(cap, n, 1) + [f'power {n-1} {p}'] + [f'sample {t}' for t in times]
    rows = run(probe, n, cap, gv, gs, events)
    lost = gs * (times[1]/PS) / 3 * sum(row[0]*(1 if i in (0,panels) else (4 if i % 2 else 2))
                                         for i, row in enumerate(rows))
    final = cap * sum(rows[-1])
    applied = (final_ps/PS) * p
    residual = initial + applied - lost - final
    assert abs(residual) < initial * 1e-9
    return dict(initial_J=initial, applied_J=applied, sink_integral_J=lost, final_stored_J=final,
                balance_error_J=residual, quadrature_panels=panels, final_ps=final_ps)


def identifiability(probe):
    n = 8
    cap, gv, gs = 0.002, 1.25, 2.0
    def scaled(scale):
        events = [f'power 7 {8 * scale}', f'deposit 3 {0.02 * scale}', 'sample 30000000',
                  'sample 4000000000', f'power 7 {0.75 * scale}', 'sample 30000000000']
        return run(probe, n, cap*scale, gv*scale, gs*scale, events)
    scale_error = maxdiff(scaled(1), scaled(8))
    # One watt enters the far end. The same total resistance is split
    # differently between attachment to the sink and internal die interfaces.
    ends = []
    for gv, gs in [(2, 1), (3.5, 0.4)]:
        transient, steady = run(probe, n, cap, gv, gs, ['power 7 1', 'sample 3000000000', f'sample {1000*PS}'])
        ends.append(dict(gv_W_K=gv, gs_W_K=gs, sink_nearest_steady_K=steady[0],
                         far_steady_K=steady[-1], far_3ms_K=transient[-1]))
    assert scale_error < 1e-13 and abs(ends[0]['far_steady_K'] - ends[1]['far_steady_K']) < 1e-13
    return dict(simultaneous_scale_factor=8, all_layer_max_diff_K=scale_error, far_steady_degeneracy=ends)


def extremes(probe, baseline):
    result = []
    n, cap, watts = 16, 1e-6, 1e-6
    for gv, gs in [(1e6,1e-6), (1e-6,1e6)]:
        events = [f'power {n-1} {watts}', f'sample {86400*PS}']
        expected = [watts*(1/gs + i/gv) for i in range(n)]
        (steady,) = run(probe, n, cap, gv, gs, events)
        error = max(abs(x/y-1) for x,y in zip(steady, expected))
        assert error < 1e-10
        try:
            run(baseline, n, cap, gv, gs, events)
        except RuntimeError as failure:
            reason = str(failure)
        else:
            reason = 'accepted on this toolchain'
        # Exact transient reference from the matrix exponential at high precision.
        from stiff_reference import far_heater
        times = ([1, round(n*cap/gs*PS)] if gv > gs else
                 [round(cap/gv*PS), round((n-1)**2*cap/gv*PS)])
        transient = run(probe, n, cap, gv, gs, [f'power {n-1} {watts}'] + [f'sample {t}' for t in times])
        oracle = [far_heater(n, cap, gv, gs, watts, t) for t in times]
        transient_error = maxdiff(transient, oracle)
        assert transient_error < 1e-11
        result.append(dict(gv_W_K=gv, gs_W_K=gs, baseline=reason, far_steady_K=steady[-1],
                           sink_nearest_steady_K=steady[0], max_layer_relative_steady_error=error,
                           transient_times_ps=times, max_layer_transient_error_K=transient_error))
    return result


def cross_ice(probe, exe, build):
    tests = []
    for n in (4, 16):
        cap, gv = solid(n)
        events = uniform(cap, n, 20) + [f'sample {i*1_000_000_000}' for i in range(1, 11)]
        target = run(probe, n, cap, gv, gv, events)
        errors = []
        for step in (8, 2, 0.5):
            observed = ice_column(exe, build / f'ice-{n}-{step}', n, step)
            error = maxdiff(target, observed)
            errors.append(error)
            tests.append(dict(layers=n, step_us=step, max_all_slots_layers_error_K=error,
                              first_slot_near_far_K=[observed[0][0], observed[0][-1]]))
        assert errors[0] > errors[1] > errors[2] and errors[-1] < 0.003
    return tests


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--build', type=Path, default=ROOT/'build/hbf-ftl-audit/thermal-diffusion')
    ap.add_argument('--ice', type=Path, required=True, help='3D-ICE-Emulator from the unmodified 3.1 source')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    build = args.build.resolve()
    build.mkdir(exist_ok=True, parents=True)
    fixed = compile_probe(build, ROOT/'src', 'probe')
    inc = build/'baseline'
    inc.mkdir(exist_ok=True)
    header = 'hbf_stack_thermal.hpp'
    subprocess.run(['patch', '--silent', '-o', inc/header, ROOT/'src'/header, HERE/'baseline.patch'], check=True)
    assert digest(inc/header) == 'b85637ee3abbd60a8a5eb8b56dc5fe2b293346d5dab01d56410c0e3d0c30c59a'
    baseline = compile_probe(build, inc, 'old-probe')
    meshes = [diffusion(fixed, n) for n in (2, 4, 8, 16)]
    errors = [m['continuum_cell_average_max_error_K'] for m in meshes]
    reduction = [a/b for a,b in zip(errors, errors[1:])]
    assert all(r > 3.4 for r in reduction[1:])
    result = dict(header_sha256=digest(ROOT/'src'/header), pre_fix_header_sha256=digest(inc/header),
                  compiler=subprocess.check_output(['c++','--version'],text=True).splitlines()[0],
                  ice_commit='e215fdbf57502740eef77f6393a0ec22b20ab4cb',
                  ice_binary_sha256=digest(args.ice), geometry_m2_m=[AREA,HEIGHT],
                  k_W_mK=K, Cv_J_m3K=CV, imposed_diffusivity_m2_s=ALPHA,
                  slab=meshes, continuum_error_reduction_per_doubling=reduction,
                  energy=energy(fixed), identifiability=identifiability(fixed),
                  extremes=extremes(fixed, baseline),
                  epfl_3dice=cross_ice(fixed, args.ice.resolve(), build))
    args.out.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
