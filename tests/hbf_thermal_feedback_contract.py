"""Independent integration checks for sampled retention age and physical NAND heat."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile


def simulate(binary, root, pages, layers, ambient, step, power, sense, life, commands):
    profile = root / "profile"
    profile.write_text(f"layers {layers} ambient_mC {ambient} capacity_nJ_per_K 1000 "
                       f"vertical_uW_per_K 1000 sink_uW_per_K 1000 sample_ps {step} "
                       f"sense_pJ {sense} program_pJ 0 erase_pJ 0 "
                       "lane_layers " + " ".join(str(l % layers) for l in range(4)) +
                       " layer_power_uW " + " ".join(map(str, power)) + "\n")
    image = root / "pages"
    image.write_text("\n".join(map(str, pages)) + "\n")
    trace = root / "trace"
    argv = [str(binary), str(image), "--ftl", "0", "2", "2", "2720000", "20000000",
            "100000000", "--pool", "1", "--retention", str(life), "85000", "1040",
            "--thermal-profile", str(profile), "--retention-thermal", "sampled"]
    env = {k: v for k, v in os.environ.items() if not k.startswith("HBF_PAYLOAD_")}
    p = subprocess.run(argv, input="\n".join([*commands, "QUIT", ""]), capture_output=True,
                       text=True, timeout=30, env={**env, "HBF_FTL_TRACE": str(trace)})
    assert p.returncode == 0, p.stderr
    return [line.split() for line in p.stdout.splitlines()], [line.split() for line in trace.read_text().splitlines()]


def rate(t):
    # One die, a 20 mW step across 1 mW/K, C/G = 1 ms.
    kelvin = 273.15 + 75 + 20 * (-math.expm1(-t / 1e9))
    return math.exp(1.040 / 8.617333262145e-5 * (1 / 358.15 - 1 / kelvin))


def integrated_age(root, binary):
    life = 4_000_000_000
    steps = (200_000_000, 50_000_000, 12_500_000)
    def deadline(dt):
        age, t = 0., 0
        while age + dt * rate(t) < life:
            age += dt * rate(t)
            t += dt
        return t + math.ceil((life - age) / rate(t))
    reference = deadline(20_000)  # independent fine-grid quadrature
    notices = []
    for step in steps:
        rows, trace = simulate(binary, root, [0], 1, 75000, step, [20000], 0, life,
                               ["WAIT 3999999999", "DRAIN", "RET"])
        due = next(int(row[3]) for row in trace if row[0] == "RET-DUE")
        assert abs(due - deadline(step)) <= 1, (step, due, deadline(step))
        assert ["RET", "1", "1", "0", "0"] in rows
        notices.append(due)
    errors = [n - reference for n in notices]
    assert 0 < errors[2] < errors[1] < errors[0] and errors[2] < steps[-1]
    return dict(step_ps=steps, notices_ps=notices, fine_reference_ps=reference, errors_ps=errors)


def conducted_impulse(root, binary):
    life, step = 5_000_000_000, 10_000_000
    def run(sense):
        # WAIT starts after READ, so inspect the sample timestamp from THERM.
        rows, trace = simulate(binary, root, [0, 32], 2, 85000, step, [0, 0], sense, life,
                               ["READ rolling 1 131072 64", "WAIT 1000000000", "THERM 0", "THERM 1",
                                "WAIT 4000000000", "DRAIN", "FTL", "RET"])
        temps = [row for row in rows if row[0] == "THERM"]
        assert temps[0][2] == temps[1][2] and temps[0][4:] == ["0", "0", "0"]
        assert temps[1][4:] == ["1", "0", "0"]
        issued = next(int(row[2]) for row in trace if row[:2] == ["NAND", "sense-issue"])
        t = (int(temps[0][2]) - issued) / 1e9
        gap = math.sqrt(5)
        a, b = (3 - gap) / 2, (3 + gap) / 2
        exp_a, exp_b = math.exp(-a*t), math.exp(-b*t)
        delta = sense / 1e6  # E(pJ) / C(1000 nJ/K)
        expected = [85 + delta * (exp_a-exp_b) / gap,
                    85 + delta * ((2-a)*exp_a - (2-b)*exp_b) / gap]
        for row, temp in zip(temps, expected):
            assert abs(float(row[3]) / 1000 - temp) < 1e-8, (row, temp)
        due = {}
        for row in trace:
            if row[0] == "RET-DUE":
                due.setdefault(int(row[1]), int(row[3]))
        assert len(due) == 2
        return dict(first_notice_ps=due, sample_mc=[float(row[3]) for row in temps])
    warm, cold = run(20_000_000), run(0)
    assert cold["first_notice_ps"] == {0: life, 32: life}
    assert warm["first_notice_ps"][32] < warm["first_notice_ps"][0] < life
    return dict(warm=warm, cold=cold)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("binary", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        result = dict(continuous_reference=integrated_age(root, args.binary),
                      heat_from_sense=conducted_impulse(root, args.binary))
    print(json.dumps(result))
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")
