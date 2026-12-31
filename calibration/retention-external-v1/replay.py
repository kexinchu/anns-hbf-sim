"""Measure the server's patrol clock against published temperatures and times."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


HOUR_PS = 3_600 * 10**12
JESD_WEEKS = {25: 101, 30: 50, 35: 25, 40: 13, 45: 7, 50: 4, 55: 2}
BAKE_HOURS = {60: 97.65, 80: 11.16, 100: 1.61}
PAPER = "https://www.hotstorage.org/2021/2021-slides/How_the_Common-SLIDES-LIQiao.pdf"
SLIDES_SHA256 = "31b40dfaeca95836008ba124d413db0d78540f2847297bfc638d0b92a61016cc"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def first_notice(server, root, reference_c, reference_hours, operating_c, energy_mev):
    trace = root / "events"
    trace.unlink(missing_ok=True)
    command = [str(server), str(root / "pages"), "--ftl", "0", "1", "1", "4000000",
               "75000000", "2000000000", "--retention",
               str(round(reference_hours * HOUR_PS)), str(reference_c * 1000), str(energy_mev)]
    # A fixed observation horizon covers all cases. The first RET-DUE is the
    # measurement, independent of the paper's expected arrival time.
    protocol = f"TEMP 0 0 {operating_c * 1000}\nWAIT {160 * HOUR_PS - 1}\nDRAIN\nRET\nQUIT\n"
    env = {k: v for k, v in os.environ.items() if not k.startswith("HBF_")}
    result = subprocess.run(command, input=protocol, env={**env, "HBF_FTL_TRACE": str(trace)},
                            capture_output=True, text=True, check=True, timeout=15)
    notices = [row.split() for row in trace.read_text().splitlines() if row.startswith("RET-DUE ")]
    counts = next(row for row in result.stdout.splitlines() if row.startswith("RET ")).split()
    assert notices and all(line[:3] == ["RET-DUE", "0", "0"] for line in notices)
    assert list(map(int, counts[1:])) == [len(notices), len(notices), 0, 0]
    return int(notices[0][3])


def timing_curve(server, root, source, reference_c, energy_mev):
    rows = []
    for temperature, published in source.items():
        tick = first_notice(server, root, reference_c, source[reference_c], temperature, energy_mev)
        model = tick / HOUR_PS
        rows.append(dict(temperature_c=temperature, published=published, first_notice_ps=tick,
                         model=model, relative_error=model / published - 1))
    return rows


def digitize(slides, root):
    if sha256(slides) != SLIDES_SHA256:
        raise ValueError("Expected the original HotStorage 2021 slide PDF")
    image = root / "page9"
    subprocess.run(["pdftoppm", "-f", "9", "-l", "9", "-scale-to", "1600", "-singlefile",
                    str(slides), str(image)], check=True)
    with image.with_suffix(".ppm").open("rb") as ppm:
        assert (ppm.readline(), ppm.readline(), ppm.readline()) == (b"P6\n", b"1600 900\n", b"255\n")
        pixels = ppm.read()
    # Slide 9, third bar group (3k P/E), 25 C blue, 80 C green. The labels
    # and legend lie above the bars. Scan upward from the bottom of each bar.
    def top(x, rgb):
        y = 671
        while y >= 387:
            i = 3 * (1600 * y + x)
            if pixels[i:i + 3] != bytes(rgb):
                break
            y -= 1
        assert 387 < y < 671
        return y + 1

    result = {}
    for device, x_cold, x_hot, axis_max in (
        ("charge_trap", 507, 542, .0035), ("floating_gate", 1185, 1221, .0008),
    ):
        cold = 673 - top(x_cold, (79, 129, 189))
        hot = 673 - top(x_hot, (155, 187, 89))
        result[device] = dict(cold_height_px=cold, hot_height_px=hot,
                              rber_25c_one_year=cold * axis_max / 286,
                              rber_80c_bake=hot * axis_max / 286,
                              cold_to_hot_ratio=cold / hot,
                              ratio_with_2px_per_bar=[(cold - 2) / (hot + 2), (cold + 2) / (hot - 2)])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path)
    parser.add_argument("slides", type=Path, help=PAPER)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    server = args.server.resolve()
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        (root / "pages").write_text("0\n")
        jedec = timing_curve(server, root, JESD_WEEKS, 40, 1100)
        bake = timing_curve(server, root, BAKE_HOURS, 80, 1100)
        sensitivity = timing_curve(server, root, BAKE_HOURS, 80, 1040)
        rber = digitize(args.slides.resolve(), root)
    assert all(round(row["model"]) == row["published"] for row in jedec)
    assert max(abs(row["relative_error"]) for row in bake) < .005
    assert min(row["ratio_with_2px_per_bar"][0] for row in rber.values()) > 2.5
    report = dict(server_sha256=sha256(server), hotstorage_slide_sha256=SLIDES_SHA256,
                  jedec_scaled_hours_per_published_week=1, jedec_1100_mev=jedec,
                  bake_actual_hours_1100_mev=bake, bake_actual_hours_1040_mev=sensitivity,
                  published_rber_pe3000_digitized=rber, hbf_silicon_calibrated=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
