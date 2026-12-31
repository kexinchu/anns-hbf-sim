"""Run under the shared project reservation and preserve sources and results."""
from pathlib import Path
import sys

experiment = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(experiment.parent / "E031_spann-segment-submit/code"))
from record import main

def shared_score_command(command):
    program = str((experiment / "code/gpu.py").resolve())
    return (any(str(Path(arg).resolve()) == program for arg in command) and
            "scores" in command and "--low-vram" in command and "timing" not in command)


def shared_timing_command(command):
    program = str((experiment / "code/gpu.py").resolve())
    return (any(str(Path(arg).resolve()) == program for arg in command) and
            "timing" in command and "--co-resident" in command)


if __name__ == "__main__":
    main(experiment, shared_checks={"gpu-shared-check": shared_score_command,
                                    "gpu-shared-timing": shared_timing_command})
