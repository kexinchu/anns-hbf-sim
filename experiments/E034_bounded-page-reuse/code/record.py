"""Archive and reserve each local E034 run using the project recorder."""
from pathlib import Path
import sys

experiment = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(experiment.parent / "E031_spann-segment-submit/code"))
from record import main

if __name__ == "__main__":
    main(experiment, archive_empty=True)
