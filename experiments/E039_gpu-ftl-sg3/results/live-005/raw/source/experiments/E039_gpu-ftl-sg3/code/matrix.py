"""Compatibility entry for the original E039 matrix and residual receipts."""
from pathlib import Path
import sys
from replay import main

if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2])
