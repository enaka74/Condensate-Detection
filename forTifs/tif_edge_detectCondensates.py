#!/usr/bin/env python3
"""Backward-compatible TIFF entry point: condensate detection with watershed."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from condensate_detection import main


if __name__ == "__main__":
    raise SystemExit(main(["--watershed", *sys.argv[1:]]))
