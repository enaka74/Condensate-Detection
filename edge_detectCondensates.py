#!/usr/bin/env python3
"""Backward-compatible ND2 entry point: condensate detection with watershed."""

import sys

from condensate_detection import main


if __name__ == "__main__":
    raise SystemExit(main(["--watershed", *sys.argv[1:]]))
