#!/usr/bin/env bash
set -euo pipefail

# Detect condensates in up to 8 random ND2 images in the current directory.
# Add --watershed after the script name below if watershed splitting is desired.
find . -maxdepth 1 -type f -iname '*.nd2' -print0 |
  shuf -z |
  head -z -n 8 |
  xargs -0 -r -I{} python edgeDetect_noSegmentation.py "{}"
