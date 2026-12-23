#!/bin/sh
# Compile the paper to neurips_2026.pdf in this folder with Tectonic (https://tectonic-typesetting.github.io); set TECTONIC if it is not on PATH. Packages are fetched on first use.
cd "$(dirname "$0")" && "${TECTONIC:-$(command -v tectonic || echo ~/papers/.tex-env/bin/tectonic)}" -X compile neurips_2026.tex "$@"
