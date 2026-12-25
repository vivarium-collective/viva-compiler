#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python}"
LMP="$("$PYTHON" -c 'import lammps,pathlib; print(pathlib.Path(lammps.__file__).parent)')"
PBG="$("$PYTHON" -c 'import process_bigraph.native,pathlib; print(pathlib.Path(process_bigraph.native.__file__).parent)')"
g++ -std=c++17 -O3 -fPIC -shared catalyst.cpp -I"$PBG" -I"$LMP/include" -L"$LMP" -Wl,-rpath,"$LMP" -llammps -o libcatalyst.so
