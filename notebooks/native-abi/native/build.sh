#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
LMP_ROOT="$(python -c 'import lammps,pathlib; print(pathlib.Path(lammps.__file__).parent)')"
mkdir -p build
NATIVE_ROOT="$(python -c 'import process_bigraph.native,pathlib; print(pathlib.Path(process_bigraph.native.__file__).parent)')"
g++ -std=c++17 -O3 -fPIC -shared lammps_module.cpp -I"$NATIVE_ROOT" -I"$LMP_ROOT/include" -L"$LMP_ROOT" -Wl,-rpath,"$LMP_ROOT" -llammps -o build/libviva_lammps.so
g++ -std=c++17 -O3 -fPIC -shared ledger_module.cpp -I"$NATIVE_ROOT" -o build/libviva_ledger.so
g++ -std=c++17 -O3 "$NATIVE_ROOT/host.cpp" -I"$NATIVE_ROOT" -ldl -o build/viva-host
