"""D01.1 mock MD leaf: builds the frozen-positions provider and writes its
manifest. Drop-in stand-in for the viva-lammps native leaf, minus LAMMPS.
"""
from pathlib import Path
import subprocess
import numpy as np


def build_module(output):
    """Compile mock_md_module.cpp -> a shared library, against the process-bigraph ABI."""
    import process_bigraph.native as abi
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).with_name("mock_md_module.cpp")
    subprocess.run(
        ["g++", "-std=c++17", "-O3", "-fPIC", "-shared", str(src),
         "-I", str(Path(abi.__file__).parent), "-o", str(output)],
        check=True)
    return output


def prepare_manifest(path, *, positions, types):
    """Write the frozen MD manifest: `md <n> <x y type>...`."""
    positions = np.asarray(positions, dtype=float)
    types = np.asarray(types, dtype=np.int64)
    n = len(types)
    if positions.shape != (n, 2) or n < 1:
        raise ValueError("invalid mock MD positions/types")
    path = Path(path).resolve()
    body = " ".join(f"{x:.17g} {y:.17g} {int(t)}" for (x, y), t in zip(positions, types))
    path.write_text(f"md {n} {body}\n")
    return path
