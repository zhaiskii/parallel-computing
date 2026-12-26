#!/usr/bin/env python3
"""Compare two raw binary fields of N*N doubles (standard library only).

Usage: python3 field_diff.py A.bin B.bin

Prints whether the files are bitwise identical, the number of differing cells,
and the largest absolute and relative difference. Used in Part A, question 3,
to compare the -O3 -march=native build with the -O0 build.
"""

import array
import math
import sys


def load(path: str) -> array.array:
    """Read a file of native doubles."""
    values = array.array("d")
    with open(path, "rb") as stream:
        values.frombytes(stream.read())
    return values


def main() -> None:
    """Report the differences between the two fields."""
    if len(sys.argv) != 3:
        sys.exit("usage: field_diff.py A.bin B.bin")
    a, b = load(sys.argv[1]), load(sys.argv[2])
    if len(a) != len(b):
        sys.exit(f"size mismatch: {len(a)} vs {len(b)} doubles")
    n = math.isqrt(len(a))
    differing = 0
    max_abs = 0.0
    where = -1
    max_value = 0.0
    for k, (x, y) in enumerate(zip(a, b)):
        d = abs(x - y)
        if d > 0.0:
            differing += 1
            if d > max_abs:
                max_abs, where = d, k
        max_value = max(max_value, abs(x))
    print(f"files:           {sys.argv[1]} vs {sys.argv[2]}")
    print(f"cells:           {len(a)} (N = {n})")
    print(f"identical:       {'yes' if differing == 0 else 'no'}")
    print(f"differing cells: {differing}")
    print(f"max |a - b|:     {max_abs:.6e}" + (f" at (i, j) = ({where // n}, {where % n})" if where >= 0 else ""))
    print(f"max |a|:         {max_value:.17g}")
    print(f"max rel. diff:   {(max_abs / max_value if max_value else 0.0):.6e}")


if __name__ == "__main__":
    main()
