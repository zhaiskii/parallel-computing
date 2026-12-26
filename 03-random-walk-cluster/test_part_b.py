#!/usr/bin/env python3
"""Build and compare the serial and OpenMP programs for Part B, item 8."""

import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parent
N = 1003
ARGS = ["L=32", "x0=8", f"N={N}", "seed=12345"]


class ReproducibilityTest(unittest.TestCase):
    def test_partial_final_block(self):
        # Check the source constants so changing K cannot silently invalidate
        # the partial-block condition or change the experiment between builds.
        block_sizes = []
        for source in ("part_a.cpp", "part_b.cpp"):
            match = re.search(r"const int K\s*=\s*(\d+)\s*;",
                              (ROOT / source).read_text())
            self.assertIsNotNone(match, f"Cannot read K from {source}")
            block_sizes.append(int(match.group(1)))
        self.assertEqual(block_sizes[0], block_sizes[1])
        self.assertGreater(block_sizes[0], 0)
        self.assertNotEqual(N % block_sizes[0], 0)

        def integer_field(output, label):
            matches = re.findall(rf"^{re.escape(label)}: (\d+)$",
                                 output, re.MULTILINE)
            self.assertEqual(len(matches), 1, f"Missing/duplicate {label}:\n{output}")
            return int(matches[0])

        def run(binary, env):
            result = subprocess.run([str(binary), *ARGS], env=env,
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stderr, "", result.stderr)
            counts = (
                integer_field(result.stdout, "Right-boundary hit count (H)"),
                integer_field(result.stdout, "Total step count (tot_T)"),
            )
            self.assertTrue(0 <= counts[0] <= N)
            # Starting at x0=8 requires at least 8 steps per walk. This catches
            # missing accumulation even if both implementations have that bug.
            self.assertGreaterEqual(counts[1], 8 * N)
            return counts, result.stdout

        with tempfile.TemporaryDirectory(prefix="part-b-test-") as directory:
            build = Path(directory)
            for name in ("part_a", "part_b"):
                subprocess.run(
                    ["g++", "-O3", "-std=c++17", "-fopenmp",
                     str(ROOT / f"{name}.cpp"), "-o", str(build / name)],
                    check=True, capture_output=True, text=True, timeout=60,
                )

            for name in ("part_a", "part_b"):
                for args, expected_error in (
                    (["L=32", "x0=-1", "N=1003", "seed=12345"], "x0 must satisfy"),
                    (["L=32", "N=1003", "seed=12345"], "missing required"),
                ):
                    invalid = subprocess.run([str(build / name), *args], capture_output=True, text=True, timeout=5)
                    self.assertNotEqual(invalid.returncode, 0)
                    self.assertIn(expected_error, invalid.stderr)
                    print(f"PASS {name} argument validation: {expected_error}", flush=True)

            env = os.environ.copy()
            env.update(OMP_DYNAMIC="FALSE", OMP_THREAD_LIMIT="4")
            expected, _ = run(build / "part_a", env)
            print(f"Serial: H={expected[0]}, tot_T={expected[1]}", flush=True)
            for threads in (1, 2, 4):
                for schedule in ("static", "dynamic,1", "dynamic,2"):
                    with self.subTest(threads=threads, schedule=schedule):
                        env.update(OMP_NUM_THREADS=str(threads), OMP_SCHEDULE=schedule)
                        actual, output = run(build / "part_b", env)
                        self.assertEqual(integer_field(output, "Actual OpenMP threads"),
                                         threads)
                        self.assertEqual(actual, expected)
                        print(f"PASS threads={threads} schedule={schedule}: "
                              f"H={actual[0]}, tot_T={actual[1]}", flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
