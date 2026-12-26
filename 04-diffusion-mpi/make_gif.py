#!/usr/bin/env python3
"""Animate the 'squares' run: python3 make_gif.py [out.gif]   (needs `make`, numpy, matplotlib, pillow)

Each frame is one ./bin/diffusion run from t = 0, so the picture shows exactly what the program computes.
"""
import subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from PIL import Image

ROOT = Path(__file__).resolve().parent
N, FRAMES, LAST = 256, 48, 30000


def frame(steps: int) -> Image.Image:
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "u.bin"
        subprocess.run(["mpirun", "--oversubscribe", "-np", "2", str(ROOT / "bin/diffusion"), f"N={N}",
                        f"steps={steps}", "D=0.1", "init=squares", f"output={raw}"],
                       check=True, stdout=subprocess.DEVNULL)
        u = np.fromfile(raw).reshape(N, N)
    rgb = colormaps["inferno"](np.sqrt(np.clip(u, 0, 1)))[..., :3]
    return Image.fromarray((rgb * 255).astype("uint8")).resize((2 * N, 2 * N), Image.BICUBIC)


steps = np.unique(np.r_[0, np.geomspace(10, LAST, FRAMES).astype(int)])
with ThreadPoolExecutor(3) as pool:
    frames = list(pool.map(frame, steps.tolist()))
out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures/diffusion.gif"
frames[0].save(out, save_all=True, append_images=frames[1:], duration=[700] + [80] * (len(frames) - 2) + [1500], loop=0)
print(out, len(frames), "frames")
