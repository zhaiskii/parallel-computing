#!/usr/bin/env python3
"""Colour an 8-bit NDVI preview (from write_pgm) and save it as PNG.
Usage: python3 to_png.py ndvi_preview.pgm [ndvi_preview.png]
Grey level g maps back to NDVI = -0.2 + 1.1 * g / 255 (the range used in write_pgm)."""
import sys, numpy as np
from PIL import Image
src = sys.argv[1]; dst = sys.argv[2] if len(sys.argv) > 2 else src.rsplit(".", 1)[0] + ".png"
g = np.asarray(Image.open(src), dtype=np.float32)
v = -0.2 + 1.1 * g / 255.0
stops = np.array([-0.2, 0.0, 0.2, 0.4, 0.6, 0.9])                      # NDVI
cols = np.array([[40, 70, 160], [150, 150, 150], [190, 160, 110], [210, 210, 90], [90, 170, 60], [10, 90, 20]])
rgb = np.stack([np.interp(v, stops, cols[:, k]) for k in range(3)], axis=-1)
rgb[g == 0] = 0                                                          # no data
Image.fromarray(rgb.astype(np.uint8)).save(dst); print("wrote", dst, g.shape)
