#!/usr/bin/env python3
"""Colour the 1/8-scale change preview delta_preview.pgm (written by `ndvi --change`) and save it as PNG.
Usage: python3 delta_png.py delta_preview.pgm [delta_preview.png]
Grey level 0 is "no data on one of the dates"; level g >= 1 maps back to dNDVI = -0.5 + (g - 1) / 254."""
import sys, numpy as np
from PIL import Image
src = sys.argv[1]; dst = sys.argv[2] if len(sys.argv) > 2 else src.rsplit(".", 1)[0] + ".png"
g = np.asarray(Image.open(src), dtype=np.float32)
v = -0.5 + (g - 1.0) / 254.0
stops = np.array([-0.5, -0.2, 0.0, 0.2, 0.5])                           # dNDVI: drying (brown) to greening (green)
cols = np.array([[140, 81, 10], [223, 194, 125], [245, 245, 245], [128, 205, 193], [1, 102, 94]])
rgb = np.stack([np.interp(v, stops, cols[:, k]) for k in range(3)], axis=-1)
rgb[g == 0] = 0                                                          # no data
Image.fromarray(rgb.astype(np.uint8)).save(dst); print("wrote", dst, g.shape)
