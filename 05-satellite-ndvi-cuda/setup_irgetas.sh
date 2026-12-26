#!/bin/bash
# One-time setup on Irgetas (run on the login node): Python packages for get_data.py and to_png.py.
set -e
python3 -m venv ~/phys421_venv
~/phys421_venv/bin/pip install -q --upgrade pip
~/phys421_venv/bin/pip install -q numpy tifffile imagecodecs pillow
echo "OK. Use: ~/phys421_venv/bin/python get_data.py --tile 41UQQ --no-scl"
