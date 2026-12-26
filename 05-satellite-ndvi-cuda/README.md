# 5. Kazakhstan from space: vegetation maps with CUDA

NDVI = (NIR − red) / (NIR + red) shows how green each pixel is. This program computes it for two Sentinel-2 images of
one 110 km tile in central Kazakhstan: 10980 × 10980, or 120 million pixels each.

![NDVI in June and July 2026, and the change](figures/a5_maps.png)

Between 3 June and 13 July 2026 the mean NDVI fell from 0.313 to 0.226, and the share of green pixels (NDVI > 0.4)
from 14.8% to 4.6%.

On a Colab T4:

- **The kernel takes 4.5 ms**, 55× faster than one CPU core, and matches the CPU in every bit.
- **The copies take about 200 ms**, so the whole job is only 1.1× faster. Pinned memory makes copies almost 3× faster.
- **Histogram:** one global atomic per pixel takes 74 ms; a private histogram per block takes 3 ms.
- **Precision:** a single `float` accumulator loses over 60% of the sum. The tree reduction is right to about 10⁻⁷.

## Run

```bash
pip install numpy tifffile imagecodecs
python3 get_data.py --tile 41UQQ --no-scl          # about 0.9 GB
nvcc -O3 -arch=native ndvi.cu -o ndvi
./ndvi data/41UQQ/20260713_B04.u16 data/41UQQ/20260713_B08.u16 10980 10980 1000 results.csv
python3 to_png.py ndvi_preview.pgm
```

Or open `A5_colab.ipynb` in Google Colab: it runs everything on a free GPU. `tiles.csv` lists 60 other places to try.
Contains modified Copernicus Sentinel data 2026.
