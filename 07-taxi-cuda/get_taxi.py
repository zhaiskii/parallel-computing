"""Download New York yellow-taxi trips of 2024 and convert them to the binary file that taxi.cu reads.

    python get_taxi.py 1        ->  taxi_2024-01.bin   (January, about 3 million records, 60 MB)
    python get_taxi.py year     ->  taxi_2024.bin      (all 12 months, about 41 million records, 0.8 GB)

The data are published by the NYC Taxi & Limousine Commission (TLC):
https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
One record is one trip. We keep six of its 19 fields and do no cleaning here: the cleaning is done on
the GPU, by valid() in taxi.cu.

File layout: b"TAXI", int32 version (1), int64 n, then six arrays of n values each:
    t     int32    pickup time [s] since Monday 2024-01-01 00:00 (New York local time)
    dur   float32  trip duration [s]
    dist  float32  trip distance [miles]
    fare  float32  metered fare [USD]
    zpu   int16    pickup zone (1..265, see taxi_zone_lookup.csv)
    zdo   int16    drop-off zone
"""
import os
import sys
import urllib.request

import numpy as np
import pandas as pd

URL = 'https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-{:02d}.parquet'
ZONES = 'https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv'
COLS = ['tpep_pickup_datetime', 'tpep_dropoff_datetime', 'trip_distance', 'fare_amount',
        'PULocationID', 'DOLocationID']


def fetch(url):
    name = url.rsplit('/', 1)[1]
    if not os.path.exists(name):
        print('downloading', name, flush=True)
        urllib.request.urlretrieve(url, name + '.part')
        os.rename(name + '.part', name)
    return name


def month(m):
    d = pd.read_parquet(fetch(URL.format(m)), columns=COLS)
    t0 = pd.Timestamp('2024-01-01')
    t = (d.tpep_pickup_datetime - t0).dt.total_seconds().to_numpy()
    dur = (d.tpep_dropoff_datetime - d.tpep_pickup_datetime).dt.total_seconds().to_numpy()
    return [np.clip(t, -2**31, 2**31 - 1).astype(np.int32),
            dur.astype(np.float32),
            d.trip_distance.to_numpy(np.float32),
            d.fare_amount.to_numpy(np.float32),
            d.PULocationID.to_numpy(np.int16),
            d.DOLocationID.to_numpy(np.int16)]


def write(name, months):
    cols = [month(m) for m in months]
    cols = [np.concatenate(c) for c in zip(*cols)]
    n = len(cols[0])
    with open(name, 'wb') as f:
        f.write(b'TAXI')
        f.write(np.int32(1).tobytes())
        f.write(np.int64(n).tobytes())
        for c in cols:
            f.write(c.tobytes())
    print(f'{name}: {n} records, {os.path.getsize(name) / 1e6:.0f} MB')


if __name__ == '__main__':
    fetch(ZONES)
    arg = sys.argv[1] if len(sys.argv) > 1 else '1'
    if arg == 'year':
        write('taxi_2024.bin', range(1, 13))
    else:
        write(f'taxi_2024-{int(arg):02d}.bin', [int(arg)])
