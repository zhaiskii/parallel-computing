"""Step 11: run from the repository with Python + matplotlib and g++ installed."""
from pathlib import Path
import csv
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import tempfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results' / 'step11'
FIGURES = ROOT / 'figures'
FLAGS = ['-O3', '-std=c++17', '-fopenmp']
L, X0, K, SEED = 128, 64, 64, 12345
REPETITIONS = 3


def save_csv(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def field(output, label, convert=float):
    match = re.search(r'^' + re.escape(label) + r':\s*(\S+)\s*$', output, re.MULTILINE)
    if not match:
        raise ValueError(f'Missing {label}: {output}')
    return convert(match.group(1))


def benchmark():
    RESULTS.mkdir(parents=True, exist_ok=True)
    available = sorted(os.sched_getaffinity(0))
    maximum = len(available)
    counts = []
    m = 1
    while m <= maximum:
        counts.append(m)
        m *= 2
    if counts[-1] != maximum:
        counts.append(maximum)
    topology = subprocess.check_output(['lscpu', '-p=CPU,CORE,SOCKET'], text=True)
    cores = set()
    all_cores = set()
    for line in topology.splitlines():
        if line.startswith('#'):
            continue
        cpu, core, socket = map(int, line.split(','))
        all_cores.add((socket, core))
        if cpu in available:
            cores.add((socket, core))
    cpu_info = subprocess.check_output(['lscpu'], text=True)
    (RESULTS / 'lscpu.txt').write_text(cpu_info)
    # Explicit placement makes thread placement reproducible across runs.
    # Remove inherited OpenMP/GNU affinity overrides before applying these settings.
    env = {key: val for key, val in os.environ.items()
           if not key.startswith(('OMP_', 'GOMP_'))}
    settings = dict(OMP_DYNAMIC='FALSE', OMP_SCHEDULE='static',
                    OMP_THREAD_LIMIT=str(maximum), OMP_PROC_BIND='spread', OMP_PLACES='cores')
    env.update(settings)
    metadata = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),
                    L=L, x0=X0, K=K, seed=SEED, repetitions=REPETITIONS,
                    thread_counts=counts, available_logical_cpus=available,
                    physical_cores=len(all_cores), available_physical_cores=len(cores),
                    cpu_model=next(line.split(':', 1)[1].strip() for line in cpu_info.splitlines()
                                   if line.startswith('Model name:')),
                    os=platform.platform(), os_release=platform.freedesktop_os_release(),
                    compiler=subprocess.check_output(['g++', '--version'], text=True).splitlines()[0],
                    compiler_flags=FLAGS, environment=settings,
                    OMP_NUM_THREADS='set to the requested m for each run; 1 for serial',
                    warmup='One separate process per configuration, discarded before three measured processes; each process initializes all RNGs and accumulators anew.',
                    timing='Program omp_get_wtime interval; minimum of three measured runs.',
                    source_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                   for name in ('part_a.cpp', 'part_b.cpp')},
                    load_average_before=os.getloadavg(),
                    build_commands=[f'g++ {" ".join(FLAGS)} {name}.cpp -o <temporary-directory>/{name}'
                                    for name in ('part_a', 'part_b')])
    for source in ('part_a.cpp', 'part_b.cpp'):
        assert re.search(r'const int K\s*=\s*64\s*;', (ROOT / source).read_text()), source
    pilots, runs = [], []
    with tempfile.TemporaryDirectory(prefix='phys421-step11-') as temp:
        binaries = {name: Path(temp) / name for name in ('part_a', 'part_b')}
        for name, binary in binaries.items():
            subprocess.run(['g++', *FLAGS, str(ROOT / (name + '.cpp')), '-o', str(binary)], check=True)

        def run(kind, n, threads):
            name = 'part_a' if kind == 'serial' else 'part_b'
            run_env = dict(env, OMP_NUM_THREADS=str(threads))
            result = subprocess.run([str(binaries[name]), f'L={L}', f'x0={X0}',
                                     f'N={n}', f'seed={SEED}'], env=run_env,
                                    text=True, capture_output=True, check=True, timeout=180)
            if result.stderr:
                raise RuntimeError(result.stderr)
            output = result.stdout
            actual = 1 if kind == 'serial' else field(output, 'Actual OpenMP threads', int)
            assert actual == threads, (actual, threads)
            row = dict(kind=kind, threads=actual, N=n,
                       seconds=field(output, 'Wall time (s)'),
                       H=field(output, 'Right-boundary hit count (H)', int),
                       tot_T=field(output, 'Total step count (tot_T)', int))
            assert math.isfinite(row['seconds']) and row['seconds'] > 0
            return row

        # Calibrate to four seconds, then freeze N for every measured configuration.
        n = 100_000
        run('serial', n, 1)  # discarded initial warm-up
        for attempt in range(8):
            pilot = run('serial', n, 1)
            pilots.append(pilot)
            save_csv(RESULTS / 'pilot.csv', pilots)
            print(f'Pilot N={n}: {pilot["seconds"]:.3f} s', flush=True)
            if 3 <= pilot['seconds'] <= 5:
                break
            n = max(K, round(n * 4 / pilot['seconds'] / K) * K)
            assert n < 2_000_000_000, 'Pilot exceeds program integer range'
        else:
            raise RuntimeError('Could not obtain a 3–5 second pilot; inspect pilot.csv')
        metadata['N'] = n
        print(f'Fixed N={n}; testing threads {counts}', flush=True)
        expected = (pilot['H'], pilot['tot_T'])
        for kind, threads in [('serial', 1), *[('openmp', m) for m in counts]]:
            for repetition in range(REPETITIONS + 1):
                row = run(kind, n, threads)
                assert (row['H'], row['tot_T']) == expected, 'Simulation changed between runs'
                row.update(phase='warmup' if repetition == 0 else 'measured', repetition=repetition)
                runs.append(row)
                save_csv(RESULTS / 'runs.csv', runs)
                print(f'{kind:6} m={threads:2} {row["phase"]:8} {repetition}: {row["seconds"]:.4f} s', flush=True)
        metadata['load_average_after'] = os.getloadavg()
        (RESULTS / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return summarize()


def summarize():
    metadata = json.loads((RESULTS / 'metadata.json').read_text())
    with (RESULTS / 'runs.csv').open() as file:
        measured = [r for r in csv.DictReader(file) if r['phase'] == 'measured']
    serial = min(float(r['seconds']) for r in measured if r['kind'] == 'serial')
    summary = []
    for m in metadata['thread_counts']:
        times = [float(r['seconds']) for r in measured if r['kind'] == 'openmp' and int(r['threads']) == m]
        assert len(times) == REPETITIONS
        best = min(times)
        summary.append(dict(threads=m, seconds=best, max_seconds=max(times),
                            speedup=serial/best, efficiency=serial/(m*best)))
    save_csv(RESULTS / 'summary.csv', summary)
    ratio = summary[0]['seconds'] / serial
    lines = ['# Step 11: static-schedule scaling', '',
             f'L={L}, x0={X0}, N={metadata["N"]}, K={K}, base seed={SEED}.', '',
             f'{metadata["cpu_model"]}; {metadata["physical_cores"]} physical cores; '
             f'{len(metadata["available_logical_cpus"])} available logical CPUs.',
             f'OS: {metadata["os"]}. Compiler: {metadata["compiler"]}.',
             f'Flags: `{" ".join(FLAGS)}`. OpenMP settings: `{metadata["environment"]}`.', '',
             'One discarded warm-up and three measured runs per configuration; shortest measured time used.',
             'Both programs are compiled with OpenMP enabled; part_a has no parallel region.', '',
             f'Serial minimum: **{serial:.6f} s**. One-thread ratio t(1)/t_serial: **{ratio:.4f}** '
             f'({(ratio-1)*100:+.2f}% relative time difference). This is a measured net difference, not an isolated overhead measurement.', '',
             '| Threads | Minimum time (s) | Maximum time (s) | Speedup | Efficiency |',
             '|---:|---:|---:|---:|---:|']
    for r in summary:
        lines.append(f'| {r["threads"]} | {r["seconds"]:.6f} | {r["max_seconds"]:.6f} | {r["speedup"]:.3f} | {r["efficiency"]:.3f} |')
    best = min(summary, key=lambda r: r['seconds'])
    lines += ['', f'The fastest tested configuration uses {best["threads"]} threads, with speedup {best["speedup"]:.2f} and efficiency {best["efficiency"]:.1%}.']
    physical = metadata['available_physical_cores']
    by_m = {r['threads']: r for r in summary}
    if physical in by_m and summary[-1]['threads'] > physical:
        factor = by_m[physical]['seconds'] / summary[-1]['seconds']
        lines += [f'Going from {physical} threads (one per physical core with spread placement) to '
                  f'{summary[-1]["threads"]} threads changes throughput by a factor of {factor:.3f}. '
                  'A factor below 1 means the extra threads slowed the simulation down.']
        if 1 <= factor < 1.15:
            lines += [f'Throughput improves by only {(factor-1)*100:.1f}% beyond the physical-core count: '
                      'the measured scaling curve is nearly flat there.']
        low = by_m[physical]
        high = summary[-1]
        if max(low['seconds'], high['seconds']) <= min(low['max_seconds'], high['max_seconds']):
            lines += ['The runtime ranges at these two thread counts overlap, so these three repetitions '
                      'do not establish a reliable performance advantage for either configuration.']
    lines += ['', 'Interpretation: speedup and efficiency above are measured evidence. Additional logical threads '
              'share physical-core resources, so doubling the thread count beyond the physical-core count need not double throughput. '
              'RNG/step execution cost, CPU frequency changes under load, thread-management costs, and unequal block work '
              'are plausible limits. These timings alone do not isolate their contributions or demonstrate a memory-bandwidth bottleneck. '
              'The minimum-to-maximum spread shows timing variability; desktop background activity was not controlled. '
              'The discrete thread counts identify the best tested configuration, not a precise saturation threshold.', '',
              'Every warm-up and measured run reproduced exactly the same integer hit and total-step counts. '
              'Warm-ups are retained in runs.csv for transparency but excluded from all reported minima.', '']
    (RESULTS / 'report.md').write_text('\n'.join(lines))
    print('\n'.join(lines), flush=True)
    return summary, serial


def plot(summary, serial):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    FIGURES.mkdir(exist_ok=True)
    ms = [r['threads'] for r in summary]
    for key, ylabel, title, ideal in [
        ('seconds', 'Runtime (s)', 'Static scheduling: runtime', [serial/m for m in ms]),
        ('speedup', 'Speedup = serial time / OpenMP time', 'Static scheduling: speedup', ms),
        ('efficiency', 'Efficiency = speedup / threads', 'Static scheduling: efficiency', [1]*len(ms))]:
        fig, ax = plt.subplots(figsize=(6.6, 4.5), layout='constrained')
        ax.plot(ms, [r[key] for r in summary], 'o-', label='Measured (minimum of 3)')
        ax.plot(ms, ideal, '--', label='Ideal scaling')
        if key == 'seconds':
            ax.axhline(serial, color='gray', linestyle=':', label='Serial runtime')
        ax.set(xlabel='Actual OpenMP threads', ylabel=ylabel, title=title, xticks=ms)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
        ax.legend()
        for extension in ('png', 'pdf'):
            fig.savefig(FIGURES / f'step11_{key}.{extension}', dpi=180)
        plt.close(fig)


if __name__ == '__main__':
    plot(*benchmark())
