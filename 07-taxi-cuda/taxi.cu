// taxi.cu: one year of New York yellow-taxi trips on the GPU (PHYS 421, assignment #7)
//
//   ./taxi month taxi_2024-01.bin               Part B: CPU reference, GPU kernels, check, timings
//   ./taxi year  taxi_2024.bin CHUNK NSTREAMS   Part C: the whole year in chunks, with streams
//            [pageable]                         (host memory from malloc instead of cudaMallocHost)
//
// Build: nvcc -O3 -arch=native -o taxi taxi.cu

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <chrono>
#include <algorithm>
#include <cuda_runtime.h>

#define CE(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error \"%s\" at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

const int NHOW = 168;                 // hours in a week
const int NZ = 266;                   // zone IDs are 1..265, index 0 is unused
const int YEAR_S = 366 * 24 * 3600;   // 2024 is a leap year
const int BS = 256;                   // threads per block in all kernels

// The trips, one array per field ("structure of arrays"). The same struct holds host or device pointers.
struct Trips {
    long n;
    int32_t *t;          // pickup time [s] since Monday 2024-01-01 00:00, New York time
    float *dur;          // trip duration [s]
    float *dist;         // trip distance [miles]
    float *fare;         // metered fare [USD]
    int16_t *zpu, *zdo;  // pickup and drop-off zone, 1..265
};

// A record is used only if it passes all these checks. The raw data has trips from 2002, trips of
// 300 000 miles, negative fares and trips that end before they start.
__host__ __device__ inline bool valid(int32_t t, float dur, float dist, float fare, int zpu, int zdo)
{
    return t >= 0 && t < YEAR_S
        && dur >= 60.f && dur <= 4 * 3600.f             // 1 minute to 4 hours
        && dist >= 0.1f && dist <= 100.f                // 0.1 to 100 miles
        && dist <= 80.f * dur / 3600.f                  // not faster than 80 mph
        && fare > 0.f && fare <= 1000.f
        && zpu >= 1 && zpu <= 263 && zdo >= 1 && zdo <= 263;  // 264 and 265 mean "unknown"
}
#define VALID(d, i) valid((d).t[i], (d).dur[i], (d).dist[i], (d).fare[i], (d).zpu[i], (d).zdo[i])

__host__ __device__ inline int hour_of_week(int32_t t) { return (t / 3600) % NHOW; }   // 0 = Monday 0-1 h

// Everything we compute. On the device the same struct holds device pointers.
struct Result {
    unsigned long long *count;   // number of valid trips
    double *fare_d;              // sum of their fares, in double
    float *fare_f;               // the same sum, in float
    unsigned *cnt;               // [NHOW] trips per hour of the week
    float *miles, *hours;        // [NHOW] summed distance and duration per hour of the week
    unsigned *od;                // [NZ*NZ] trips from zone a to zone b, at od[a*NZ + b]
};

// ------------------------------------------------------------------ kernels

// B1: count the valid trips and sum their fares. Each thread sums many trips (grid-stride loop),
// the block adds its 256 partial sums in shared memory, and thread 0 adds the block's sum to the total.
template <typename T>
__global__ void k_sum(Trips d, unsigned long long *count, T *fare_sum)
{
    __shared__ T sf[BS];
    __shared__ unsigned long long sc[BS];
    T f = 0;
    unsigned long long c = 0;
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < d.n; i += (long)gridDim.x * blockDim.x)
        if (VALID(d, i)) { f += d.fare[i]; c++; }
    sf[threadIdx.x] = f;
    sc[threadIdx.x] = c;
    __syncthreads();
    for (int h = blockDim.x / 2; h > 0; h /= 2) {                        // 128, 64, ..., 1
        if (threadIdx.x < h) { sf[threadIdx.x] += sf[threadIdx.x + h]; sc[threadIdx.x] += sc[threadIdx.x + h]; }
        __syncthreads();
    }
    if (threadIdx.x == 0) { atomicAdd(fare_sum, sf[0]); atomicAdd(count, sc[0]); }
}

// B2: histogram over the hour of the week, with atomics straight to global memory.
__global__ void k_hist_global(Trips d, unsigned *cnt, float *miles, float *hours)
{
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < d.n; i += (long)gridDim.x * blockDim.x)
        if (VALID(d, i)) {
            int h = hour_of_week(d.t[i]);
            atomicAdd(&cnt[h], 1u);
            atomicAdd(&miles[h], d.dist[i]);
            atomicAdd(&hours[h], d.dur[i] / 3600.f);
        }
}

// B3: the same histogram, but each block first fills a private copy in shared memory.
__global__ void k_hist_shared(Trips d, unsigned *cnt, float *miles, float *hours)
{
    __shared__ unsigned sc[NHOW];
    __shared__ float sm[NHOW], sh[NHOW];
    for (int k = threadIdx.x; k < NHOW; k += blockDim.x) { sc[k] = 0; sm[k] = 0; sh[k] = 0; }
    __syncthreads();
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < d.n; i += (long)gridDim.x * blockDim.x)
        if (VALID(d, i)) {
            int h = hour_of_week(d.t[i]);
            atomicAdd(&sc[h], 1u);
            atomicAdd(&sm[h], d.dist[i]);
            atomicAdd(&sh[h], d.dur[i] / 3600.f);
        }
    __syncthreads();
    // One global atomicAdd per bin and block. A block sees only the few hours of its trips: skip the empty bins.
    for (int k = threadIdx.x; k < NHOW; k += blockDim.x)
        if (sc[k]) { atomicAdd(&cnt[k], sc[k]); atomicAdd(&miles[k], sm[k]); atomicAdd(&hours[k], sh[k]); }
}

// B4: the origin-destination matrix: how many trips go from zone a to zone b.
__global__ void k_od(Trips d, unsigned *od)
{
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < d.n; i += (long)gridDim.x * blockDim.x)
        if (VALID(d, i)) atomicAdd(&od[d.zpu[i] * NZ + d.zdo[i]], 1u);
}

// ------------------------------------------------------------------ host helpers

double now_ms()
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// File: "TAXI", int32 version, int64 n, then the six columns one after the other.
Trips read_trips(const char *fname, bool pinned)
{
    FILE *f = fopen(fname, "rb");
    if (!f) { fprintf(stderr, "cannot open %s (run get_taxi.py first)\n", fname); exit(1); }
    char magic[4]; int32_t ver; int64_t n;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "TAXI", 4) || fread(&ver, 4, 1, f) != 1 || fread(&n, 8, 1, f) != 1) {
        fprintf(stderr, "%s is not a trip file\n", fname); exit(1);
    }
    Trips h;
    h.n = n;
    size_t bytes = n * (3 * sizeof(float) + sizeof(int32_t) + 2 * sizeof(int16_t));
    char *p;
    if (pinned) CE(cudaMallocHost(&p, bytes)); else p = (char *)malloc(bytes);
    h.t = (int32_t *)p;        p += n * sizeof(int32_t);
    h.dur = (float *)p;        p += n * sizeof(float);
    h.dist = (float *)p;       p += n * sizeof(float);
    h.fare = (float *)p;       p += n * sizeof(float);
    h.zpu = (int16_t *)p;      p += n * sizeof(int16_t);
    h.zdo = (int16_t *)p;
    if (fread(h.t, 1, bytes, f) != bytes) { fprintf(stderr, "%s is too short\n", fname); exit(1); }
    fclose(f);
    return h;
}

size_t trip_bytes(long n) { return n * (3 * sizeof(float) + sizeof(int32_t) + 2 * sizeof(int16_t)); }

Trips alloc_device_trips(long n)
{
    Trips d;
    d.n = n;
    char *p;
    CE(cudaMalloc(&p, trip_bytes(n)));
    d.t = (int32_t *)p;   p += n * sizeof(int32_t);
    d.dur = (float *)p;   p += n * sizeof(float);
    d.dist = (float *)p;  p += n * sizeof(float);
    d.fare = (float *)p;  p += n * sizeof(float);
    d.zpu = (int16_t *)p; p += n * sizeof(int16_t);
    d.zdo = (int16_t *)p;
    return d;
}

// Copy trips [first, first+len) of host h into the start of the device buffers of d.
void copy_chunk(Trips d, const Trips &h, long first, long len, cudaStream_t s)
{
    CE(cudaMemcpyAsync(d.t, h.t + first, len * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    CE(cudaMemcpyAsync(d.dur, h.dur + first, len * sizeof(float), cudaMemcpyHostToDevice, s));
    CE(cudaMemcpyAsync(d.dist, h.dist + first, len * sizeof(float), cudaMemcpyHostToDevice, s));
    CE(cudaMemcpyAsync(d.fare, h.fare + first, len * sizeof(float), cudaMemcpyHostToDevice, s));
    CE(cudaMemcpyAsync(d.zpu, h.zpu + first, len * sizeof(int16_t), cudaMemcpyHostToDevice, s));
    CE(cudaMemcpyAsync(d.zdo, h.zdo + first, len * sizeof(int16_t), cudaMemcpyHostToDevice, s));
}

Result alloc_result(bool device)
{
    Result r;
    size_t sz[6] = {sizeof(unsigned long long), sizeof(double), sizeof(float),
                    NHOW * sizeof(unsigned), NHOW * sizeof(float), (size_t)NZ * NZ * sizeof(unsigned)};
    void **p[6] = {(void **)&r.count, (void **)&r.fare_d, (void **)&r.fare_f, (void **)&r.cnt, (void **)&r.miles, (void **)&r.od};
    for (int k = 0; k < 6; k++) {
        if (device) CE(cudaMalloc(p[k], sz[k])); else *p[k] = calloc(sz[k], 1);
    }
    if (device) CE(cudaMalloc(&r.hours, NHOW * sizeof(float))); else r.hours = (float *)calloc(NHOW, sizeof(float));
    return r;
}

void zero_result(Result &d)
{
    CE(cudaMemset(d.count, 0, sizeof(unsigned long long)));
    CE(cudaMemset(d.fare_d, 0, sizeof(double)));
    CE(cudaMemset(d.fare_f, 0, sizeof(float)));
    CE(cudaMemset(d.cnt, 0, NHOW * sizeof(unsigned)));
    CE(cudaMemset(d.miles, 0, NHOW * sizeof(float)));
    CE(cudaMemset(d.hours, 0, NHOW * sizeof(float)));
    CE(cudaMemset(d.od, 0, (size_t)NZ * NZ * sizeof(unsigned)));
}

void download_result(Result &h, const Result &d)
{
    CE(cudaMemcpy(h.count, d.count, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    CE(cudaMemcpy(h.fare_d, d.fare_d, sizeof(double), cudaMemcpyDeviceToHost));
    CE(cudaMemcpy(h.fare_f, d.fare_f, sizeof(float), cudaMemcpyDeviceToHost));
    CE(cudaMemcpy(h.cnt, d.cnt, NHOW * sizeof(unsigned), cudaMemcpyDeviceToHost));
    CE(cudaMemcpy(h.miles, d.miles, NHOW * sizeof(float), cudaMemcpyDeviceToHost));
    CE(cudaMemcpy(h.hours, d.hours, NHOW * sizeof(float), cudaMemcpyDeviceToHost));
    CE(cudaMemcpy(h.od, d.od, (size_t)NZ * NZ * sizeof(unsigned), cudaMemcpyDeviceToHost));
}

// The CPU reference: one core, one pass. The fare is summed in double and, separately, in float.
// Miles and hours are summed in double here and stored as float at the end.
void cpu_reference(const Trips &h, Result &r)
{
    unsigned long long c = 0;
    double fd = 0;
    float ff = 0;
    std::vector<double> mi(NHOW, 0), hr(NHOW, 0);
    for (long i = 0; i < h.n; i++)
        if (VALID(h, i)) {
            c++;
            fd += h.fare[i];
            ff += h.fare[i];
            int k = hour_of_week(h.t[i]);
            r.cnt[k]++;
            mi[k] += h.dist[i];
            hr[k] += h.dur[i] / 3600.0;
            r.od[h.zpu[i] * NZ + h.zdo[i]]++;
        }
    *r.count = c;
    *r.fare_d = fd;
    *r.fare_f = ff;
    for (int k = 0; k < NHOW; k++) { r.miles[k] = mi[k]; r.hours[k] = hr[k]; }
}

// Compare a GPU result with the CPU reference. Counts must agree exactly. Sums of floats are added
// in a different order on the GPU, so they agree only to rounding.
bool compare(const Result &g, const Result &c, bool verbose)
{
    bool ok = *g.count == *c.count;
    int bad_cnt = 0, bad_od = 0;
    double worst_speed = 0;
    for (int k = 0; k < NHOW; k++) {
        if (g.cnt[k] != c.cnt[k]) bad_cnt++;
        double vg = g.miles[k] / g.hours[k], vc = c.miles[k] / c.hours[k];
        if (c.cnt[k]) worst_speed = std::max(worst_speed, fabs(vg / vc - 1));
    }
    for (int k = 0; k < NZ * NZ; k++) if (g.od[k] != c.od[k]) bad_od++;
    ok = ok && bad_cnt == 0 && bad_od == 0 && worst_speed < 1e-3;
    if (verbose || !ok)
        printf("  check: count %s, hour bins wrong %d, OD cells wrong %d, mean speed rel. diff %.1e  -> %s\n",
               *g.count == *c.count ? "same" : "DIFFERENT", bad_cnt, bad_od, worst_speed, ok ? "OK" : "FAILED");
    return ok;
}

void write_outputs(const Result &r, const char *label)
{
    char fn[256];
    snprintf(fn, sizeof fn, "how_%s.txt", label);
    FILE *f = fopen(fn, "w");
    fprintf(f, "# hour_of_week trips mean_speed_mph   (hour 0 = Monday 0-1 h)\n");
    for (int k = 0; k < NHOW; k++)
        fprintf(f, "%d %u %.4f\n", k, r.cnt[k], r.hours[k] > 0 ? r.miles[k] / r.hours[k] : 0.0);
    fclose(f);
    snprintf(fn, sizeof fn, "od_%s.bin", label);
    f = fopen(fn, "wb");
    fwrite(r.od, sizeof(unsigned), (size_t)NZ * NZ, f);
    fclose(f);
    printf("  wrote how_%s.txt and od_%s.bin\n", label, label);
}

int num_blocks()   // enough blocks to fill the GPU, a few per SM
{
    int dev, sms;
    CE(cudaGetDevice(&dev));
    CE(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    return 8 * sms;
}

// Best of `reps` runs after one warm-up, in ms. `reset` runs before every launch and is not timed.
template <typename R, typename L>
float best_ms(R reset, L launch, int reps = 5)
{
    cudaEvent_t a, b;
    CE(cudaEventCreate(&a)); CE(cudaEventCreate(&b));
    float best = 1e30f;
    for (int r = 0; r <= reps; r++) {
        reset();
        CE(cudaEventRecord(a));
        launch();
        CE(cudaEventRecord(b));
        CE(cudaEventSynchronize(b));
        CE(cudaGetLastError());
        float ms;
        CE(cudaEventElapsedTime(&ms, a, b));
        if (r) best = std::min(best, ms);
    }
    CE(cudaEventDestroy(a)); CE(cudaEventDestroy(b));
    return best;
}

// ------------------------------------------------------------------ Part B: one month

void run_month(const char *fname)
{
    Trips h = read_trips(fname, false);
    double gb = trip_bytes(h.n) / 1e9;
    printf("%s: %ld records, %.0f MB\n", fname, h.n, gb * 1e3);

    Result c = alloc_result(false);
    double t0 = now_ms();
    cpu_reference(h, c);
    double cpu_ms = now_ms() - t0;
    printf("CPU (1 core): %.1f ms for everything; %llu valid trips (%.1f%% of the records)\n",
           cpu_ms, *c.count, 100.0 * *c.count / h.n);

    Trips d = alloc_device_trips(h.n);
    float copy_ms = best_ms([] {}, [&] { copy_chunk(d, h, 0, h.n, 0); });
    printf("copy to the GPU: %.1f ms (%.1f GB/s, pageable memory)\n", copy_ms, gb / copy_ms * 1e3);

    Result g = alloc_result(true), hg = alloc_result(false);
    int nb = num_blocks();
    auto reset = [&] { zero_result(g); };

    printf("\n%-34s %9s %9s\n", "kernel", "ms", "GB/s");
    auto row = [&](const char *name, float ms, double bytes) { printf("%-34s %9.3f %9.1f\n", name, ms, bytes / ms / 1e6); };
    double nread = h.n * 20.0;   // each kernel reads all six columns: 20 bytes per record
    row("k_sum<float>", best_ms(reset, [&] { k_sum<float><<<nb, BS>>>(d, g.count, g.fare_f); }), nread);
    row("k_sum<double>", best_ms(reset, [&] { k_sum<double><<<nb, BS>>>(d, g.count, g.fare_d); }), nread);
    row("k_hist_global", best_ms(reset, [&] { k_hist_global<<<nb, BS>>>(d, g.cnt, g.miles, g.hours); }), nread);
    row("k_hist_shared", best_ms(reset, [&] { k_hist_shared<<<nb, BS>>>(d, g.cnt, g.miles, g.hours); }), nread);
    row("k_od", best_ms(reset, [&] { k_od<<<nb, BS>>>(d, g.od); }), nread);

    // One clean run of everything, for the check. k_sum<float> counts the trips a second time.
    zero_result(g);
    k_sum<double><<<nb, BS>>>(d, g.count, g.fare_d);
    k_hist_shared<<<nb, BS>>>(d, g.cnt, g.miles, g.hours);
    k_od<<<nb, BS>>>(d, g.od);
    CE(cudaGetLastError());
    download_result(hg, g);
    printf("\nshared histogram + OD + double sum against the CPU:\n");
    compare(hg, c, true);

    zero_result(g);
    k_hist_global<<<nb, BS>>>(d, g.cnt, g.miles, g.hours);
    k_od<<<nb, BS>>>(d, g.od);
    k_sum<float><<<nb, BS>>>(d, g.count, g.fare_f);
    CE(cudaGetLastError());
    download_result(hg, g);
    printf("global histogram + OD + float sum against the CPU:\n");
    compare(hg, c, true);

    // B5: the total fare, four ways
    printf("\ntotal fare [USD]:\n");
    printf("  CPU double  %.2f\n", *c.fare_d);
    printf("  CPU float   %.2f   rel. error %.1e\n", *c.fare_f, *c.fare_f / *c.fare_d - 1);
    zero_result(g);
    k_sum<double><<<nb, BS>>>(d, g.count, g.fare_d);
    k_sum<float><<<nb, BS>>>(d, g.count, g.fare_f);
    download_result(hg, g);
    printf("  GPU double  %.2f   rel. error %.1e\n", *hg.fare_d, *hg.fare_d / *c.fare_d - 1);
    printf("  GPU float   %.2f   rel. error %.1e\n", *hg.fare_f, *hg.fare_f / *c.fare_d - 1);

    char label[256];
    const char *base = strrchr(fname, '/') ? strrchr(fname, '/') + 1 : fname;
    snprintf(label, sizeof label, "%.*s", (int)(strcspn(base, ".")), base);
    write_outputs(c, label);
}

// ------------------------------------------------------------------ Part C: the whole year, in chunks

void run_year(const char *fname, long chunk, int ns, bool pinned)
{
    double t0 = now_ms();
    Trips h = read_trips(fname, pinned);
    double gb = trip_bytes(h.n) / 1e9;
    long nchunks = (h.n + chunk - 1) / chunk;
    printf("%s: %ld records, %.2f GB, read in %.1f s; %s host memory\n",
           fname, h.n, gb, (now_ms() - t0) / 1e3, pinned ? "pinned" : "pageable");
    printf("%ld chunks of %ld records (%.1f MB), %d stream(s)\n", nchunks, chunk, trip_bytes(chunk) / 1e6, ns);

    Result c = alloc_result(false);
    t0 = now_ms();
    cpu_reference(h, c);
    printf("CPU (1 core): %.0f ms; %llu valid trips\n", now_ms() - t0, *c.count);

    std::vector<cudaStream_t> st(ns);
    std::vector<Trips> buf(ns);
    for (int s = 0; s < ns; s++) { CE(cudaStreamCreate(&st[s])); buf[s] = alloc_device_trips(chunk); }
    Result g = alloc_result(true), hg = alloc_result(false);
    int nb = num_blocks();

    // C1: chunk k goes to stream k % ns. Within a stream the copy and the kernels of one chunk run in
    // order, and the next chunk of that stream waits for them, so the buffers can be reused. Copies
    // in one stream can overlap with kernels in another.
    auto pass = [&](bool do_copy, bool do_kernels) {
        for (long k = 0; k < nchunks; k++) {
            long first = k * chunk, len = std::min(chunk, h.n - first);   // the last chunk is shorter
            int s = k % ns;
            Trips v = buf[s];
            v.n = len;
            if (do_copy) copy_chunk(v, h, first, len, st[s]);
            if (do_kernels) {
                k_sum<double><<<nb, BS, 0, st[s]>>>(v, g.count, g.fare_d);
                k_hist_shared<<<nb, BS, 0, st[s]>>>(v, g.cnt, g.miles, g.hours);
                k_od<<<nb, BS, 0, st[s]>>>(v, g.od);
            }
        }
        CE(cudaGetLastError());
    };

    // A full pass for the check. It also leaves real trips in every buffer for the kernels-only timing.
    zero_result(g);
    pass(true, true);
    CE(cudaDeviceSynchronize());
    CE(cudaGetLastError());
    download_result(hg, g);
    compare(hg, c, true);
    printf("  total fare %.0f USD\n", *hg.fare_d);

    float tc = best_ms([&] { zero_result(g); CE(cudaDeviceSynchronize()); }, [&] { pass(true, false); }, 3);
    float tk = best_ms([&] { zero_result(g); CE(cudaDeviceSynchronize()); }, [&] { pass(false, true); }, 3);
    float tb = best_ms([&] { zero_result(g); CE(cudaDeviceSynchronize()); }, [&] { pass(true, true); }, 3);
    printf("\n%-18s %9s\n", "", "ms");
    printf("%-18s %9.1f   (%.1f GB/s)\n", "copies only", tc, gb / tc * 1e3);
    printf("%-18s %9.1f\n", "kernels only", tk);
    printf("%-18s %9.1f   (copies + kernels = %.1f, the larger of the two = %.1f)\n", "copies and kernels", tb, tc + tk, std::max(tc, tk));
    printf("RESULT chunk=%ld streams=%d %s copy=%.2f kernels=%.2f both=%.2f\n", chunk, ns, pinned ? "pinned" : "pageable", tc, tk, tb);

    write_outputs(hg, "year");
}

int main(int argc, char **argv)
{
    if (argc >= 3 && !strcmp(argv[1], "month")) run_month(argv[2]);
    else if (argc >= 5 && !strcmp(argv[1], "year"))
        run_year(argv[2], atol(argv[3]), atoi(argv[4]), !(argc >= 6 && !strcmp(argv[5], "pageable")));
    else {
        fprintf(stderr, "usage: %s month FILE\n       %s year FILE CHUNK NSTREAMS [pageable]\n", argv[0], argv[0]);
        return 1;
    }
    return 0;
}
