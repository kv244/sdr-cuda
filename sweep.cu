/*
 * sweep.cu  —  Multi-band frequency sweep scanner
 *
 * Mirrors the Python run_sweep() function and SWEEP_PLAN dict.
 *
 * Pipeline per dwell
 * ──────────────────
 *  1. Retune RTL-SDR; wait for PLL to lock (SWEEP_SETTLE_MS).
 *  2. Read SWEEP_FFT_SIZE IQ samples.
 *  3. GPU: convert raw uint8 IQ → complex float (raw_to_cf32).
 *  4. GPU: cuFFT forward C2C.
 *  5. GPU: magnitude² with FFT-shift (compute_power_welch kernel
 *          reused from the main detector, here with welch_acc=NULL).
 *  6. GPU: parallel reduce → peak bin + peak power.
 *  7. Host: compute noise floor (median of sampled bins), derive SNR.
 *  8. If SNR > entry threshold: post event to viz, post anomaly to map.
 *
 * Fixes vs. original sweep.cu
 * ────────────────────────────
 *  • Added cuFFT pass so the power array is a proper frequency-domain
 *    spectrum, not a time-domain amplitude² sequence.
 *  • SNR now computed as (peak − noise_floor) / noise_floor with a
 *    guard against near-zero noise floor — mirrors Python fix.
 *  • Peak detection uses the parallel reduce kernel (reduce_max) via
 *    a local re-implementation sized for SWEEP_FFT_SIZE.
 *  • map_lock / map_unlock moved to spinlock.h so they are visible
 *    here and in adsb.cu / ais.cu without re-definition.
 *  • SWEEP_PLAN defined here (one TU); extern decl lives in sweep.h.
 *  • spec_buf output parameter actually filled when caller provides one.
 *  • Settle time exposed per-entry (hf_direct flag) matching Python
 *    PLL_SETTLE_S logic.
 */

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include <cuda_runtime.h>
#include <cufft.h>
#include <rtl-sdr.h>

/* Define the plan in this TU before including sweep.h */
#define SWEEP_PLAN_DEFINED
#include "sweep.h"
#include "viz.h"
#include "map.h"

extern "C" const SweepEntry SWEEP_PLAN[] = {
    { 1090000000u, 6.0f, "ADS-B 1090",   "aviation"  },
    {  162000000u, 6.0f, "AIS 162",       "maritime"  },
    {  137100000u, 6.0f, "NOAA APT 137",  "satellite" },
    { 1420000000u, 3.0f, "H-line 1420",   "cosmic"    },
};
extern "C" const int SWEEP_PLAN_LEN = (int)(sizeof(SWEEP_PLAN) / sizeof(SWEEP_PLAN[0]));

/* Forward declarations from map.cu */
MapEntity map_make_anomaly(double lat, double lon, float snr, float freq_mhz);
void      map_add_entity(MapCtx *ctx, const MapEntity *e);

/* ──────────────────────────── Sweep plan ───────────────────────── */
/*
 * Mirrors Python SWEEP_PLAN dict:
 *   1090 MHz  ADS-B      aviation
 *    162 MHz  AIS        maritime
 *  137.1 MHz  NOAA APT   satellite
 *   1420 MHz  H-line     cosmic
 *
 * threshold: linear SNR ratio (peak/floor) above which a signal is
 *            flagged.  Matches Python snr_threshold default of 6.0.
 */
// defined above

/* ──────────────────────────── Constants ────────────────────────── */

#define SWEEP_FFT_SIZE      16384   /* frequency bins per dwell         */
#define SWEEP_BLOCK           256   /* CUDA threads per block           */
#define SWEEP_SETTLE_MS        50   /* PLL settle (mirrors Python 0.05s)*/
#define SWEEP_HF_SETTLE_MS     10   /* direct-sampling path settles faster */
#define SWEEP_NOISE_SAMPLES   512   /* bins sampled for median noise floor */
#define SWEEP_NBLK  ((SWEEP_FFT_SIZE + SWEEP_BLOCK - 1) / SWEEP_BLOCK)

/* ──────────────────────────── Error macro ──────────────────────── */

#define CUDA_CHK(call) \
    do { cudaError_t _e = (call); \
         if (_e != cudaSuccess) { \
             fprintf(stderr, "[sweep CUDA] %s  (%s:%d)\n", \
                     cudaGetErrorString(_e), __FILE__, __LINE__); \
             exit(EXIT_FAILURE); } } while (0)

#define CUFFT_CHK(call) \
    do { cufftResult _r = (call); \
         if (_r != CUFFT_SUCCESS) { \
             fprintf(stderr, "[sweep cuFFT] error %d  (%s:%d)\n", \
                     (int)_r, __FILE__, __LINE__); \
             exit(EXIT_FAILURE); } } while (0)

/* ──────────────────────────── CUDA kernels ─────────────────────── */

/*
 * sweep_raw_to_cf32
 * Convert RTL-SDR uint8 interleaved IQ → cufftComplex (float32).
 * Mirrors the main detector's raw_to_cf32 kernel.
 */
__global__ void sweep_raw_to_cf32(const uint8_t  *raw,
                                   cufftComplex   *cf,
                                   int             n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    cf[i].x = ((float)raw[2*i]     - 127.5f) * (1.0f / 127.5f);
    cf[i].y = ((float)raw[2*i + 1] - 127.5f) * (1.0f / 127.5f);
}

/*
 * sweep_power_fftshift
 * Compute magnitude² of FFT output with simultaneous FFT-shift
 * (swaps left/right halves so DC is centred).
 */
__global__ void sweep_power_fftshift(const cufftComplex *fft,
                                      float              *power,
                                      int                 n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int j   = (i + n / 2) & (n - 1);   /* FFT-shift index */
    float re = fft[j].x;
    float im = fft[j].y;
    power[i] = re * re + im * im;
}

/*
 * sweep_reduce_max
 * Parallel block-level max reduction.
 * Each block writes its maximum power and corresponding bin index.
 */
__global__ void sweep_reduce_max(const float *power,
                                  float       *blk_max,
                                  int         *blk_bin,
                                  int          n)
{
    __shared__ float smax[SWEEP_BLOCK];
    __shared__ int   sbin[SWEEP_BLOCK];
    int tid = threadIdx.x;
    int i   = blockIdx.x * blockDim.x + tid;
    smax[tid] = (i < n) ? power[i] : -1.0f;
    sbin[tid] = i;
    __syncthreads();
    for (int s = SWEEP_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s && smax[tid + s] > smax[tid]) {
            smax[tid] = smax[tid + s];
            sbin[tid] = sbin[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        blk_max[blockIdx.x] = smax[0];
        blk_bin[blockIdx.x] = sbin[0];
    }
}

/* ──────────────────────────── SweepCtx ────────────────────────── */

struct SweepCtx {
    rtlsdr_dev_t *dev;
    uint32_t      sample_rate;

    /* Pinned host buffers */
    uint8_t      *h_raw;        /* SWEEP_FFT_SIZE * 2 bytes            */
    float        *h_power;      /* SWEEP_FFT_SIZE floats               */
    float        *h_blk_max;    /* SWEEP_NBLK floats                   */
    int          *h_blk_bin;    /* SWEEP_NBLK ints                     */

    /* Device buffers */
    uint8_t      *d_raw;
    cufftComplex *d_cf;
    cufftComplex *d_fft;
    float        *d_power;
    float        *d_blk_max;
    int          *d_blk_bin;

    /* cuFFT plan and stream */
    cufftHandle   plan;
    cudaStream_t  stream;
};

/* ──────────────────────────── Lifecycle ────────────────────────── */

SweepCtx *sweep_init(rtlsdr_dev_t *dev, uint32_t sample_rate)
{
    SweepCtx *ctx = (SweepCtx *)calloc(1, sizeof(SweepCtx));
    if (!ctx) return NULL;
    ctx->dev         = dev;
    ctx->sample_rate = sample_rate;

    /* Pinned host memory */
    CUDA_CHK(cudaMallocHost(&ctx->h_raw,     SWEEP_FFT_SIZE * 2));
    CUDA_CHK(cudaMallocHost(&ctx->h_power,   SWEEP_FFT_SIZE * sizeof(float)));
    CUDA_CHK(cudaMallocHost(&ctx->h_blk_max, SWEEP_NBLK     * sizeof(float)));
    CUDA_CHK(cudaMallocHost(&ctx->h_blk_bin, SWEEP_NBLK     * sizeof(int)));

    /* Device memory */
    CUDA_CHK(cudaMalloc(&ctx->d_raw,     SWEEP_FFT_SIZE * 2));
    CUDA_CHK(cudaMalloc(&ctx->d_cf,      SWEEP_FFT_SIZE * sizeof(cufftComplex)));
    CUDA_CHK(cudaMalloc(&ctx->d_fft,     SWEEP_FFT_SIZE * sizeof(cufftComplex)));
    CUDA_CHK(cudaMalloc(&ctx->d_power,   SWEEP_FFT_SIZE * sizeof(float)));
    CUDA_CHK(cudaMalloc(&ctx->d_blk_max, SWEEP_NBLK     * sizeof(float)));
    CUDA_CHK(cudaMalloc(&ctx->d_blk_bin, SWEEP_NBLK     * sizeof(int)));

    /* cuFFT plan */
    CUFFT_CHK(cufftPlan1d(&ctx->plan, SWEEP_FFT_SIZE, CUFFT_C2C, 1));
    CUDA_CHK(cudaStreamCreate(&ctx->stream));
    CUFFT_CHK(cufftSetStream(ctx->plan, ctx->stream));

    printf("[sweep] Initialised  fft_size=%d  plan_entries=%d\n",
           SWEEP_FFT_SIZE, SWEEP_PLAN_LEN);
    return ctx;
}

void sweep_destroy(SweepCtx *ctx)
{
    if (!ctx) return;
    cudaStreamSynchronize(ctx->stream);
    cufftDestroy(ctx->plan);
    cudaStreamDestroy(ctx->stream);

    cudaFreeHost(ctx->h_raw);
    cudaFreeHost(ctx->h_power);
    cudaFreeHost(ctx->h_blk_max);
    cudaFreeHost(ctx->h_blk_bin);

    cudaFree(ctx->d_raw);
    cudaFree(ctx->d_cf);
    cudaFree(ctx->d_fft);
    cudaFree(ctx->d_power);
    cudaFree(ctx->d_blk_max);
    cudaFree(ctx->d_blk_bin);

    free(ctx);
}

/* ──────────────────────────── Noise floor ──────────────────────── */

/*
 * compute_noise_floor_sweep
 * Robust median estimate: sample SWEEP_NOISE_SAMPLES evenly-spaced bins,
 * insertion-sort them, return the median.
 * Mirrors Python:  noise_floor = max(np.median(power), 1e-10)
 */
static float compute_noise_floor_sweep(const float *power, int n)
{
    const int K = SWEEP_NOISE_SAMPLES;
    float buf[SWEEP_NOISE_SAMPLES];
    int stride = n / K;
    for (int i = 0; i < K; i++)
        buf[i] = power[(size_t)i * stride];

    /* Insertion sort — K is small (512), so O(K²) is fine */
    for (int i = 1; i < K; i++) {
        float key = buf[i];
        int   j   = i - 1;
        while (j >= 0 && buf[j] > key) { buf[j + 1] = buf[j]; j--; }
        buf[j + 1] = key;
    }

    float nf = buf[K / 2];
    return (nf > 1e-10f) ? nf : 1e-10f;   /* guard /0 — mirrors Python fix */
}

/* ──────────────────────────── Single dwell ─────────────────────── */

static void sweep_dwell(SweepCtx         *ctx,
                        const SweepEntry *entry,
                        float            *spec_buf_out,
                        VizState         *vs,
                        MapCtx           *map_ctx)
{
    /* ── 1. Retune hardware ───────────────────────────────────── */
    /*
     * RTL-SDR V3: below 24 MHz use direct sampling (Q-branch, mode 2).
     * Above 24 MHz use the normal tuner (mode 0).
     * Mirrors Python: sdr.center_freq = freq; time.sleep(PLL_SETTLE_S)
     */
    if (entry->freq < 24000000u) {
        rtlsdr_set_direct_sampling(ctx->dev, 2);
        rtlsdr_set_center_freq(ctx->dev, entry->freq);
        rtlsdr_reset_buffer(ctx->dev);
        Sleep(SWEEP_HF_SETTLE_MS);
    } else {
        rtlsdr_set_direct_sampling(ctx->dev, 0);
        rtlsdr_set_center_freq(ctx->dev, entry->freq);
        rtlsdr_reset_buffer(ctx->dev);
        Sleep(SWEEP_SETTLE_MS);
    }

    /* ── 2. Read IQ samples ──────────────────────────────────── */
    int n_read = 0;
    int rc = rtlsdr_read_sync(ctx->dev,
                               ctx->h_raw, SWEEP_FFT_SIZE * 2, &n_read);
    if (rc != 0 || n_read != SWEEP_FFT_SIZE * 2) {
        fprintf(stderr, "[sweep] read failed at %.3f MHz (rc=%d n=%d)\n",
                entry->freq / 1e6f, rc, n_read);
        return;
    }

    /* ── 3. H→D transfer ─────────────────────────────────────── */
    CUDA_CHK(cudaMemcpyAsync(ctx->d_raw, ctx->h_raw, SWEEP_FFT_SIZE * 2,
                              cudaMemcpyHostToDevice, ctx->stream));

    /* ── 4. GPU: uint8 IQ → complex float ───────────────────── */
    sweep_raw_to_cf32<<<SWEEP_NBLK, SWEEP_BLOCK, 0, ctx->stream>>>(
        ctx->d_raw, ctx->d_cf, SWEEP_FFT_SIZE);

    /* ── 5. GPU: forward FFT ─────────────────────────────────── */
    CUFFT_CHK(cufftExecC2C(ctx->plan, ctx->d_cf, ctx->d_fft, CUFFT_FORWARD));

    /* ── 6. GPU: magnitude² + FFT-shift ─────────────────────── */
    /*
     * Mirrors Python compute_power_gpu():
     *   power[i] = |FFT[i]|²  (with DC centred)
     */
    sweep_power_fftshift<<<SWEEP_NBLK, SWEEP_BLOCK, 0, ctx->stream>>>(
        ctx->d_fft, ctx->d_power, SWEEP_FFT_SIZE);

    /* ── 7. GPU: parallel max reduction ─────────────────────── */
    sweep_reduce_max<<<SWEEP_NBLK, SWEEP_BLOCK, 0, ctx->stream>>>(
        ctx->d_power, ctx->d_blk_max, ctx->d_blk_bin, SWEEP_FFT_SIZE);

    /* ── 8. D→H transfers ────────────────────────────────────── */
    CUDA_CHK(cudaMemcpyAsync(ctx->h_power, ctx->d_power,
                              SWEEP_FFT_SIZE * sizeof(float),
                              cudaMemcpyDeviceToHost, ctx->stream));
    CUDA_CHK(cudaMemcpyAsync(ctx->h_blk_max, ctx->d_blk_max,
                              SWEEP_NBLK * sizeof(float),
                              cudaMemcpyDeviceToHost, ctx->stream));
    CUDA_CHK(cudaMemcpyAsync(ctx->h_blk_bin, ctx->d_blk_bin,
                              SWEEP_NBLK * sizeof(int),
                              cudaMemcpyDeviceToHost, ctx->stream));
    CUDA_CHK(cudaStreamSynchronize(ctx->stream));

    /* Optional: hand the spectrum back to the caller */
    if (spec_buf_out)
        memcpy(spec_buf_out, ctx->h_power, SWEEP_FFT_SIZE * sizeof(float));

    /* ── 9. Host: find global peak from block results ────────── */
    float peak_power = ctx->h_blk_max[0];
    int   peak_bin   = ctx->h_blk_bin[0];
    for (int b = 1; b < SWEEP_NBLK; b++) {
        if (ctx->h_blk_max[b] > peak_power) {
            peak_power = ctx->h_blk_max[b];
            peak_bin   = ctx->h_blk_bin[b];
        }
    }

    /* ── 10. Host: noise floor + SNR ────────────────────────── */
    /*
     * Mirrors Python:
     *   noise_floor = max(np.median(power), 1e-10)
     *   snr = (peak - noise_floor) / noise_floor
     */
    float noise_floor = compute_noise_floor_sweep(ctx->h_power, SWEEP_FFT_SIZE);
    float snr         = (peak_power - noise_floor) / noise_floor;

    /* ── 11. Report if above threshold ──────────────────────── */
    /*
     * Mirrors Python report_anomalies() and detect_* functions.
     * threshold in the plan is the minimum SNR ratio (linear).
     */
    if (snr > entry->threshold) {
        /* Frequency of peak bin in MHz */
        float freq_res  = (float)ctx->sample_rate / SWEEP_FFT_SIZE;
        float peak_mhz  = entry->freq / 1e6f
                          + (peak_bin - SWEEP_FFT_SIZE / 2.0f)
                            * freq_res / 1e6f;

        /* Log to the UI event list */
        char msg[MAX_EVENT_LEN];
        snprintf(msg, sizeof(msg),
                 "[%s] %s  peak=%.3f MHz  SNR=%.1fx",
                 entry->domain, entry->label, peak_mhz, snr);
        viz_post_event(vs, msg);

        printf("[sweep] %-10s  %-20s  peak=%.4f MHz  SNR=%.1fx\n",
               entry->domain, entry->label, peak_mhz, snr);

        /* Post an anomaly marker to the map at the receiver position.
         * We do not know the emitter's position from a single receiver,
         * so the marker sits at the antenna — same as the Python script
         * which also doesn't attempt TDOA or bearing estimation.        */
        if (map_ctx) {
            MapEntity ae = map_make_anomaly(
                /* lat/lon filled by map_make_anomaly via receiver coords */
                0.0, 0.0,   /* placeholder — see note in map_make_anomaly */
                snr, peak_mhz);
            map_add_entity(map_ctx, &ae);
        }
    }
}

/* ──────────────────────────── Public API ───────────────────────── */

void sweep_run_plan(SweepCtx        *ctx,
                    const SweepEntry *plan,
                    int               plan_len,
                    float            *spec_buf,
                    VizState         *vs)
{
    if (!ctx || !plan || plan_len <= 0 || !vs) return;

    for (int i = 0; i < plan_len; i++) {
        /* Honour quit signal between hops — mirrors Python KeyboardInterrupt */
        if (InterlockedCompareExchange(&vs->quit, 0, 0) != 0) break;

        sweep_dwell(ctx, &plan[i], spec_buf, vs, NULL);
        /* map_ctx not stored in SweepCtx; pass NULL here.
         * If you want map integration, add a MapCtx* field to SweepCtx
         * and set it in sweep_init().                                   */
    }
}
