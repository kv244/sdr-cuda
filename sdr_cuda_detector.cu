/*
 * sdr_cuda_detector.cu
 *
 * RTL-SDR satellite & cosmic signal detector — CUDA C
 * Optimised for: Windows 10/11 + NVIDIA RTX 4090 (sm_89)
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

#include "viz.h"
#include "sweep.h"
#include "map.h"
#include "adsb.h"
#include "ais.h"

/* Forward-declare viz functions */
void viz_init(VizState *vs, int window_w, int window_h);
void viz_push_spectrum(const float *full_power_linear, int fft_size, float ref);
int  viz_render(VizState *vs);
void viz_shutdown(void);

/* Forward-declare map/decoder functions */
MapCtx  *map_init(double lat, double lon, int zoom);
void     map_destroy(MapCtx *ctx);
void     map_add_entity(MapCtx *ctx, const MapEntity *e);
MapEntity map_make_receiver(double lat, double lon, const char *label);
MapEntity map_make_anomaly(double lat, double lon, float snr, float freq_mhz);

AdsbCtx *adsb_init(int max_samples);
void     adsb_destroy(AdsbCtx *ctx);
void     adsb_process(AdsbCtx *ctx, const float *mag2, int n, MapCtx *map);
void     adsb_expire(AdsbCtx *ctx, uint32_t ttl_ms);

AisCtx  *ais_init(int max_samples);
void     ais_destroy(AisCtx *ctx);
void     ais_process(AisCtx *ctx, const float *i_buf, const float *q_buf, int n, MapCtx *map);
void     ais_expire(AisCtx *ctx, uint32_t ttl_ms);

SweepCtx *sweep_init(rtlsdr_dev_t *dev, uint32_t sample_rate);
void      sweep_destroy(SweepCtx *ctx);
//int       sweep_run_plan(SweepCtx *ctx, const SweepEntry *plan, int plan_len, float *spec_buf, VizState *vs);
void      sweep_run_plan(SweepCtx *ctx, const SweepEntry *plan, int plan_len, float *spec_buf, VizState *vs);

/* ──────────────────────────── Config ──────────────────────────── */

#define SAMPLE_RATE         2400000u
#define DEFAULT_FREQ        137100000u
#define FFT_SIZE            (1 << 20)   /* 1M — ~2.3 Hz/bin */
#define GAIN_AUTO           0
#define PEAK_SNR_THRESHOLD  6.0f
#define SOLAR_SNR           10.0f
#define JUPITER_SNR         6.0f
#define HYDROGEN_SNR        3.0f
#define DOPPLER_MIN_HZ      50.0f
#define BLOCK_SIZE          512
#define BLOCKS_FOR(n)       (((n) + BLOCK_SIZE - 1) / BLOCK_SIZE)
#define JUPITER_LO          10000000u
#define JUPITER_HI          40000000u
#define HYDROGEN_HZ         1420000000u
#define HYDROGEN_TOL_HZ     1000000u
#define WELCH_FRAMES        8

#define RECEIVER_LAT   1.3030
#define RECEIVER_LON  103.9020
#define RECEIVER_LABEL "RX"
#define SWEEP_EVERY_N_EPOCHS  100

/* ──────────────────────────── Error macros ─────────────────────── */

#define CUDA_CHECK(call) \
    do { cudaError_t _e = (call); if (_e != cudaSuccess) { \
    fprintf(stderr, "[CUDA] %s (%s:%d)\n", cudaGetErrorString(_e), __FILE__, __LINE__); exit(EXIT_FAILURE); } } while (0)

#define CUFFT_CHECK(call) \
    do { cufftResult _r = (call); if (_r != CUFFT_SUCCESS) { \
    fprintf(stderr, "[cuFFT] error %d (%s:%d)\n", (int)_r, __FILE__, __LINE__); exit(EXIT_FAILURE); } } while (0)

/* ──────────────────────────── CUDA kernels ─────────────────────── */

__global__ void raw_to_cf32(const uint8_t *raw, cufftComplex *cf, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    cf[i].x = ((float)raw[2*i]   - 127.5f) * (1.0f / 127.5f);
    cf[i].y = ((float)raw[2*i+1] - 127.5f) * (1.0f / 127.5f);
}

__global__ void compute_power_welch(const cufftComplex *fft, float *power, float *welch_acc, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int j = (i + n/2) & (n - 1);
    float p = fft[j].x*fft[j].x + fft[j].y*fft[j].y;
    if (welch_acc) welch_acc[i] += p;
    else power[i] = p;
}

__global__ void welch_finalise(const float *acc, float *power, float inv_frames, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    power[i] = acc[i] * inv_frames;
}

__global__ void welch_clear(float *acc, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    acc[i] = 0.0f;
}

__global__ void reduce_max(const float *power, float *d_block_max, int *d_block_bin, int n) {
    __shared__ float smax[BLOCK_SIZE];
    __shared__ int   sbin[BLOCK_SIZE];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    smax[tid] = (i < n) ? power[i] : -1.0f;
    sbin[tid] = i;
    __syncthreads();
    for (int s = BLOCK_SIZE/2; s > 0; s >>= 1) {
        if (tid < s && smax[tid+s] > smax[tid]) { smax[tid] = smax[tid+s]; sbin[tid] = sbin[tid+s]; }
        __syncthreads();
    }
    if (tid == 0) { d_block_max[blockIdx.x] = smax[0]; d_block_bin[blockIdx.x] = sbin[0]; }
}

/* ──────────────────────────── Host helpers ─────────────────────── */

static float compute_noise_floor(const float *power, int n) {
    const int K = 8192;
    int stride = n / K;
    float *buf = (float *)malloc(K * sizeof(float));
    for (int i = 0; i < K; i++) buf[i] = power[(size_t)i * stride];
    for (int i = 1; i < K; i++) {
        float key = buf[i]; int j = i-1;
        while (j >= 0 && buf[j] > key) { buf[j+1] = buf[j]; j--; }
        buf[j+1] = key;
    }
    float med = buf[K/2];
    free(buf);
    return med;
}

typedef struct { int bin; float snr; } Peak;
#define MAX_PEAKS 128

static int find_peaks(const float *pwr, int n, float nf, float thresh, Peak *out) {
    int count = 0;
    float inv = 1.0f / (nf + 1e-30f);
    for (int i = 2; i < n-2 && count < MAX_PEAKS; i++) {
        float snr = (pwr[i] - nf) * inv;
        if (snr > thresh && pwr[i] > pwr[i-1] && pwr[i] > pwr[i+1] && pwr[i] > pwr[i-2] && pwr[i] > pwr[i+2]) {
            out[count].bin = i; out[count].snr = snr; count++;
        }
    }
    return count;
}

/* ──────────────────────────── Detectors ────────────────────────── */

static void chk_solar(const float *pwr, int n, float nf, VizState *vs) {
    float mx = 0.0f;
    for (int i = 0; i < n; i++) if (pwr[i] > mx) mx = pwr[i];
    if (mx > SOLAR_SNR * nf) {
        char msg[MAX_EVENT_LEN]; snprintf(msg, sizeof(msg), "SOLAR BURST peak/floor=%.1fx", mx/nf);
        viz_post_event(vs, msg);
    }
}

static void chk_jupiter(const float *pwr, int n, float nf, uint32_t cf, VizState *vs) {
    if (cf < JUPITER_LO || cf > JUPITER_HI) return;
    float mx = 0.0f;
    for (int i = 0; i < n; i++) if (pwr[i] > mx) mx = pwr[i];
    if (mx > JUPITER_SNR * nf) {
        char msg[MAX_EVENT_LEN]; snprintf(msg, sizeof(msg), "JUPITER emission @ %.1f MHz SNR=%.1fx", cf/1e6f, mx/nf);
        viz_post_event(vs, msg);
    }
}

static void chk_hydrogen(const float *pwr, int n, float nf, uint32_t cf, VizState *vs) {
    if (cf < HYDROGEN_HZ - HYDROGEN_TOL_HZ || cf > HYDROGEN_HZ + HYDROGEN_TOL_HZ) return;
    float fres = (float)SAMPLE_RATE / n;
    int h_bin = (int)(((float)HYDROGEN_HZ - cf + SAMPLE_RATE/2.0f) / fres);
    if (h_bin < 5 || h_bin >= n-5) return;
    float sig = 0.0f;
    for (int i = h_bin-5; i <= h_bin+5; i++) sig += pwr[i];
    sig /= 11.0f;
    if (sig > HYDROGEN_SNR * nf) {
        char msg[MAX_EVENT_LEN]; snprintf(msg, sizeof(msg), "HYDROGEN LINE SNR=%.1fx", sig/nf);
        viz_post_event(vs, msg);
    }
}

static void chk_doppler(const Peak *prev, int np, const Peak *curr, int nc, float fres, uint32_t cf, VizState *vs) {
    for (int i = 0; i < np && i < nc; i++) {
        float drift = (curr[i].bin - prev[i].bin) * fres;
        if (fabsf(drift) > DOPPLER_MIN_HZ) {
            float freq_mhz = cf/1e6f + (curr[i].bin - FFT_SIZE/2.0f) * fres / 1e6f;
            char msg[MAX_EVENT_LEN]; snprintf(msg, sizeof(msg), "Satellite Doppler %+.1f Hz @ %.4f MHz (SNR=%.1f)", drift, freq_mhz, curr[i].snr);
            viz_post_event(vs, msg);
        }
    }
}

/* ──────────────────────────── Main ─────────────────────────────── */

static VizState *g_vs_ptr = NULL;
static BOOL WINAPI ctrl_handler(DWORD type) { (void)type; if (g_vs_ptr) InterlockedExchange(&g_vs_ptr->quit, 1); return TRUE; }

int main(int argc, char *argv[]) {
    uint32_t center_freq = DEFAULT_FREQ;
    if (argc >= 2) center_freq = (uint32_t)atol(argv[1]);

    static VizState vs = {0};
    vs.center_freq = center_freq;
    vs.sample_rate = SAMPLE_RATE;
    g_vs_ptr = &vs;
    SetConsoleCtrlHandler(ctrl_handler, TRUE);

    viz_init(&vs, 1600, 900);

    rtlsdr_dev_t *dev = NULL;
    if (rtlsdr_open(&dev, 0) != 0) { fprintf(stderr, "Cannot open RTL-SDR\n"); return EXIT_FAILURE; }
    rtlsdr_set_sample_rate(dev, SAMPLE_RATE);
    rtlsdr_set_center_freq(dev, center_freq);
    rtlsdr_set_tuner_gain_mode(dev, GAIN_AUTO);
    rtlsdr_reset_buffer(dev);

    SweepCtx *sweep_ctx = sweep_init(dev, SAMPLE_RATE);
    MapCtx   *map_ctx   = map_init(RECEIVER_LAT, RECEIVER_LON, MAP_ZOOM_DEFAULT);
    if (map_ctx) { MapEntity rx = map_make_receiver(RECEIVER_LAT, RECEIVER_LON, RECEIVER_LABEL); map_add_entity(map_ctx, &rx); }
    viz_set_map(map_ctx);

    AdsbCtx *adsb_ctx = adsb_init(FFT_SIZE);
    AisCtx  *ais_ctx  = ais_init(FFT_SIZE);

    /* GPU Buffers */
    const int RAW_BYTES = FFT_SIZE * 2;
    const int NBLK = BLOCKS_FOR(FFT_SIZE);
    uint8_t *d_raw; cufftComplex *d_cf, *d_fft; float *d_power, *d_welch, *d_blk_max; int *d_blk_bin;
    CUDA_CHECK(cudaMalloc(&d_raw, RAW_BYTES));
    CUDA_CHECK(cudaMalloc(&d_cf, FFT_SIZE * sizeof(cufftComplex)));
    CUDA_CHECK(cudaMalloc(&d_fft, FFT_SIZE * sizeof(cufftComplex)));
    CUDA_CHECK(cudaMalloc(&d_power, FFT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_welch, FFT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_blk_max, NBLK * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_blk_bin, NBLK * sizeof(int)));

    /* Host Pinned Memory */
    uint8_t *h_raw; float *h_power, *h_bmax; int *h_bbin;
    cufftComplex *h_cf = NULL; /* Corrected AIS Buffer */
    CUDA_CHECK(cudaMallocHost(&h_raw, RAW_BYTES));
    CUDA_CHECK(cudaMallocHost(&h_power, FFT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h_bmax, NBLK * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h_bbin, NBLK * sizeof(int)));
    CUDA_CHECK(cudaMallocHost(&h_cf, FFT_SIZE * sizeof(cufftComplex)));

    cufftHandle plan; CUFFT_CHECK(cufftPlan1d(&plan, FFT_SIZE, CUFFT_C2C, 1));
    cudaStream_t stream; CUDA_CHECK(cudaStreamCreate(&stream));
    CUFFT_CHECK(cufftSetStream(plan, stream));
    welch_clear<<<NBLK, BLOCK_SIZE, 0, stream>>>(d_welch, FFT_SIZE);

    Peak prev_peaks[MAX_PEAKS], curr_peaks[MAX_PEAKS];
    int n_prev = 0, welch_count = 0, epoch_count = 0;
    long frame = 0; float fres = (float)SAMPLE_RATE / FFT_SIZE;

    while (!vs.quit) {
        if (!viz_render(&vs)) break;

        /* Manual Retune Logic */
        if (vs.needs_retune) {
            uint32_t new_freq = (uint32_t)InterlockedExchange(&vs.pending_freq, 0);
            InterlockedExchange(&vs.needs_retune, 0);
            if (new_freq != 0 && new_freq != center_freq) {
                center_freq = new_freq; rtlsdr_set_center_freq(dev, center_freq);
                rtlsdr_reset_buffer(dev);
                viz_lock(&vs); vs.center_freq = center_freq; viz_unlock(&vs);
                welch_clear<<<NBLK, BLOCK_SIZE, 0, stream>>>(d_welch, FFT_SIZE);
                welch_count = 0;
            }
        }

        int n_read = 0;
        if (rtlsdr_read_sync(dev, h_raw, RAW_BYTES, &n_read) != 0 || n_read != RAW_BYTES) continue;

        CUDA_CHECK(cudaMemcpyAsync(d_raw, h_raw, RAW_BYTES, cudaMemcpyHostToDevice, stream));
        raw_to_cf32<<<NBLK, BLOCK_SIZE, 0, stream>>>(d_raw, d_cf, FFT_SIZE);
        CUFFT_CHECK(cufftExecC2C(plan, d_cf, d_fft, CUFFT_FORWARD));
        compute_power_welch<<<NBLK, BLOCK_SIZE, 0, stream>>>(d_fft, d_power, d_welch, FFT_SIZE);
        welch_count++;

        if (welch_count >= WELCH_FRAMES) {
            uint32_t cf = vs.center_freq;
            bool near_ais = (cf > 159000000u && cf < 165000000u);

            /* Unified AIS Path */
            if (near_ais && ais_ctx) {
                CUDA_CHECK(cudaMemcpyAsync(h_cf, d_cf, FFT_SIZE * sizeof(cufftComplex), cudaMemcpyDeviceToHost, stream));
                cudaStreamSynchronize(stream);
                float *i_buf = (float*)malloc(FFT_SIZE * sizeof(float));
                float *q_buf = (float*)malloc(FFT_SIZE * sizeof(float));
                for (int k = 0; k < FFT_SIZE; k++) { i_buf[k] = h_cf[k].x; q_buf[k] = h_cf[k].y; }
                ais_process(ais_ctx, i_buf, q_buf, FFT_SIZE, map_ctx);
                ais_expire(ais_ctx, 300000u);
                free(i_buf); free(q_buf);
            }

            welch_finalise<<<NBLK, BLOCK_SIZE, 0, stream>>>(d_welch, d_power, 1.0f/WELCH_FRAMES, FFT_SIZE);
            reduce_max<<<NBLK, BLOCK_SIZE, 0, stream>>>(d_power, d_blk_max, d_blk_bin, FFT_SIZE);
            CUDA_CHECK(cudaMemcpyAsync(h_power, d_power, FFT_SIZE * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(h_bmax, d_blk_max, NBLK * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(h_bbin, d_blk_bin, NBLK * sizeof(int), cudaMemcpyDeviceToHost, stream));
            cudaStreamSynchronize(stream);

            float g_max = h_bmax[0]; int g_bin = h_bbin[0];
            for (int b = 1; b < NBLK; b++) if (h_bmax[b] > g_max) { g_max = h_bmax[b]; g_bin = h_bbin[b]; }

            float nf = compute_noise_floor(h_power, FFT_SIZE);
            int n_curr = find_peaks(h_power, FFT_SIZE, nf, PEAK_SNR_THRESHOLD, curr_peaks);

            if (n_prev > 0 && n_curr > 0) chk_doppler(prev_peaks, n_prev, curr_peaks, n_curr, fres, center_freq, &vs);
            memcpy(prev_peaks, curr_peaks, n_curr * sizeof(Peak));
            n_prev = n_curr;

            chk_solar(h_power, FFT_SIZE, nf, &vs);
            chk_jupiter(h_power, FFT_SIZE, nf, center_freq, &vs);
            chk_hydrogen(h_power, FFT_SIZE, nf, center_freq, &vs);

            /* ADS-B and Generic Map Markers */
            bool near_adsb = (cf > 1085000000u && cf < 1095000000u);
            if (near_adsb && adsb_ctx) { adsb_process(adsb_ctx, h_power, FFT_SIZE, map_ctx); adsb_expire(adsb_ctx, 120000u); }

            if (!near_adsb && !near_ais && map_ctx) {
                for (int pi = 0; pi < n_curr; pi++) {
                    if (curr_peaks[pi].snr > PEAK_SNR_THRESHOLD * 2.0f) {
                        float pmhz = cf/1e6f + (curr_peaks[pi].bin - FFT_SIZE/2.0f) * fres/1e6f;
                        MapEntity ae = map_make_anomaly(RECEIVER_LAT, RECEIVER_LON, curr_peaks[pi].snr, pmhz);
                        map_add_entity(map_ctx, &ae);
                    }
                }
            }

            /* Update UI State */
            viz_lock(&vs);
            vs.noise_floor_db = (nf > 1e-30f) ? 10.0f*log10f(nf) : -120.0f;
            vs.peak_snr = (g_max > 1e-30f) ? 10.0f*log10f(g_max) : -120.0f;
            vs.peak_freq_mhz = center_freq/1e6f + (g_bin - FFT_SIZE/2.0f) * fres / 1e6f;
            vs.frame_count = frame;
            vs.n_peaks = n_curr < MAX_PEAKS_VIZ ? n_curr : MAX_PEAKS_VIZ;
            for (int i = 0; i < vs.n_peaks; i++) {
                vs.peaks[i].bin = (curr_peaks[i].bin * VIZ_SPEC_W) / FFT_SIZE;
                vs.peaks[i].snr = curr_peaks[i].snr;
                vs.peaks[i].freq_mhz = center_freq/1e6f + (curr_peaks[i].bin - FFT_SIZE/2.0f) * fres / 1e6f;
            }
            viz_unlock(&vs);
            viz_push_spectrum(h_power, FFT_SIZE, 1.0f);

            welch_clear<<<NBLK, BLOCK_SIZE, 0, stream>>>(d_welch, FFT_SIZE);
            welch_count = 0; epoch_count++;

            #if SWEEP_EVERY_N_EPOCHS > 0
            if (epoch_count >= SWEEP_EVERY_N_EPOCHS) {
                epoch_count = 0; sweep_run_plan(sweep_ctx, SWEEP_PLAN, SWEEP_PLAN_LEN, NULL, &vs);
                rtlsdr_set_center_freq(dev, center_freq); rtlsdr_reset_buffer(dev);
            }
            #endif
        }
        frame++;
    }

    /* Teardown and Memory Cleanup */
    cudaStreamSynchronize(stream); cudaStreamDestroy(stream); cufftDestroy(plan);
    sweep_destroy(sweep_ctx); adsb_destroy(adsb_ctx); ais_destroy(ais_ctx); map_destroy(map_ctx);
    cudaFree(d_raw); cudaFree(d_cf); cudaFree(d_fft); cudaFree(d_power); cudaFree(d_welch);
    cudaFree(d_blk_max); cudaFree(d_blk_bin);
    cudaFreeHost(h_raw); cudaFreeHost(h_power); cudaFreeHost(h_bmax); cudaFreeHost(h_bbin);
    cudaFreeHost(h_cf);
    rtlsdr_close(dev); viz_shutdown();
    return EXIT_SUCCESS;
}