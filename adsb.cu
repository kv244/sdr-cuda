/*
 * adsb.cu  —  ADS-B / Mode-S decoder
 *
 * Pipeline:
 *   1. CUDA kernel: detect Mode-S preamble in raw IQ → list of candidate
 *      sample offsets (one thread per sample, parallel scan).
 *   2. CPU: for each candidate, Manchester-decode 112 bits, check CRC24.
 *   3. CPU: parse DF17 message, update aircraft table.
 *   4. CPR decode: pair even+odd frames → WGS-84 lat/lon.
 *
 * ADS-B signal parameters (1090 MHz):
 *   Sample rate : 2.4 MS/s  (works; Nyquist for 1 Mbps OOK)
 *   Preamble    : 8 µs = ~19 samples at 2.4 MS/s — 4 pulses at known offsets
 *   Bit period  : 1 µs = ~2.4 samples  (oversample, round to 2 or 3)
 */

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include <cuda_runtime.h>

#include "adsb.h"
#include "map.h"

/* ──────────────────────────── Constants ────────────────────────── */

#define ADSB_SAMPLE_RATE   2400000u
/* Preamble pulse offsets in samples (at 2.4 MS/s, preamble = 19.2 samples) */
/* Pulses at 0, 1, 3.5, 4.5 µs → 0, 2, 8, 11 samples (rounded) */
#define P0   0
#define P1   2
#define P2   8
#define P3  11
#define PREAMBLE_LEN  16   /* samples to check for preamble pattern */
#define BIT_SAMPLES    2   /* samples per half-bit at 2.4 MS/s */
#define MSG_SAMPLES  (ADSB_MSG_BITS * BIT_SAMPLES * 2 + PREAMBLE_LEN + 4)

#define ADSB_BLOCK    256
#define MAX_CANDIDATES 4096

static inline void map_lock  (volatile LONG *lk) { while (InterlockedCompareExchange(lk,1,0)!=0) YieldProcessor(); }
static inline void map_unlock(volatile LONG *lk) { InterlockedExchange(lk, 0); }


/* Forward declarations from map.cu */
MapEntity map_make_aircraft(double lat, double lon, uint32_t icao,
                             float alt_ft, float spd_kt, float hdg);
void      map_add_entity(MapCtx *ctx, const MapEntity *e);

/* ──────────────────────────── Error macro ──────────────────────── */

#define CUDA_CHECK(c) do { cudaError_t _e=(c); if(_e!=cudaSuccess){ \
    fprintf(stderr,"[adsb CUDA] %s (%s:%d)\n",cudaGetErrorString(_e),\
    __FILE__,__LINE__); exit(EXIT_FAILURE); } } while(0)

/* ──────────────────────────── CUDA kernel ──────────────────────── */

/*
 * adsb_find_preambles  —  parallel preamble detector.
 *
 * Input: power spectrum (magnitude²) computed from raw IQ.
 *        Each thread checks one sample as a potential preamble start.
 *
 * A valid Mode-S preamble has:
 *   high at [0], [2], [8], [11]
 *   low  at [1], [3..7], [9], [10], [12..15]
 *
 * We use a simplified energy ratio test:
 *   sum_high / sum_low > PREAMBLE_RATIO_THRESH
 */
__global__
__launch_bounds__(ADSB_BLOCK)
void adsb_find_preambles(const float * __restrict__ mag2,
                          int          * __restrict__ candidates,
                          int          * __restrict__ n_candidates,
                          int           n_samples,
                          float         threshold)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i + MSG_SAMPLES >= n_samples) return;

    const float *p = mag2 + i;

    float hi = p[P0] + p[P1] + p[P2] + p[P3];
    float lo = p[1]  + p[3]  + p[4]  + p[5]  +
               p[6]  + p[7]  + p[9]  + p[10] +
               p[12] + p[13] + p[14] + p[15];

    if (lo < 1e-12f) return;
    if (hi / lo < threshold) return;

    int idx = atomicAdd(n_candidates, 1);
    if (idx < MAX_CANDIDATES)
        candidates[idx] = i;
}

/* ──────────────────────────── CRC24 ───────────────────────────── */

static const uint32_t CRC24_GENERATOR = 0xFFF409u;

static uint32_t crc24(const uint8_t *msg, int nbytes)
{
    uint32_t crc = 0;
    for (int i = 0; i < nbytes; i++) {
        crc ^= (uint32_t)msg[i] << 16;
        for (int b = 0; b < 8; b++) {
            crc <<= 1;
            if (crc & 0x1000000u) crc ^= CRC24_GENERATOR;
        }
    }
    return crc & 0xFFFFFFu;
}

/* ──────────────────────────── Manchester decode ────────────────── */

/*
 * Decode one Mode-S message from raw magnitude² samples.
 * Returns 1 on CRC pass, 0 on fail.
 * msg_out: 14-byte buffer (112 bits).
 */
static int manchester_decode(const float *mag2, int offset, uint8_t *msg_out)
{
    const float *p = mag2 + offset + PREAMBLE_LEN;
    memset(msg_out, 0, 14);

    for (int bit = 0; bit < ADSB_MSG_BITS; bit++) {
        /* Each bit: two half-symbols of BIT_SAMPLES samples each */
        int s0 = bit * BIT_SAMPLES * 2;
        int s1 = s0 + BIT_SAMPLES;
        float h0 = 0.0f, h1 = 0.0f;
        for (int k = 0; k < BIT_SAMPLES; k++) {
            h0 += p[s0 + k];
            h1 += p[s1 + k];
        }
        int b = (h0 > h1) ? 1 : 0;
        msg_out[bit / 8] |= (uint8_t)(b << (7 - (bit & 7)));
    }

    /* CRC check: last 3 bytes of msg are the CRC */
    uint32_t computed = crc24(msg_out, 11);
    uint32_t received = ((uint32_t)msg_out[11] << 16) |
                         ((uint32_t)msg_out[12] <<  8) |
                          (uint32_t)msg_out[13];
    return (computed == received);
}

/* ──────────────────────────── CPR decode ───────────────────────── */

/* Global CPR decode (airborne).  Reference: ICAO Doc 9684 section C.2.6 */
static int cpr_decode_global(uint32_t lat_e, uint32_t lon_e,
                               uint32_t lat_o, uint32_t lon_o,
                               double *out_lat, double *out_lon)
{
    const double Nz = 60.0;
    double dLat_e = 360.0 / (4*Nz);
    double dLat_o = 360.0 / (4*Nz - 1);

    double lat_cpr_e = lat_e / 131072.0;
    double lat_cpr_o = lat_o / 131072.0;
    double lon_cpr_e = lon_e / 131072.0;
    double lon_cpr_o = lon_o / 131072.0;

    double j = floor(59.0 * lat_cpr_e - 60.0 * lat_cpr_o + 0.5);
    double lat_e_dec = dLat_e * (fmod(j, 60.0) + lat_cpr_e);
    double lat_o_dec = dLat_o * (fmod(j, 59.0) + lat_cpr_o);

    if (lat_e_dec >= 270.0) lat_e_dec -= 360.0;
    if (lat_o_dec >= 270.0) lat_o_dec -= 360.0;

    /* Check NL consistency */
    auto nl = [](double lat) -> int {
        if (fabs(lat) >= 87.0) return 1;
        double a = 1.0 - cos(M_PI / (2.0 * 15.0));  /* NZ = 15 approximation */
        double b = cos(M_PI / 180.0 * fabs(lat));
        return (int)floor(2.0 * M_PI / acos(1.0 - a / (b*b)));
    };
    if (nl(lat_e_dec) != nl(lat_o_dec)) return 0;   /* lat zones differ */

    /* Use the more recent frame (here we always use even as reference) */
    *out_lat = lat_e_dec;
    int NL = nl(lat_e_dec);
    int ni = (NL > 1) ? NL : 1;
    double dLon = 360.0 / ni;
    double m = floor(lon_cpr_e * (NL - 1) - lon_cpr_o * NL + 0.5);
    *out_lon = dLon * (fmod(m, (double)ni) + lon_cpr_e);
    if (*out_lon >= 180.0) *out_lon -= 360.0;
    return 1;
}

/* ──────────────────────────── Aircraft table ───────────────────── */

static AdsbAircraft *find_or_create(AdsbCtx *ctx, uint32_t icao);

/* ──────────────────────────── Message parser ───────────────────── */

static void parse_df17(AdsbCtx *ctx, MapCtx *map, const uint8_t *msg)
{
    uint32_t icao = ((uint32_t)msg[1] << 16) |
                    ((uint32_t)msg[2] <<  8) |
                     (uint32_t)msg[3];
    uint8_t tc = msg[4] >> 3;   /* type code */

    AdsbAircraft *ac = find_or_create(ctx, icao);
    if (!ac) return;
    ac->last_seen = GetTickCount();

    /* ── TC 1–4: Aircraft identification ── */
    if (tc >= 1 && tc <= 4) {
        static const char charset[] =
            "#ABCDEFGHIJKLMNOPQRSTUVWXYZ#####_###############0123456789######";
        uint64_t bits = 0;
        for (int i = 4; i < 11; i++) bits = (bits << 8) | msg[i];
        char cs[9] = {0};
        for (int i = 0; i < 8; i++)
            cs[7-i] = charset[(bits >> (i*6)) & 0x3F];
        /* Trim trailing spaces */
        for (int i = 7; i >= 0 && (cs[i] == '_' || cs[i] == ' '); i--)
            cs[i] = '\0';
        strncpy(ac->callsign, cs, 8);
        // if (ac->callsign[0]) strncpy(ac->label, ac->callsign, MAP_LABEL_LEN-1);
        printf("[ADS-B] %06X  callsign=%s\n", icao, ac->callsign);
    }

    /* ── TC 9–18: Airborne position ── */
    if (tc >= 9 && tc <= 18) {
        int    alt_raw = ((msg[5] & 0xFF) << 4) | (msg[6] >> 4);
        /* Gillham code: bit 11 (Q) determines encoding */
        int Q = (alt_raw >> 4) & 1;
        if (Q) {
            int n = ((alt_raw & 0xFE0) >> 1) | (alt_raw & 0x0F);
            ac->altitude_ft = (float)(n * 25 - 1000);
        }

        int     frame = (msg[6] >> 2) & 1;   /* 0=even, 1=odd */
        uint32_t lat_cpr = ((uint32_t)(msg[6] & 0x03) << 15) |
                            ((uint32_t) msg[7]          << 7)  |
                             (msg[8] >> 1);
        uint32_t lon_cpr = ((uint32_t)(msg[8] & 0x01) << 16) |
                            ((uint32_t) msg[9]          << 8)  |
                             msg[10];

        CprFrame *cf = frame ? &ac->cpr_odd : &ac->cpr_even;
        cf->lat_cpr = lat_cpr;
        cf->lon_cpr = lon_cpr;
        cf->valid   = 1;
        cf->tick    = GetTickCount();

        /* Try global decode if both frames present and recent (< 10 s) */
        if (ac->cpr_even.valid && ac->cpr_odd.valid) {
            DWORD diff = (ac->cpr_even.tick > ac->cpr_odd.tick)
                         ? ac->cpr_even.tick - ac->cpr_odd.tick
                         : ac->cpr_odd.tick  - ac->cpr_even.tick;
            if (diff < 10000) {
                double lat, lon;
                if (cpr_decode_global(ac->cpr_even.lat_cpr, ac->cpr_even.lon_cpr,
                                       ac->cpr_odd.lat_cpr,  ac->cpr_odd.lon_cpr,
                                       &lat, &lon))
                {
                    ac->lat = lat; ac->lon = lon;
                    printf("[ADS-B] %06X  pos=(%.4f, %.4f)  alt=%.0f ft\n",
                           icao, lat, lon, ac->altitude_ft);

                    /* Post to map */
                    if (map) {
                        MapEntity e = map_make_aircraft(
                            lat, lon, icao,
                            ac->altitude_ft, ac->speed_kt, ac->heading);
                        if (ac->callsign[0])
                            strncpy(e.label, ac->callsign, MAP_LABEL_LEN-1);
                        map_add_entity(map, &e);
                    }
                }
            }
        }
    }

    /* ── TC 19: Airborne velocity ── */
    if (tc == 19) {
        int sub = msg[4] & 0x07;
        if (sub == 1 || sub == 2) {
            int dew = ((msg[5] & 0x03) << 8) | msg[6];
            int dns = ((msg[7] & 0x7F) << 3) | (msg[8] >> 5);
            int sew = (msg[5] >> 2) & 1;
            int sns = (msg[7] >> 7) & 1;
            float vew = (float)(dew - 1) * (sew ? -1 : 1);
            float vns = (float)(dns - 1) * (sns ? -1 : 1);
            ac->speed_kt  = sqrtf(vew*vew + vns*vns);
            ac->heading   = fmodf(atan2f(vew, vns) * 180.0f / (float)M_PI
                                  + 360.0f, 360.0f);
            int vr_sign   = (msg[8] >> 3) & 1;
            int vr_raw    = ((msg[8] & 0x07) << 6) | (msg[9] >> 2);
            ac->vert_rate_fpm = (float)(vr_raw - 1) * 64.0f * (vr_sign ? -1 : 1);
        }
    }
}

/* ──────────────────────────── AdsbCtx ─────────────────────────── */

struct AdsbCtx {
    AdsbAircraft aircraft[ADSB_MAX_AIRCRAFT];
    int          n_aircraft;
    volatile LONG lock;

    /* GPU buffers */
    float   *d_mag2;
    int     *d_candidates;
    int     *d_n_candidates;
    int      max_samples;

    /* Host candidate buffer */
    int     *h_candidates;

    cudaStream_t stream;
};

static AdsbAircraft *find_or_create(AdsbCtx *ctx, uint32_t icao)
{
    /* Search existing */
    for (int i = 0; i < ctx->n_aircraft; i++)
        if (ctx->aircraft[i].icao == icao) return &ctx->aircraft[i];
    /* Create */
    if (ctx->n_aircraft >= ADSB_MAX_AIRCRAFT) {
        /* Evict oldest */
        int oldest = 0;
        DWORD oldest_tick = ctx->aircraft[0].last_seen;
        for (int i = 1; i < ctx->n_aircraft; i++)
            if (ctx->aircraft[i].last_seen < oldest_tick) {
                oldest_tick = ctx->aircraft[i].last_seen;
                oldest = i;
            }
        memset(&ctx->aircraft[oldest], 0, sizeof(AdsbAircraft));
        ctx->aircraft[oldest].icao = icao;
        ctx->aircraft[oldest].lat  = NAN;
        ctx->aircraft[oldest].lon  = NAN;
        return &ctx->aircraft[oldest];
    }
    AdsbAircraft *ac = &ctx->aircraft[ctx->n_aircraft++];
    memset(ac, 0, sizeof(AdsbAircraft));
    ac->icao = icao;
    ac->lat  = NAN; ac->lon = NAN;
    return ac;
}

/* ──────────────────────────── Public API ───────────────────────── */

AdsbCtx *adsb_init(int max_samples)
{
    AdsbCtx *ctx = (AdsbCtx *)calloc(1, sizeof(AdsbCtx));
    if (!ctx) return NULL;
    ctx->max_samples = max_samples;

    CUDA_CHECK(cudaMalloc(&ctx->d_mag2,        max_samples * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ctx->d_candidates,  MAX_CANDIDATES * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&ctx->d_n_candidates, sizeof(int)));
    CUDA_CHECK(cudaMallocHost(&ctx->h_candidates, MAX_CANDIDATES * sizeof(int)));
    CUDA_CHECK(cudaStreamCreate(&ctx->stream));

    printf("[adsb] Initialised  max_samples=%d\n", max_samples);
    return ctx;
}

void adsb_destroy(AdsbCtx *ctx)
{
    if (!ctx) return;
    CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    CUDA_CHECK(cudaStreamDestroy(ctx->stream));
    cudaFree(ctx->d_mag2);
    cudaFree(ctx->d_candidates);
    cudaFree(ctx->d_n_candidates);
    cudaFreeHost(ctx->h_candidates);
    free(ctx);
}

/*
 * adsb_process  —  run the full ADS-B decode pipeline on a block of
 * magnitude² samples (already computed by the main power kernel).
 *
 * mag2_host : float[n_samples] — linear power, not dB
 * n_samples : number of samples
 * map       : entity map to post decoded aircraft into (may be NULL)
 */
void adsb_process(AdsbCtx *ctx, const float *mag2_host,
                   int n_samples, MapCtx *map)
{
    if (n_samples > ctx->max_samples) n_samples = ctx->max_samples;

    /* H→D mag² */
    CUDA_CHECK(cudaMemcpyAsync(ctx->d_mag2, mag2_host,
                               n_samples * sizeof(float),
                               cudaMemcpyHostToDevice, ctx->stream));

    /* Clear candidate count */
    CUDA_CHECK(cudaMemsetAsync(ctx->d_n_candidates, 0, sizeof(int),
                               ctx->stream));

    /* Preamble scan */
    int grd = (n_samples + ADSB_BLOCK - 1) / ADSB_BLOCK;
    adsb_find_preambles<<<grd, ADSB_BLOCK, 0, ctx->stream>>>(
        ctx->d_mag2, ctx->d_candidates, ctx->d_n_candidates,
        n_samples, 3.0f);   /* ratio threshold */

    /* D→H */
    int n_cand = 0;
    CUDA_CHECK(cudaMemcpyAsync(&n_cand, ctx->d_n_candidates, sizeof(int),
                               cudaMemcpyDeviceToHost, ctx->stream));
    CUDA_CHECK(cudaMemcpyAsync(ctx->h_candidates, ctx->d_candidates,
                               MAX_CANDIDATES * sizeof(int),
                               cudaMemcpyDeviceToHost, ctx->stream));
    CUDA_CHECK(cudaStreamSynchronize(ctx->stream));

    if (n_cand > MAX_CANDIDATES) n_cand = MAX_CANDIDATES;

    /* CPU: decode each candidate */
    uint8_t msg[14];
    for (int i = 0; i < n_cand; i++) {
        int off = ctx->h_candidates[i];
        if (off + MSG_SAMPLES >= n_samples) continue;
        if (!manchester_decode(mag2_host, off, msg)) continue;

        int df = msg[0] >> 3;
        if (df == 17)          /* DF17 = Extended Squitter */
            parse_df17(ctx, map, msg);
    }
}

void adsb_expire(AdsbCtx *ctx, uint32_t ttl_ms)
{
    DWORD now = GetTickCount();
    map_lock(&ctx->lock);
    for (int i = 0; i < ctx->n_aircraft; ) {
        if ((now - ctx->aircraft[i].last_seen) > ttl_ms) {
            ctx->aircraft[i] = ctx->aircraft[--ctx->n_aircraft];
        } else i++;
    }
    map_unlock(&ctx->lock);
}
