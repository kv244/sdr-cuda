/*
 * ais.cu  —  AIS NRZI + HDLC + payload decoder
 *
 * AIS is 9600 bps GMSK on 162.025 MHz (ch B) / 162.000 MHz (ch A).
 * At 2.4 MS/s sample rate: 250 samples per bit.
 * FM discriminator → NRZI → bit destuff → HDLC frame → payload decode.
 *
 * No CUDA kernel: at 9600 bps, the bit-level decode is trivial on CPU.
 * The only compute-intensive step is the FM demodulation (phase diff),
 * which runs as a simple host loop over a 256k sample block (< 1 ms).
 */

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "ais.h"
#include "map.h"

static inline void map_lock  (volatile LONG *lk) { while (InterlockedCompareExchange(lk,1,0)!=0) YieldProcessor(); }
static inline void map_unlock(volatile LONG *lk) { InterlockedExchange(lk, 0); }
/* Forward declarations from map.cu */
MapEntity map_make_vessel(double lat, double lon, uint32_t mmsi,
                          float spd_kt, float hdg);
void      map_add_entity(MapCtx *ctx, const MapEntity *e);

/* ──────────────────────────── Constants ────────────────────────── */

#define AIS_SAMPLE_RATE   2400000u
#define AIS_BAUD          9600u
#define AIS_SPB           (AIS_SAMPLE_RATE / AIS_BAUD)   /* 250 samples/bit */
#define AIS_MAX_FRAME_BITS 256
#define HDLC_FLAG         0x7Eu

/* ──────────────────────────── CRC-16 CCITT ─────────────────────── */

static uint16_t crc16_ccitt(const uint8_t *data, int nbits)
{
    uint16_t crc = 0xFFFF;
    int nbytes = nbits / 8;
    for (int i = 0; i < nbytes; i++) {
        crc ^= (uint16_t)data[i] << 8;
        for (int b = 0; b < 8; b++)
            crc = (crc & 0x8000) ? (crc << 1) ^ 0x1021 : (crc << 1);
    }
    return crc;
}

/* ──────────────────────────── FM demodulator ───────────────────── */

/*
 * fm_demod  —  compute instantaneous frequency (phase difference) from IQ.
 * Output: float[n-1], each sample is phase diff in radians.
 */
static void fm_demod(const float *i_buf, const float *q_buf,
                     float *phase_diff, int n)
{
    for (int k = 1; k < n; k++) {
        /* Phase diff = arg(s[k] × conj(s[k-1])) */
        float re = i_buf[k] * i_buf[k-1] + q_buf[k] * q_buf[k-1];
        float im = q_buf[k] * i_buf[k-1] - i_buf[k] * q_buf[k-1];
        phase_diff[k-1] = atan2f(im, re);
    }
}

/* ──────────────────────────── Clock recovery ───────────────────── */

/*
 * Simple zero-crossing clock recovery.
 * Samples the demodulated signal at the estimated bit centres.
 * Returns number of bits extracted.
 */
static int extract_bits(const float *phase_diff, int n,
                         uint8_t *bits, int max_bits)
{
    int   count    = 0;
    int   spb      = AIS_SPB;
    float offset   = spb / 2.0f;   /* start at centre of first bit */
    int   prev_bit = 0;

    for (float pos = offset; pos < (float)n && count < max_bits; pos += spb) {
        int idx = (int)pos;
        if (idx >= n) break;
        bits[count++] = (phase_diff[idx] > 0.0f) ? 1 : 0;
    }
    return count;
}

/* ──────────────────────────── NRZI decode ──────────────────────── */

/* NRZI: bit = 0 means transition, 1 means no transition */
static void nrzi_decode(uint8_t *bits, int n)
{
    int prev = 0;
    for (int i = 0; i < n; i++) {
        int cur  = bits[i];
        bits[i]  = (cur == prev) ? 1 : 0;
        prev     = cur;
    }
}

/* ──────────────────────────── HDLC frame extractor ─────────────── */

typedef struct {
    uint8_t data[AIS_MAX_FRAME_BITS / 8 + 4];
    int     n_bits;
} HdlcFrame;

/*
 * Scan the bit stream for HDLC frames (flag 0x7E delimiter, bit-unstuffed).
 * Returns number of frames found.
 */
static int hdlc_extract(const uint8_t *bits, int n_bits,
                          HdlcFrame *frames, int max_frames)
{
    int n_frames = 0;
    int i = 0;

    while (i < n_bits - 8 && n_frames < max_frames) {
        /* Look for HDLC flag: 01111110 */
        uint8_t byte = 0;
        for (int b = 0; b < 8; b++)
            byte = (byte << 1) | bits[i + b];
        if (byte != HDLC_FLAG) { i++; continue; }
        i += 8;   /* skip flag */

        /* Extract frame until next flag, bit-destuffing as we go */
        HdlcFrame *fr = &frames[n_frames];
        fr->n_bits    = 0;
        int ones = 0;

        while (i < n_bits) {
            uint8_t b = bits[i++];
            if (b == 1) {
                ones++;
                if (fr->n_bits < (int)sizeof(fr->data) * 8)
                    fr->data[fr->n_bits / 8] |=
                        (1 << (7 - (fr->n_bits & 7)));
                fr->n_bits++;
                if (ones == 6) {
                    /* six consecutive ones = flag or abort */
                    if (i < n_bits && bits[i] == 0) {
                        i++;   /* stuffed zero — drop and continue */
                    } else {
                        /* End flag */
                        break;
                    }
                    ones = 0;
                }
            } else {
                ones = 0;
                fr->n_bits++;
            }
        }

        if (fr->n_bits >= 168) {   /* minimum valid AIS frame: 168 bits */
            /* Verify CRC */
            int pay_bits = fr->n_bits - 16;
            uint16_t comp = crc16_ccitt(fr->data, pay_bits);
            uint16_t recv = ((uint16_t)fr->data[pay_bits/8]     << 8) |
                             (uint16_t)fr->data[pay_bits/8 + 1];
            if (comp == (~recv & 0xFFFF))
                n_frames++;
            else
                memset(fr->data, 0, sizeof(fr->data));
        }
    }
    return n_frames;
}

/* ──────────────────────────── AIS payload parser ───────────────── */

/* Read n bits starting at bit offset from byte array, MSB first */
static uint32_t ais_bits(const uint8_t *data, int offset, int n)
{
    uint32_t val = 0;
    for (int i = 0; i < n; i++) {
        int byte_i = (offset + i) / 8;
        int bit_i  = 7 - ((offset + i) & 7);
        val = (val << 1) | ((data[byte_i] >> bit_i) & 1);
    }
    return val;
}

static int32_t ais_bits_signed(const uint8_t *data, int offset, int n)
{
    uint32_t v = ais_bits(data, offset, n);
    if (v & (1u << (n-1))) v |= ~((1u << n) - 1);  /* sign-extend */
    return (int32_t)v;
}

struct AisCtx {
    AisVessel vessels[AIS_MAX_VESSELS];
    int       n_vessels;
    volatile LONG lock;

    /* FM demod scratch (heap-allocated, reused each call) */
    float    *phase_diff;
    uint8_t  *bits;
    int       scratch_n;
};

static AisVessel *ais_find_or_create(AisCtx *ctx, uint32_t mmsi)
{
    for (int i = 0; i < ctx->n_vessels; i++)
        if (ctx->vessels[i].mmsi == mmsi) return &ctx->vessels[i];
    if (ctx->n_vessels >= AIS_MAX_VESSELS) {
        int oldest = 0; DWORD t = ctx->vessels[0].last_seen;
        for (int i = 1; i < ctx->n_vessels; i++)
            if (ctx->vessels[i].last_seen < t) { t = ctx->vessels[i].last_seen; oldest = i; }
        memset(&ctx->vessels[oldest], 0, sizeof(AisVessel));
        ctx->vessels[oldest].mmsi = mmsi;
        ctx->vessels[oldest].lat = NAN; ctx->vessels[oldest].lon = NAN;
        return &ctx->vessels[oldest];
    }
    AisVessel *v = &ctx->vessels[ctx->n_vessels++];
    memset(v, 0, sizeof(AisVessel));
    v->mmsi = mmsi; v->lat = NAN; v->lon = NAN;
    return v;
}

static void parse_ais_frame(AisCtx *ctx, MapCtx *map, const HdlcFrame *fr)
{
    int msg_type = ais_bits(fr->data, 0, 6);
    uint32_t mmsi = ais_bits(fr->data, 8, 30);
    if (mmsi == 0) return;

    /* Type 1, 2, 3: Class A position report */
    /* Type 18: Class B position report */
    if (msg_type == 1 || msg_type == 2 || msg_type == 3 || msg_type == 18) {
        int32_t lon_raw = ais_bits_signed(fr->data, 61, 28);
        int32_t lat_raw = ais_bits_signed(fr->data, 89, 27);
        uint32_t sog_raw = ais_bits(fr->data, 50, 10);
        uint32_t cog_raw = ais_bits(fr->data, 116, 12);
        uint32_t hdg_raw = ais_bits(fr->data, 128, 9);

        double lon = lon_raw / 600000.0;
        double lat = lat_raw / 600000.0;
        float  sog = sog_raw / 10.0f;
        float  cog = cog_raw / 10.0f;
        float  hdg = (hdg_raw == 511) ? cog : (float)hdg_raw;

        /* Validity check */
        if (lat < -90.0 || lat > 90.0 || lon < -180.0 || lon > 180.0) return;
        if (lon_raw == 0x6791AC0 || lat_raw == 0x3412140) return; /* not available */

        map_lock(&ctx->lock);
        AisVessel *v = ais_find_or_create(ctx, mmsi);
        v->lat       = lat;   v->lon   = lon;
        v->speed_kt  = sog;   v->cog   = cog;
        v->heading   = hdg;   v->last_seen = GetTickCount();
        if (msg_type <= 3) v->nav_status = ais_bits(fr->data, 38, 4);
        map_unlock(&ctx->lock);

        printf("[AIS] MMSI=%u  pos=(%.4f, %.4f)  sog=%.1fkt  hdg=%.0f\n",
               mmsi, lat, lon, sog, hdg);

        if (map) {
            MapEntity e = map_make_vessel(lat, lon, mmsi, sog, hdg);
            map_add_entity(map, &e);
        }
    }
}

/* ──────────────────────────── Public API ───────────────────────── */

AisCtx *ais_init(int max_samples)
{
    AisCtx *ctx = (AisCtx *)calloc(1, sizeof(AisCtx));
    if (!ctx) return NULL;
    ctx->phase_diff  = (float   *)malloc(max_samples * sizeof(float));
    ctx->bits        = (uint8_t *)malloc(max_samples * sizeof(uint8_t));
    ctx->scratch_n   = max_samples;
    printf("[ais] Initialised  max_samples=%d\n", max_samples);
    return ctx;
}

void ais_destroy(AisCtx *ctx)
{
    if (!ctx) return;
    free(ctx->phase_diff);
    free(ctx->bits);
    free(ctx);
}

/*
 * ais_process  —  demodulate and decode one block of IQ samples.
 * i_buf, q_buf : float[n_samples] separated I and Q components.
 */
void ais_process(AisCtx *ctx, const float *i_buf, const float *q_buf,
                  int n_samples, MapCtx *map)
{
    if (n_samples > ctx->scratch_n) n_samples = ctx->scratch_n;

    /* FM demodulate */
    fm_demod(i_buf, q_buf, ctx->phase_diff, n_samples);

    /* Extract bits with clock recovery */
    int n_bits = extract_bits(ctx->phase_diff, n_samples - 1,
                              ctx->bits, n_samples);

    /* NRZI decode */
    nrzi_decode(ctx->bits, n_bits);

    /* HDLC frame extraction */
    HdlcFrame frames[16];
    int n_frames = hdlc_extract(ctx->bits, n_bits, frames, 16);

    /* Decode each valid frame */
    for (int i = 0; i < n_frames; i++)
        parse_ais_frame(ctx, map, &frames[i]);
}

void ais_expire(AisCtx *ctx, uint32_t ttl_ms)
{
    DWORD now = GetTickCount();
    map_lock(&ctx->lock);
    for (int i = 0; i < ctx->n_vessels; ) {
        if ((now - ctx->vessels[i].last_seen) > ttl_ms) {
            ctx->vessels[i] = ctx->vessels[--ctx->n_vessels];
        } else i++;
    }
    map_unlock(&ctx->lock);
}
