#pragma once
/*
 * viz.h  —  ImGui + OpenGL visualisation shared types and API
 */

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>

/* ──────────────────────────── Constants ──────────────────────────── */

#define VIZ_SPEC_W        1024    /* Resolution of the spectrum/waterfall width */
#define VIZ_WATER_H        512    /* Number of rows in the waterfall history */
#define VIZ_DB_MIN      -120.0f    /* Default floor for dB scaling */
#define VIZ_DB_MAX         0.0f    /* Default ceiling for dB scaling */

#define MAX_PEAKS_VIZ       16    /* Max peaks to highlight on display */
#define MAX_EVENTS         100    /* Max number of messages in the event log */
#define MAX_EVENT_LEN      128    /* Max length of a single event message */

/* ──────────────────────────── Types ──────────────────────────────── */

/* Forward declaration for map context (defined in map.h) */
typedef struct MapCtx MapCtx;

typedef struct {
    int   bin;
    float snr;
    float freq_mhz;
} VizPeak;

typedef struct {
    DWORD tick;                   /* Timestamp from GetTickCount() */
    char  text[MAX_EVENT_LEN];
} VizEvent;

typedef struct {
    /* Hardware / SDR State */
    uint32_t center_freq;
    uint32_t sample_rate;
    uint32_t freq_min;
    uint32_t freq_max;

    /* Spectrum Metrics */
    float    noise_floor_db;      /* Current noise floor in dBFS */
    float    peak_snr;            /* Max SNR in current frame */
    float    peak_freq_mhz;       /* Frequency of the highest peak */
    long     frame_count;

    /* Peaks for Display */
    VizPeak  peaks[MAX_PEAKS_VIZ];
    int      n_peaks;

    /* Thread-safe Event Log (Circular Buffer) */
    VizEvent events[MAX_EVENTS];
    int      event_count;
    int      event_head;

    /* Control Signals */
    volatile LONG quit;           /* Signal to shut down threads */
    volatile LONG needs_retune;   /* Flag: user requested frequency change */
    volatile LONG pending_freq;   /* Target frequency for retune */
    
    /* Thread Synchronisation */
    volatile LONG lock;           /* Spinlock for shared state access */
} VizState;

/* ──────────────────────────── Public API ─────────────────────────── */

/* Init and Lifecycle */
void viz_init(VizState *vs, int window_w, int window_h);
int  viz_render(VizState *vs);
void viz_shutdown(void);

/* Data Ingest (called from SDR thread) */
void viz_push_spectrum(const float *full_power_linear, int fft_size, float ref_power);

/* Map Integration */
void viz_set_map(MapCtx *map_ctx);

/* ──────────────────────────── Helpers ────────────────────────────── */

/* Thread-safe lock acquisition */
static inline void viz_lock(VizState *vs) {
    while (InterlockedCompareExchange(&vs->lock, 1, 0) != 0) {
        YieldProcessor();
    }
}

/* Thread-safe lock release */
static inline void viz_unlock(VizState *vs) {
    InterlockedExchange(&vs->lock, 0);
}

/* Push a new message to the circular event log */
static inline void viz_post_event(VizState *vs, const char *msg) {
    viz_lock(vs);
    int idx = (vs->event_head + vs->event_count) % MAX_EVENTS;
    if (vs->event_count < MAX_EVENTS) {
        vs->event_count++;
    } else {
        vs->event_head = (vs->event_head + 1) % MAX_EVENTS;
    }
    vs->events[idx].tick = GetTickCount();
    strncpy(vs->events[idx].text, msg, MAX_EVENT_LEN - 1);
    viz_unlock(vs);
}

/* Signal a frequency change request to the SDR thread */
static inline void viz_request_retune(VizState *vs, int32_t step_hz) {
    viz_lock(vs);
    uint32_t next = vs->center_freq + step_hz;
    /* Safety clamp based on RTL-SDR hardware limits */
    if (next >= vs->freq_min && next <= vs->freq_max) {
        InterlockedExchange(&vs->pending_freq, (LONG)next);
        InterlockedExchange(&vs->needs_retune, 1);
    }
    viz_unlock(vs);
}