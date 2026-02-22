#pragma once
/*
 * sweep.h  —  Multi-band frequency sweep scanner
 *
 * Mirrors the Python SWEEP_PLAN dict and run_sweep() function.
 *
 * Each SweepEntry describes one frequency band to visit:
 *   freq      — centre frequency in Hz
 *   threshold — raw linear power level above which a signal is flagged
 *               (same units as sweep_raw_to_power kernel output, i.e.
 *               unnormalised magnitude²; tune empirically per antenna)
 *   label     — human-readable name shown in the event log
 *   domain    — one of: "aviation", "maritime", "satellite", "cosmic"
 *
 * The sweep plan below mirrors the Python SWEEP_PLAN dict exactly:
 *   1090 MHz  ADS-B Mode-S     (aviation)
 *    162 MHz  AIS VHF          (maritime)
 *  137.1 MHz  NOAA APT         (satellite)
 *   1420 MHz  21-cm hydrogen   (cosmic)  — at the edge of RTL-SDR range;
 *             expect no signal without a dedicated LNA + dish
 */

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>
#include <rtl-sdr.h>
#include "viz.h"


/* ──────────────────────────── Types ────────────────────────────── */

#define SWEEP_LABEL_LEN  32
#define SWEEP_DOMAIN_LEN 16

typedef struct {
    uint32_t freq;                      /* centre frequency, Hz          */
    float    threshold;                 /* linear power flag threshold   */
    char     label [SWEEP_LABEL_LEN];   /* display name                  */
    char     domain[SWEEP_DOMAIN_LEN];  /* "aviation" / "maritime" / …   */
} SweepEntry;

#ifndef SWEEP_PLAN_DEFINED
extern "C" const SweepEntry SWEEP_PLAN[];
extern "C" const int        SWEEP_PLAN_LEN;
#endif

/* Opaque context — defined in sweep.cu */
typedef struct SweepCtx SweepCtx;

/* ──────────────────────────── Sweep plan ───────────────────────── */
/*
 * Defined in sweep.cu so it links into exactly one translation unit.
 * Other .cu files that need to pass SWEEP_PLAN to sweep_run_plan()
 * just include this header and use the extern declarations below.
 *
 * threshold values are conservative starting points:
 *   2000.0f ≈ a carrier visible ~10 dB above the thermal noise floor
 *   at 0 dB gain, 2.4 MS/s, RTL-SDR V3.  Adjust after bench testing.
 */

#ifndef SWEEP_PLAN_DEFINED
extern const SweepEntry SWEEP_PLAN[];
extern const int        SWEEP_PLAN_LEN;
#endif

/* ──────────────────────────── Public API ───────────────────────── */

/*
 * sweep_init  —  allocate GPU buffers and store device handle.
 * Must be called after rtlsdr_open() and before sweep_run_plan().
 */
SweepCtx *sweep_init(rtlsdr_dev_t *dev, uint32_t sample_rate);

/*
 * sweep_destroy  —  free all GPU/host memory and the context struct.
 * Safe to call with NULL.
 */
void sweep_destroy(SweepCtx *ctx);

/*
 * sweep_run_plan  —  hop through every entry in plan[], dwell, measure,
 * and post events to vs.  Checks vs->quit between hops so a long sweep
 * can be interrupted cleanly.
 *
 * spec_buf may be NULL; if non-NULL it receives the last dwell's power
 * array (SWEEP_FFT_SIZE floats) for external use.
 */
void sweep_run_plan(SweepCtx        *ctx,
                    const SweepEntry *plan,
                    int               plan_len,
                    float            *spec_buf,
                    VizState         *vs);
