#pragma once
/*
 * ais.h  —  AIS (Automatic Identification System) decoder types
 *
 * Decodes NMEA VDM payload from raw IQ at 162 MHz.
 * Handles message types 1, 2, 3 (Class A position report)
 * and type 18 (Class B position report).
 *
 * Physical layer: GMSK, 9600 bps, NRZI + bit stuffing on 162.0/162.025 MHz.
 * We demodulate in software after FM discriminator (phase difference).
 */

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>

#define AIS_MAX_VESSELS 512
#define AIS_MMSI_NONE   0u

typedef struct {
    uint32_t mmsi;
    double   lat, lon;       /* NaN if unknown */
    float    speed_kt;       /* 0.1 kt units in raw */
    float    heading;        /* degrees true */
    float    cog;            /* course over ground */
    int      nav_status;     /* 0=underway, 1=at anchor, etc. */
    DWORD    last_seen;
} AisVessel;

typedef struct AisCtx AisCtx;
