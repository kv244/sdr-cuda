#pragma once
/*
 * adsb.h  —  ADS-B / Mode-S decoder types
 *
 * Decodes:
 *   DF17  Extended Squitter — airborne position (TC 9-18),
 *                              aircraft identification (TC 1-4),
 *                              airborne velocity (TC 19)
 *
 * Reference: ICAO Annex 10, RTCA DO-260B
 */

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>

#define ADSB_MAX_AIRCRAFT  256
#define ADSB_ICAO_NONE     0xFFFFFFFFu
#define ADSB_PREAMBLE_BITS 8          /* 8-bit preamble before 112 data bits */
#define ADSB_MSG_BITS     112

/* CPR (Compact Position Reporting) pair */
typedef struct {
    uint32_t lat_cpr;
    uint32_t lon_cpr;
    int      valid;
    DWORD    tick;
} CprFrame;

typedef struct {
    uint32_t icao;
    char     callsign[9];    /* 8 chars + NUL */
    double   lat, lon;       /* decoded WGS-84, NaN if unknown */
    float    altitude_ft;
    float    speed_kt;
    float    heading;
    float    vert_rate_fpm;
    int      on_ground;
    DWORD    last_seen;      /* GetTickCount() */

    CprFrame cpr_even, cpr_odd;
} AdsbAircraft;

typedef struct AdsbCtx AdsbCtx;
