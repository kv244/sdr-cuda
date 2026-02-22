#pragma once
/*
 * map.h  —  OSM tile map renderer shared types
 *
 * Coordinate system: WGS-84 lat/lon (degrees).
 * Tile system: OpenStreetMap slippy map (z/x/y).
 *
 * Map entity types posted by decoders and the anomaly detector:
 *   MAP_ENTITY_RECEIVER  — your antenna location (one, permanent)
 *   MAP_ENTITY_AIRCRAFT  — ADS-B decoded aircraft
 *   MAP_ENTITY_VESSEL    — AIS decoded ship
 *   MAP_ENTITY_ANOMALY   — generic anomaly from sweep detector
 */

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>

/* ──────────────────────────── Entity types ─────────────────────── */

typedef enum {
    MAP_ENTITY_RECEIVER = 0,
    MAP_ENTITY_AIRCRAFT,
    MAP_ENTITY_VESSEL,
    MAP_ENTITY_ANOMALY,
} MapEntityType;

/* RGBA colour for each entity type */
#define MAP_COL_RECEIVER  0xFF00FF00u   /* green  */
#define MAP_COL_AIRCRAFT  0xFF00CCFFu   /* cyan   */
#define MAP_COL_VESSEL    0xFF0066FFu   /* blue   */
#define MAP_COL_ANOMALY   0xFF2222FFu   /* red    */

#define MAP_LABEL_LEN  32
#define MAX_MAP_ENTITIES 512

typedef struct {
    MapEntityType type;
    double        lat, lon;           /* WGS-84 degrees             */
    char          label[MAP_LABEL_LEN];
    DWORD         tick;               /* GetTickCount() at creation  */
    uint32_t      ttl_ms;            /* 0 = permanent               */

    /* Type-specific extras */
    union {
        struct { uint32_t icao; float altitude_ft; float speed_kt; float heading; } aircraft;
        struct { uint32_t mmsi; float speed_kt;    float heading;               } vessel;
        struct { float    snr;  float freq_mhz;                                 } anomaly;
    };
} MapEntity;

/* ──────────────────────────── Tile config ──────────────────────── */

#define MAP_TILE_SIZE     256          /* OSM tiles are 256×256 px   */
#define MAP_ZOOM_DEFAULT  10
#define MAP_ZOOM_MIN       4
#define MAP_ZOOM_MAX      17
#define MAP_TILE_CACHE_DIR "tile_cache"   /* relative to exe           */
#define MAP_MAX_TILES     256             /* max tiles held in GPU mem  */

/* OSM tile URL template — swap for any compatible tile server */
#define MAP_TILE_URL_FMT \
    "https://tile.openstreetmap.org/%d/%d/%d.png"

/* WinInet user-agent — OSM usage policy requires identification */
#define MAP_USER_AGENT  "RTL-SDR-CUDA-Detector/1.0 (educational use)"

/* ──────────────────────────── Opaque handle ────────────────────── */
typedef struct MapCtx MapCtx;

/* ──────────────────────────── Geo math helpers ─────────────────── */

#include <math.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* Degrees → radians */
static inline double deg2rad(double d) { return d * M_PI / 180.0; }

/* Lat/lon → OSM tile X,Y at zoom z */
static inline void latlon_to_tile(double lat, double lon, int z,
                                   int *tx, int *ty)
{
    double n = (double)(1 << z);
    *tx = (int)floor((lon + 180.0) / 360.0 * n);
    double lat_r = deg2rad(lat);
    *ty = (int)floor((1.0 - log(tan(lat_r) + 1.0/cos(lat_r)) / M_PI) / 2.0 * n);
}

/* OSM tile top-left → lat/lon */
static inline void tile_to_latlon(int tx, int ty, int z,
                                   double *lat, double *lon)
{
    double n = (double)(1 << z);
    *lon = tx / n * 360.0 - 180.0;
    double lat_r = atan(sinh(M_PI * (1.0 - 2.0 * ty / n)));
    *lat = lat_r * 180.0 / M_PI;
}

/* Lat/lon → pixel offset within a tile grid anchored at (tile_x0, tile_y0) */
static inline void latlon_to_pixel(double lat, double lon,
                                    int tile_x0, int tile_y0, int zoom,
                                    float *px, float *py)
{
    double n    = (double)(1 << zoom);
    double world_x = (lon + 180.0) / 360.0 * n * MAP_TILE_SIZE;
    double lat_r   = deg2rad(lat);
    double world_y = (1.0 - log(tan(lat_r) + 1.0/cos(lat_r)) / M_PI)
                     / 2.0 * n * MAP_TILE_SIZE;
    *px = (float)(world_x - tile_x0 * MAP_TILE_SIZE);
    *py = (float)(world_y - tile_y0 * MAP_TILE_SIZE);
}
