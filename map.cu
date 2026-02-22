/*
 * map.cu  —  OpenStreetMap tile renderer + entity overlay
 *
 * Architecture:
 * Tile fetching : WinInet (HTTP), one background thread per fetch,
 * disk cache in MAP_TILE_CACHE_DIR/.
 * Tile GPU upload : cudaMemcpy2D → GL_RGBA8 texture per tile.
 * Rendering       : ImGui::GetWindowDrawList() quads per tile,
 * entity markers drawn on top with AddCircleFilled
 * and AddText.
 * PNG decode      : stb_image (single-header, included inline below).
 *
 * No CUDA kernels needed for the map itself — tile compositing is done
 * by the GL fixed-function pipeline.  CUDA is used in other modules.
 *
 * Dependencies (header-only, drop next to this file):
 * stb_image.h  — https://github.com/nothings/stb
 *
 * Link: wininet.lib  (add to CMakeLists target_link_libraries)
 */

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <wininet.h>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#include "stb_image.h"

#include <GL/glew.h>
#include "imgui/imgui.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "map.h"

/* ──────────────────────────── Tile cache entry ─────────────────── */

typedef enum {
    TILE_EMPTY   = 0,
    TILE_LOADING,
    TILE_READY,
    TILE_ERROR
} TileState;

typedef struct {
    int        zoom, tx, ty;
    TileState  state;
    GLuint     gl_tex;        /* 0 if not uploaded yet */
    uint8_t   *png_rgba;      /* decoded RGBA pixels, MAP_TILE_SIZE² × 4 */
    volatile LONG needs_upload; /* set by fetch thread, cleared by render */
    HANDLE     fetch_thread;
} TileEntry;

/* ──────────────────────────── MapCtx ──────────────────────────── */

struct MapCtx {
    /* Viewport */
    double   centre_lat, centre_lon;
    int      zoom;

    /* Tile cache */
    TileEntry tiles[MAP_MAX_TILES];
    volatile LONG tile_lock;

    /* Entity list (shared with decoders) */
    MapEntity entities[MAX_MAP_ENTITIES];
    int       n_entities;
    volatile LONG entity_lock;

    /* WinInet session handle */
    HINTERNET inet;

    /* Pan state (mouse drag) */
    bool   panning;
    float  pan_start_x, pan_start_y;
    double pan_start_lat, pan_start_lon;
};

/* ──────────────────────────── Spinlocks ────────────────────────── */

static inline void map_lock(volatile LONG *lk)
{
    while (InterlockedCompareExchange(lk, 1, 0) != 0) YieldProcessor();
}
static inline void map_unlock(volatile LONG *lk)
{
    InterlockedExchange(lk, 0);
}

/* ──────────────────────────── Tile helpers ─────────────────────── */

static TileEntry *find_tile(MapCtx *ctx, int z, int tx, int ty)
{
    for (int i = 0; i < MAP_MAX_TILES; i++) {
        TileEntry *t = &ctx->tiles[i];
        if (t->state != TILE_EMPTY && t->zoom == z &&
            t->tx == tx && t->ty == ty)
            return t;
    }
    return NULL;
}

static TileEntry *alloc_tile(MapCtx *ctx)
{
    /* First empty slot */
    for (int i = 0; i < MAP_MAX_TILES; i++)
        if (ctx->tiles[i].state == TILE_EMPTY)
            return &ctx->tiles[i];

    /* Evict oldest READY tile */
    for (int i = 0; i < MAP_MAX_TILES; i++) {
        if (ctx->tiles[i].state == TILE_READY &&
            ctx->tiles[i].fetch_thread == NULL)
        {
            glDeleteTextures(1, &ctx->tiles[i].gl_tex);
            if (ctx->tiles[i].png_rgba) free(ctx->tiles[i].png_rgba);
            memset(&ctx->tiles[i], 0, sizeof(TileEntry));
            return &ctx->tiles[i];
        }
    }
    return NULL;
}

/* ──────────────────────────── Disk cache ───────────────────────── */

static void tile_cache_path(int z, int tx, int ty, char *buf, int bufsz)
{
    snprintf(buf, bufsz, "%s\\%d_%d_%d.png",
             MAP_TILE_CACHE_DIR, z, tx, ty);
}

static uint8_t *load_from_disk(int z, int tx, int ty)
{
    char path[MAX_PATH];
    tile_cache_path(z, tx, ty, path, sizeof(path));
    int w, h, ch;
    uint8_t *img = stbi_load(path, &w, &h, &ch, 4);
    if (img && w == MAP_TILE_SIZE && h == MAP_TILE_SIZE) return img;
    if (img) stbi_image_free(img);
    return NULL;
}

static void save_to_disk(int z, int tx, int ty,
                          const uint8_t *png_data, DWORD png_len)
{
    CreateDirectoryA(MAP_TILE_CACHE_DIR, NULL);
    char path[MAX_PATH];
    tile_cache_path(z, tx, ty, path, sizeof(path));
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fwrite(png_data, 1, png_len, f);
    fclose(f);
}

/* ──────────────────────────── Fetch thread ─────────────────────── */

typedef struct { MapCtx *ctx; TileEntry *tile; } FetchArg;

static DWORD WINAPI fetch_thread(LPVOID arg)
{
    FetchArg  *fa   = (FetchArg *)arg;
    MapCtx    *ctx  = fa->ctx;
    TileEntry *tile = fa->tile;
    free(fa);

    int z = tile->zoom, tx = tile->tx, ty = tile->ty;

    /* 1. Try disk cache first */
    uint8_t *rgba = load_from_disk(z, tx, ty);
    if (rgba) goto done;

    /* 2. Fetch from OSM */
    {
        char url[256];
        snprintf(url, sizeof(url), MAP_TILE_URL_FMT, z, tx, ty);

        HINTERNET req = InternetOpenUrlA(
            ctx->inet, url, NULL, 0,
            INTERNET_FLAG_RELOAD | INTERNET_FLAG_NO_CACHE_WRITE |
            INTERNET_FLAG_SECURE, 0);
        if (!req) goto error;

        DWORD  cap  = 64 * 1024;
        DWORD  len  = 0;
        uint8_t *buf = (uint8_t *)malloc(cap);
        if (!buf) { InternetCloseHandle(req); goto error; }

        DWORD rd;
        while (InternetReadFile(req, buf + len, cap - len, &rd) && rd > 0) {
            len += rd;
            if (len + 4096 > cap) {
                cap *= 2;
                uint8_t *nb = (uint8_t *)realloc(buf, cap);
                if (!nb) { free(buf); InternetCloseHandle(req); goto error; }
                buf = nb;
            }
        }
        InternetCloseHandle(req);

        save_to_disk(z, tx, ty, buf, len);

        int w, h, ch;
        rgba = stbi_load_from_memory(buf, len, &w, &h, &ch, 4);
        free(buf);
        if (!rgba || w != MAP_TILE_SIZE || h != MAP_TILE_SIZE) {
            if (rgba) stbi_image_free(rgba);
            goto error;
        }
    }

done:
    map_lock(&ctx->tile_lock);
    tile->png_rgba = rgba;
    InterlockedExchange(&tile->needs_upload, 1);
    tile->state = TILE_READY;
    map_unlock(&ctx->tile_lock);
    return 0;

error:
    map_lock(&ctx->tile_lock);
    tile->state = TILE_ERROR;
    map_unlock(&ctx->tile_lock);
    return 1;
}

static void request_tile(MapCtx *ctx, int z, int tx, int ty)
{
    int n = 1 << z;
    tx = ((tx % n) + n) % n;
    ty = ((ty % n) + n) % n;

    map_lock(&ctx->tile_lock);
    if (find_tile(ctx, z, tx, ty)) { map_unlock(&ctx->tile_lock); return; }

    TileEntry *slot = alloc_tile(ctx);
    if (!slot) { map_unlock(&ctx->tile_lock); return; }

    slot->zoom  = z;  slot->tx = tx;  slot->ty = ty;
    slot->state = TILE_LOADING;
    slot->gl_tex = 0; slot->png_rgba = NULL;
    map_unlock(&ctx->tile_lock);

    FetchArg *fa = (FetchArg *)malloc(sizeof(FetchArg));
    fa->ctx  = ctx;
    fa->tile = slot;
    slot->fetch_thread = CreateThread(NULL, 0, fetch_thread, fa, 0, NULL);
}

static void upload_pending_tiles(MapCtx *ctx)
{
    for (int i = 0; i < MAP_MAX_TILES; i++) {
        TileEntry *t = &ctx->tiles[i];
        if (InterlockedCompareExchange(&t->needs_upload, 0, 1) != 1) continue;

        glGenTextures(1, &t->gl_tex);
        glBindTexture(GL_TEXTURE_2D, t->gl_tex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8,
                     MAP_TILE_SIZE, MAP_TILE_SIZE, 0,
                     GL_RGBA, GL_UNSIGNED_BYTE, t->png_rgba);
        glBindTexture(GL_TEXTURE_2D, 0);

        stbi_image_free(t->png_rgba);
        t->png_rgba = NULL;

        if (t->fetch_thread) {
            CloseHandle(t->fetch_thread);
            t->fetch_thread = NULL;
        }
    }
}

/* ──────────────────────────── Entity colour helper ─────────────── */

static ImU32 entity_colour(MapEntityType type)
{
    switch (type) {
        case MAP_ENTITY_RECEIVER: return IM_COL32(0,   255,   0, 255);
        case MAP_ENTITY_AIRCRAFT: return IM_COL32(0,   204, 255, 255);
        case MAP_ENTITY_VESSEL:   return IM_COL32(0,   102, 255, 255);
        case MAP_ENTITY_ANOMALY:  return IM_COL32(255,  34,  34, 220);
        default:                  return IM_COL32(200, 200, 200, 200);
    }
}

/* ──────────────────────────── Public API ───────────────────────── */

MapCtx *map_init(double lat, double lon, int zoom)
{
    MapCtx *ctx = (MapCtx *)calloc(1, sizeof(MapCtx));
    if (!ctx) return NULL;

    ctx->centre_lat = lat;
    ctx->centre_lon = lon;
    ctx->zoom       = zoom < MAP_ZOOM_MIN ? MAP_ZOOM_MIN :
                      zoom > MAP_ZOOM_MAX ? MAP_ZOOM_MAX : zoom;

    ctx->inet = InternetOpenA(MAP_USER_AGENT,
                              INTERNET_OPEN_TYPE_PRECONFIG,
                              NULL, NULL, 0);
    if (!ctx->inet) {
        fprintf(stderr, "[map] WinInet init failed (err=%lu)\n",
                GetLastError());
        free(ctx);
        return NULL;
    }

    DWORD timeout_ms = 10000;
    InternetSetOptionA(ctx->inet, INTERNET_OPTION_CONNECT_TIMEOUT,
                       &timeout_ms, sizeof(timeout_ms));
    InternetSetOptionA(ctx->inet, INTERNET_OPTION_RECEIVE_TIMEOUT,
                       &timeout_ms, sizeof(timeout_ms));

    printf("[map] Initialised  centre=(%.4f, %.4f)  zoom=%d\n",
           lat, lon, ctx->zoom);
    return ctx;
}

void map_destroy(MapCtx *ctx)
{
    if (!ctx) return;
    for (int i = 0; i < MAP_MAX_TILES; i++) {
        TileEntry *t = &ctx->tiles[i];
        if (t->fetch_thread) {
            WaitForSingleObject(t->fetch_thread, 3000);
            CloseHandle(t->fetch_thread);
        }
        if (t->gl_tex)    glDeleteTextures(1, &t->gl_tex);
        if (t->png_rgba)  stbi_image_free(t->png_rgba);
    }
    if (ctx->inet) InternetCloseHandle(ctx->inet);
    free(ctx);
}

void map_add_entity(MapCtx *ctx, const MapEntity *e)
{
    map_lock(&ctx->entity_lock);
    if (ctx->n_entities < MAX_MAP_ENTITIES) {
        ctx->entities[ctx->n_entities++] = *e;
    } else {
        int oldest = -1; DWORD oldest_tick = 0xFFFFFFFFu;
        for (int i = 0; i < MAX_MAP_ENTITIES; i++) {
            if (ctx->entities[i].ttl_ms > 0 &&
                ctx->entities[i].tick < oldest_tick)
            {
                oldest = i;
                oldest_tick = ctx->entities[i].tick;
            }
        }
        if (oldest >= 0) ctx->entities[oldest] = *e;
    }
    map_unlock(&ctx->entity_lock);
}

void map_expire_entities(MapCtx *ctx)
{
    DWORD now = GetTickCount();
    map_lock(&ctx->entity_lock);
    for (int i = 0; i < ctx->n_entities; ) {
        MapEntity *e = &ctx->entities[i];
        if (e->ttl_ms > 0 && (now - e->tick) > e->ttl_ms) {
            ctx->entities[i] = ctx->entities[--ctx->n_entities];
        } else {
            i++;
        }
    }
    map_unlock(&ctx->entity_lock);
}

/* Corrected Unified Map Renderer */
void map_render(MapCtx *ctx, float panel_w, float panel_h)
{
    if (!ctx) return;

    upload_pending_tiles(ctx);
    map_expire_entities(ctx);

    /* ── Compute which tiles are visible ────────────────────────── */
    int z = ctx->zoom;
    int cx_tile, cy_tile;
    latlon_to_tile(ctx->centre_lat, ctx->centre_lon, z, &cx_tile, &cy_tile);

    /* Pixel offset of centre within its tile — using corrected cy_py logic */
    float cx_px, cy_py;
    latlon_to_pixel(ctx->centre_lat, ctx->centre_lon,
                    cx_tile, cy_tile, z, &cx_px, &cy_py);

    /* Tile grid: how many tiles needed to cover panel_w × panel_h */
    int tiles_x = (int)ceilf(panel_w / MAP_TILE_SIZE) + 2;
    int tiles_y = (int)ceilf(panel_h / MAP_TILE_SIZE) + 2;

    /* Top-left tile index */
    int tx0 = cx_tile - tiles_x / 2;
    int ty0 = cy_tile - tiles_y / 2;

    /* Unified origin calculation to prevent duplication drift */
    float origin_x = panel_w / 2.0f - cx_px - (float)((cx_tile - tx0) * MAP_TILE_SIZE);
    float origin_y = panel_h / 2.0f - cy_py - (float)((cy_tile - ty0) * MAP_TILE_SIZE);

    /* ── ImGui draw list ────────────────────────────────────────── */
    ImVec2 panel_pos = ImGui::GetCursorScreenPos();
    ImDrawList *dl   = ImGui::GetWindowDrawList();

    dl->PushClipRect(panel_pos,
                     ImVec2(panel_pos.x + panel_w, panel_pos.y + panel_h),
                     true);

    /* ── Draw tiles ─────────────────────────────────────────────── */
    int n = 1 << z;
    for (int dy = 0; dy < tiles_y; dy++) {
        for (int dx = 0; dx < tiles_x; dx++) {
            int tx = ((tx0 + dx) % n + n) % n;
            int ty = ty0 + dy;
            if (ty < 0 || ty >= n) continue;

            request_tile(ctx, z, tx, ty);

            map_lock(&ctx->tile_lock);
            TileEntry *t = find_tile(ctx, z, tx, ty);
            GLuint gl_tex = (t && t->state == TILE_READY) ? t->gl_tex : 0;
            map_unlock(&ctx->tile_lock);

            float px = panel_pos.x + origin_x + dx * MAP_TILE_SIZE;
            float py = panel_pos.y + origin_y + dy * MAP_TILE_SIZE;

            if (gl_tex) {
                dl->AddImage((ImTextureID)(uintptr_t)gl_tex,
                             ImVec2(px, py),
                             ImVec2(px + MAP_TILE_SIZE, py + MAP_TILE_SIZE));
            } else {
                dl->AddRectFilled(ImVec2(px, py),
                                  ImVec2(px + MAP_TILE_SIZE - 1, py + MAP_TILE_SIZE - 1),
                                  IM_COL32(30, 30, 30, 255));
            }
        }
    }

    /* ── Draw entities ──────────────────────────────────────────── */
    map_lock(&ctx->entity_lock);
    DWORD now = GetTickCount();

    for (int i = 0; i < ctx->n_entities; i++) {
        MapEntity *e = &ctx->entities[i];
        float ex, ey;
        latlon_to_pixel(e->lat, e->lon, tx0, ty0, z, &ex, &ey);
        float sx = panel_pos.x + origin_x + ex;
        float sy = panel_pos.y + origin_y + ey;
        ImU32 col = entity_colour(e->type);

        if (e->ttl_ms > 0) {
            DWORD age = now - e->tick;
            float alpha = fmaxf(0.0f, 1.0f - (float)age / (float)e->ttl_ms);
            col = (col & 0x00FFFFFFu) | ((uint32_t)(alpha * 255.0f) << 24);
        }

        switch (e->type) {
            case MAP_ENTITY_RECEIVER:
                dl->AddCircle(ImVec2(sx, sy), 10.0f, col, 16, 2.0f);
                dl->AddLine(ImVec2(sx-14, sy), ImVec2(sx+14, sy), col, 1.5f);
                dl->AddLine(ImVec2(sx, sy-14), ImVec2(sx, sy+14), col, 1.5f);
                break;
            case MAP_ENTITY_AIRCRAFT:
                {
                    float h  = e->aircraft.heading * (float)(M_PI / 180.0);
                    float tip_x = sx + 10.0f * sinf(h); float tip_y = sy - 10.0f * cosf(h);
                    float l_x   = sx + 6.0f  * sinf(h + 2.4f); float l_y   = sy - 6.0f  * cosf(h + 2.4f);
                    float r_x   = sx + 6.0f  * sinf(h - 2.4f); float r_y   = sy - 6.0f  * cosf(h - 2.4f);
                    dl->AddTriangleFilled(ImVec2(tip_x, tip_y), ImVec2(l_x, l_y), ImVec2(r_x, r_y), col);
                }
                break;
            case MAP_ENTITY_VESSEL:
                dl->AddQuadFilled(ImVec2(sx, sy - 9.0f), ImVec2(sx + 6, sy), ImVec2(sx, sy + 9.0f), ImVec2(sx - 6, sy), col);
                break;
            case MAP_ENTITY_ANOMALY:
                dl->AddCircle(ImVec2(sx, sy), 8.0f,  col, 12, 2.0f);
                dl->AddCircle(ImVec2(sx, sy), 14.0f, (col & 0x00FFFFFFu) | 0x44000000u, 12, 1.0f);
                break;
            default:
                dl->AddCircleFilled(ImVec2(sx, sy), 5.0f, col);
                break;
        }

        if (e->label[0]) dl->AddText(ImVec2(sx + 12.0f, sy - 7.0f), IM_COL32(255, 255, 255, 200), e->label);
    }
    map_unlock(&ctx->entity_lock);

    dl->PopClipRect();
    ImGui::Dummy(ImVec2(panel_w, panel_h));

    /* ── Mouse handling (pan + zoom) ────────────────────────────── */
    if (ImGui::IsItemHovered()) {
        float wheel = ImGui::GetIO().MouseWheel;
        if (wheel != 0.0f) {
            ctx->zoom += (wheel > 0) ? 1 : -1;
            ctx->zoom = fmax(MAP_ZOOM_MIN, fmin(MAP_ZOOM_MAX, ctx->zoom));
        }
        if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            ctx->panning = true; ctx->pan_start_x = ImGui::GetIO().MousePos.x; ctx->pan_start_y = ImGui::GetIO().MousePos.y;
            ctx->pan_start_lat = ctx->centre_lat; ctx->pan_start_lon = ctx->centre_lon;
        }
    }
    if (ctx->panning) {
        if (ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            float dx = ImGui::GetIO().MousePos.x - ctx->pan_start_x; float dy = ImGui::GetIO().MousePos.y - ctx->pan_start_y;
            double deg_per_px = 360.0 / ((double)(1 << ctx->zoom) * MAP_TILE_SIZE);
            ctx->centre_lon = ctx->pan_start_lon - dx * deg_per_px;
            double lat_r = ctx->pan_start_lat * M_PI / 180.0;
            ctx->centre_lat = fmax(-85.0, fmin(85.0, ctx->pan_start_lat + dy * deg_per_px / cos(lat_r)));
        } else { ctx->panning = false; }
    }
}

/* ──────────────────────────── Convenience builders ─────────────── */

MapEntity map_make_receiver(double lat, double lon, const char *label)
{
    MapEntity e = {}; e.type = MAP_ENTITY_RECEIVER; e.lat = lat; e.lon = lon;
    e.tick = GetTickCount(); e.ttl_ms = 0; strncpy(e.label, label, MAP_LABEL_LEN - 1);
    return e;
}

MapEntity map_make_anomaly(double lat, double lon, float snr, float freq_mhz)
{
    MapEntity e = {}; e.type = MAP_ENTITY_ANOMALY; e.lat = lat; e.lon = lon;
    e.tick = GetTickCount(); e.ttl_ms = 300000; e.anomaly.snr = snr; e.anomaly.freq_mhz = freq_mhz;
    snprintf(e.label, MAP_LABEL_LEN, "%.3f MHz", freq_mhz);
    return e;
}

MapEntity map_make_aircraft(double lat, double lon, uint32_t icao,
                              float alt_ft, float spd_kt, float hdg)
{
    MapEntity e = {}; e.type = MAP_ENTITY_AIRCRAFT; e.lat = lat; e.lon = lon;
    e.tick = GetTickCount(); e.ttl_ms = 60000; e.aircraft.icao = icao;
    e.aircraft.altitude_ft = alt_ft; e.aircraft.speed_kt = spd_kt; e.aircraft.heading = hdg;
    snprintf(e.label, MAP_LABEL_LEN, "%06X", icao);
    return e;
}

MapEntity map_make_vessel(double lat, double lon, uint32_t mmsi,
                           float spd_kt, float hdg)
{
    MapEntity e = {}; e.type = MAP_ENTITY_VESSEL; e.lat = lat; e.lon = lon;
    e.tick = GetTickCount(); e.ttl_ms = 300000; e.vessel.mmsi = mmsi;
    e.vessel.speed_kt = spd_kt; e.vessel.heading = hdg;
    snprintf(e.label, MAP_LABEL_LEN, "MMSI%u", mmsi);
    return e;
}