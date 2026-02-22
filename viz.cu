/*
 * viz.cu  —  ImGui + OpenGL visualisation for the RTL-SDR CUDA detector
 *
 * Rendering:
 *   Spectrum analyser  — live line plot of the current Welch-averaged spectrum
 *   Waterfall          — scrolling heat-map texture; colour written by a CUDA
 *                        kernel via CUDA/GL interop (zero extra copy)
 *   Peak markers       — vertical dashed lines + frequency labels
 *   Event log          — timestamped detection messages (solar, Doppler, etc.)
 *   Info overlay       — noise floor, peak SNR, frame counter
 *
 * Threading model:
 *   This file owns the render thread.
 *   SDR/CUDA work runs on the calling thread (main), passing data via VizState.
 *
 * Dependencies (header-only / amalgamated, add to your source tree):
 *   imgui/              — Dear ImGui 1.90+  (https://github.com/ocornut/imgui)
 *   imgui/backends/     — imgui_impl_win32.cpp, imgui_impl_opengl3.cpp
 *   GL/glew.h           — GLEW  (https://glew.sourceforge.net)
 *   cuda_gl_interop.h   — ships with CUDA Toolkit
 *
 * Link: opengl32.lib  glew32.lib  (+ imm32.lib dwmapi.lib for ImGui Win32)
 */

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <GL/glew.h>
#include <cuda_gl_interop.h>
#include <cuda_runtime.h>

/* Dear ImGui */
#include "imgui/imgui.h"
#include "imgui/backends/imgui_impl_win32.h"
#include "imgui/backends/imgui_impl_opengl3.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "viz.h"

/* ──────────────────────────── Colour palette ───────────────────────
 * Inferno-inspired 256-entry RGBA LUT (GPU constant memory).
 * Maps normalised [0,1] intensity to a deep-blue→yellow→white ramp.
 * ─────────────────────────────────────────────────────────────────── */

__constant__ uchar4 c_palette[256];

/* Host-side palette data (computed once at init, uploaded to __constant__) */
static void build_palette(uchar4 *lut, int n)
{
    for (int i = 0; i < n; i++) {
        float t = (float)i / (n - 1);

        /* Inferno approximation via piecewise cubic */
        float r, g, b;
        if (t < 0.25f) {
            float u = t / 0.25f;
            r = 0.0f   + u * 0.20f;
            g = 0.0f   + u * 0.02f;
            b = 0.10f  + u * 0.50f;
        } else if (t < 0.5f) {
            float u = (t - 0.25f) / 0.25f;
            r = 0.20f  + u * 0.55f;
            g = 0.02f  + u * 0.13f;
            b = 0.60f  - u * 0.42f;
        } else if (t < 0.75f) {
            float u = (t - 0.5f) / 0.25f;
            r = 0.75f  + u * 0.22f;
            g = 0.15f  + u * 0.50f;
            b = 0.18f  - u * 0.14f;
        } else {
            float u = (t - 0.75f) / 0.25f;
            r = 0.97f  + u * 0.03f;
            g = 0.65f  + u * 0.35f;
            b = 0.04f  + u * 0.96f;
        }
        lut[i].x = (unsigned char)(fminf(r, 1.0f) * 255.0f);
        lut[i].y = (unsigned char)(fminf(g, 1.0f) * 255.0f);
        lut[i].z = (unsigned char)(fminf(b, 1.0f) * 255.0f);
        lut[i].w = 255;
    }
}

/* ──────────────────────────── CUDA kernels ─────────────────────────
 *
 * waterfall_scroll_and_paint
 *   1. Shift texture rows down by 1 (scroll)
 *   2. Write the new top row from the current spectrum dB values
 *      through the palette LUT
 *
 * Input:
 *   surf      — cudaSurfaceObject_t wrapping the GL texture (RGBA8)
 *   spec_db   — float[VIZ_SPEC_W] dBFS values for the new row
 *   db_min/max — dB window for colour mapping
 *   width, height — texture dimensions
 * ─────────────────────────────────────────────────────────────────── */

__global__
__launch_bounds__(256)
void waterfall_scroll_and_paint(cudaSurfaceObject_t surf,
                                 const float * __restrict__ spec_db,
                                 float db_min, float db_max,
                                 int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;

    /* ── Scroll: copy row [y] → row [y+1] bottom-up ── */
    for (int y = height - 1; y > 0; y--) {
        uchar4 px;
        surf2Dread(&px, surf, x * sizeof(uchar4), y - 1);
        surf2Dwrite(px, surf, x * sizeof(uchar4), y);
    }

    /* ── Paint new top row (y = 0) ── */
    float db  = spec_db[x];
    float t   = (db - db_min) / (db_max - db_min);
    t         = fmaxf(0.0f, fminf(1.0f, t));
    int   idx = (int)(t * 255.0f);
    uchar4 colour = c_palette[idx];
    surf2Dwrite(colour, surf, x * sizeof(uchar4), 0);
}

/* ──────────────────────────── GL / CUDA interop state ─────────────── */

typedef struct {
    GLuint               gl_tex;       /* OpenGL RGBA8 texture            */
    cudaGraphicsResource_t cuda_res;   /* CUDA handle for the texture      */
    cudaArray_t          cuda_arr;     /* mapped CUDA array                */
    cudaSurfaceObject_t  surf;         /* surface object wrapping the array*/
} WaterfallTex;

static WaterfallTex g_wf = {0};

/* Float dBFS spectrum for CUDA (device pointer) */
static float *d_spec_db = NULL;

/*
 * Dynamic dB window — tracks noise_floor_db with a one-pole IIR smoother
 * so the colour map breathes with the signal environment without jarring
 * jumps when the floor spikes momentarily.
 *
 * Window: [smoothed_nf - 5 dB, smoothed_nf + 45 dB]  (50 dB span)
 *
 * Alpha controls the attack/release speed:
 *   alpha = 0.05 → ~20 epochs to converge (~7 s at WELCH_FRAMES=8)
 *   alpha = 0.20 → ~5  epochs to converge (~2 s)
 */
#define DYN_DB_SPAN_LO   5.0f   /* floor sits this far below noise floor */
#define DYN_DB_SPAN_HI  45.0f   /* ceiling sits this far above noise floor */
#define DYN_ALPHA        0.05f  /* IIR smoothing coefficient              */

static float g_smoothed_nf  = VIZ_DB_MIN + DYN_DB_SPAN_LO; /* sensible init */
static float g_dyn_db_min   = VIZ_DB_MIN;
static float g_dyn_db_max   = VIZ_DB_MAX;

/*
 * Call once per Welch epoch with the latest noise_floor_db.
 * Updates the smoothed window; safe to call from any thread since
 * waterfall_push() is always called from the render thread.
 */
static void dyn_db_update(float noise_floor_db)
{
    /* Clamp pathological values (e.g. -∞ on startup) */
    if (noise_floor_db < -120.0f) noise_floor_db = -120.0f;
    if (noise_floor_db >   0.0f)  noise_floor_db =    0.0f;

    g_smoothed_nf = g_smoothed_nf + DYN_ALPHA * (noise_floor_db - g_smoothed_nf);
    g_dyn_db_min  = g_smoothed_nf - DYN_DB_SPAN_LO;
    g_dyn_db_max  = g_smoothed_nf + DYN_DB_SPAN_HI;
}

static void waterfall_init(void)
{
    /* Create OpenGL texture */
    glGenTextures(1, &g_wf.gl_tex);
    glBindTexture(GL_TEXTURE_2D, g_wf.gl_tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    /* Allocate storage — initial data is black */
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8,
                 VIZ_SPEC_W, VIZ_WATER_H, 0,
                 GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glBindTexture(GL_TEXTURE_2D, 0);

    /* Register with CUDA */
    cudaGraphicsGLRegisterImage(&g_wf.cuda_res, g_wf.gl_tex,
                                GL_TEXTURE_2D,
                                cudaGraphicsRegisterFlagsSurfaceLoadStore);

    /* Allocate device spectrum buffer */
    cudaMalloc(&d_spec_db, VIZ_SPEC_W * sizeof(float));

    /* Upload palette to constant memory */
    uchar4 palette[256];
    build_palette(palette, 256);
    cudaMemcpyToSymbol(c_palette, palette, 256 * sizeof(uchar4));
}

static void waterfall_destroy(void)
{
    if (g_wf.cuda_res) cudaGraphicsUnregisterResource(g_wf.cuda_res);
    if (g_wf.gl_tex)   glDeleteTextures(1, &g_wf.gl_tex);
    if (d_spec_db)     cudaFree(d_spec_db);
}

/*
 * Push a new spectrum row (host float[VIZ_SPEC_W] in dBFS) into the waterfall.
 * noise_floor_db: current noise floor in dBFS — drives the dynamic colour window.
 * Called from the render thread after receiving a fresh Welch epoch.
 */
static void waterfall_push(const float *spec_db_host, float noise_floor_db)
{
    /* Update smoothed dB window */
    dyn_db_update(noise_floor_db);

    /* H→D */
    cudaMemcpy(d_spec_db, spec_db_host,
               VIZ_SPEC_W * sizeof(float), cudaMemcpyHostToDevice);

    /* Map GL texture into CUDA */
    cudaGraphicsMapResources(1, &g_wf.cuda_res, 0);
    cudaGraphicsSubResourceGetMappedArray(&g_wf.cuda_arr, g_wf.cuda_res, 0, 0);

    /* Create surface object */
    cudaResourceDesc rd = {};
    rd.resType         = cudaResourceTypeArray;
    rd.res.array.array = g_wf.cuda_arr;
    cudaCreateSurfaceObject(&g_wf.surf, &rd);

    /* Launch scroll+paint kernel with dynamic dB bounds */
    int blk = 256;
    int grd = (VIZ_SPEC_W + blk - 1) / blk;
    waterfall_scroll_and_paint<<<grd, blk>>>(
        g_wf.surf, d_spec_db,
        g_dyn_db_min, g_dyn_db_max,   /* ← dynamic, not hardcoded constants */
        VIZ_SPEC_W, VIZ_WATER_H);
    cudaDeviceSynchronize();

    /* Clean up surface & unmap */
    cudaDestroySurfaceObject(g_wf.surf);
    g_wf.surf = 0;
    cudaGraphicsUnmapResources(1, &g_wf.cuda_res, 0);
}

/* ──────────────────────────── Win32 window ─────────────────────────── */

static HWND      g_hwnd  = NULL;
static HDC       g_hdc   = NULL;
static HGLRC     g_hglrc = NULL;

/* Pointer to shared state — set by viz_init(), read by WndProc */
static VizState *g_vs = NULL;

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(
    HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam);

static LRESULT CALLBACK WndProc(HWND hWnd, UINT msg,
                                  WPARAM wParam, LPARAM lParam)
{
    if (ImGui_ImplWin32_WndProcHandler(hWnd, msg, wParam, lParam))
        return TRUE;

    if (msg == WM_KEYDOWN && g_vs) {
        /*
         * Arrow keys — tune centre frequency:
         *   Plain       Left/Right  ±100 kHz  (coarse channel step)
         *   Plain       Up/Down     ±1 MHz    (band step)
         *   Shift +     Left/Right  ±10 kHz   (fine step)
         *   Shift +     Up/Down     ±10 MHz   (jump step)
         *   Ctrl  +     Left/Right  ±1 kHz    (ultra-fine)
         */
        bool shift = (GetKeyState(VK_SHIFT)   & 0x8000) != 0;
        bool ctrl  = (GetKeyState(VK_CONTROL) & 0x8000) != 0;

        int32_t step = 0;
        switch (wParam) {
            case VK_RIGHT:
                step = ctrl ? 1000 : shift ? 10000 : 100000;
                break;
            case VK_LEFT:
                step = ctrl ? -1000 : shift ? -10000 : -100000;
                break;
            case VK_UP:
                step = shift ? 10000000 : 1000000;
                break;
            case VK_DOWN:
                step = shift ? -10000000 : -1000000;
                break;
            default:
                break;
        }

        if (step != 0)
            viz_request_retune(g_vs, step);
    }

    if (msg == WM_DESTROY) { PostQuitMessage(0); return 0; }
    return DefWindowProcW(hWnd, msg, wParam, lParam);
}

static void create_gl_window(int w, int h, const char *title)
{
    WNDCLASSEXW wc = {};
    wc.cbSize        = sizeof(wc);
    wc.style         = CS_OWNDC;
    wc.lpfnWndProc   = WndProc;
    wc.hInstance     = GetModuleHandleW(NULL);
    wc.lpszClassName = L"SDR_CUDA_VIZ";
    RegisterClassExW(&wc);

    int sw = GetSystemMetrics(SM_CXSCREEN);
    int sh = GetSystemMetrics(SM_CYSCREEN);

    g_hwnd = CreateWindowExW(0, L"SDR_CUDA_VIZ",
                              /* title — convert from char* */
                              L"RTL-SDR CUDA Detector",
                              WS_OVERLAPPEDWINDOW,
                              (sw - w) / 2, (sh - h) / 2, w, h,
                              NULL, NULL, wc.hInstance, NULL);

    /* OpenGL context */
    g_hdc = GetDC(g_hwnd);
    PIXELFORMATDESCRIPTOR pfd = {};
    pfd.nSize        = sizeof(pfd);
    pfd.nVersion     = 1;
    pfd.dwFlags      = PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER;
    pfd.iPixelType   = PFD_TYPE_RGBA;
    pfd.cColorBits   = 32;
    pfd.cDepthBits   = 24;
    int fmt = ChoosePixelFormat(g_hdc, &pfd);
    SetPixelFormat(g_hdc, fmt, &pfd);
    g_hglrc = wglCreateContext(g_hdc);
    wglMakeCurrent(g_hdc, g_hglrc);

    glewInit();

    ShowWindow(g_hwnd, SW_SHOWDEFAULT);
    UpdateWindow(g_hwnd);
}

static void destroy_gl_window(void)
{
    wglMakeCurrent(NULL, NULL);
    wglDeleteContext(g_hglrc);
    ReleaseDC(g_hwnd, g_hdc);
    DestroyWindow(g_hwnd);
}

/* ──────────────────────────── Render helpers ───────────────────────── */

/* Snap the dB spectrum to display width by taking the max in each bin group */
static void decimate_to_display(const float *full_power_linear,
                                 int fft_size,
                                 float *out_db,
                                 int display_w,
                                 float ref_power)
{
    int ratio = fft_size / display_w;
    for (int x = 0; x < display_w; x++) {
        float mx = 0.0f;
        for (int k = 0; k < ratio; k++)
            if (full_power_linear[x * ratio + k] > mx)
                mx = full_power_linear[x * ratio + k];
        out_db[x] = (mx > 1e-30f)
                    ? 10.0f * log10f(mx / ref_power)
                    : VIZ_DB_MIN;
    }
}

/* ──────────────────────────── Public API ──────────────────────────────
 *
 * viz_init()   — call once from the main thread before the SDR loop.
 * viz_push()   — call from the SDR thread each Welch epoch.
 * viz_render() — call from main thread; processes Win32 messages + renders.
 *                Returns 0 if the user closed the window.
 * viz_shutdown()— cleanup.
 * ─────────────────────────────────────────────────────────────────── */

/* Local copy of the display spectrum (host, display-decimated, dBFS) */
static float g_disp_db[VIZ_SPEC_W] = {0};
static float g_disp_db_back[VIZ_SPEC_W] = {0};  /* back buffer */
static volatile LONG g_new_frame = 0;

/* Map context — set by viz_set_map(), read by viz_render() */
static MapCtx *g_map_ctx = NULL;

/* Declared in map.cu */
extern void map_render(MapCtx *ctx, float panel_w, float panel_h);

void viz_init(VizState *vs, int window_w, int window_h)
{
    g_vs = vs;

    /* Set hardware frequency bounds if caller hasn't already */
    if (vs->freq_min == 0) vs->freq_min =   24000000u;   /* 24 MHz  */
    if (vs->freq_max == 0) vs->freq_max = 1766000000u;   /* 1766 MHz */

    create_gl_window(window_w, window_h, "RTL-SDR CUDA Detector");

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO &io = ImGui::GetIO();
    io.IniFilename = NULL;   /* no imgui.ini */

    /* Dark theme with phosphor-green accent */
    ImGui::StyleColorsDark();
    ImGuiStyle &style = ImGui::GetStyle();
    style.WindowRounding   = 4.0f;
    style.FrameRounding    = 2.0f;
    style.ScrollbarRounding = 2.0f;
    style.Colors[ImGuiCol_WindowBg]      = ImVec4(0.06f, 0.06f, 0.07f, 1.00f);
    style.Colors[ImGuiCol_TitleBg]       = ImVec4(0.04f, 0.14f, 0.04f, 1.00f);
    style.Colors[ImGuiCol_TitleBgActive] = ImVec4(0.06f, 0.22f, 0.06f, 1.00f);
    style.Colors[ImGuiCol_PlotLines]     = ImVec4(0.20f, 1.00f, 0.20f, 1.00f);
    style.Colors[ImGuiCol_FrameBg]       = ImVec4(0.10f, 0.10f, 0.10f, 1.00f);
    style.Colors[ImGuiCol_CheckMark]     = ImVec4(0.20f, 1.00f, 0.20f, 1.00f);
    style.Colors[ImGuiCol_SliderGrab]    = ImVec4(0.20f, 0.80f, 0.20f, 1.00f);

    ImGui_ImplWin32_Init(g_hwnd);
    ImGui_ImplOpenGL3_Init("#version 130");

    waterfall_init();
}

void viz_set_map(MapCtx *map_ctx)
{
    g_map_ctx = map_ctx;
}

/*
 * viz_push_spectrum — called by SDR thread after each Welch epoch.
 * full_power_linear: float[fft_size], linear power (not dB), FFT-shifted.
 * ref_power: normalisation reference for dBFS (e.g. 1.0f).
 */
void viz_push_spectrum(const float *full_power_linear, int fft_size,
                        float ref_power)
{
    decimate_to_display(full_power_linear, fft_size,
                        g_disp_db_back, VIZ_SPEC_W, ref_power);
    /* Swap: signal render thread a new frame is ready */
    memcpy(g_disp_db, g_disp_db_back, VIZ_SPEC_W * sizeof(float));
    InterlockedExchange(&g_new_frame, 1);
}

/*
 * viz_render — call from main thread (or a dedicated render thread).
 * Returns 1 while running, 0 when the user closes the window.
 */
int viz_render(VizState *vs)
{
    /* Process Win32 messages */
    MSG msg;
    while (PeekMessageW(&msg, NULL, 0, 0, PM_REMOVE)) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
        if (msg.message == WM_QUIT) {
            InterlockedExchange(&vs->quit, 1);
            return 0;
        }
    }

    /* If a new spectrum frame arrived, push it to the waterfall */
    if (InterlockedCompareExchange(&g_new_frame, 0, 1) == 1) {
        /* Read noise floor under lock — render thread only reads this */
        viz_lock(vs);
        float nf_for_push = vs->noise_floor_db;
        viz_unlock(vs);
        waterfall_push(g_disp_db, nf_for_push);
    }

    /* Get current window size */
    RECT rc; GetClientRect(g_hwnd, &rc);
    int win_w = rc.right  - rc.left;
    int win_h = rc.bottom - rc.top;
    if (win_w <= 0 || win_h <= 0) return 1;

    /* Begin ImGui frame */
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplWin32_NewFrame();
    ImGui::NewFrame();

    /* ── Full-screen docking window ──────────────────────────── */
    ImGui::SetNextWindowPos(ImVec2(0, 0));
    ImGui::SetNextWindowSize(ImVec2((float)win_w, (float)win_h));
    ImGui::Begin("##main", NULL,
                 ImGuiWindowFlags_NoTitleBar |
                 ImGuiWindowFlags_NoResize   |
                 ImGuiWindowFlags_NoMove     |
                 ImGuiWindowFlags_NoBringToFrontOnFocus);

    float avail_w = ImGui::GetContentRegionAvail().x;
    float avail_h = ImGui::GetContentRegionAvail().y;

    /* ── Title bar ───────────────────────────────────────────── */
    viz_lock(vs);
    uint32_t cf          = vs->center_freq;
    float    nf_db       = vs->noise_floor_db;
    float    pk_snr      = vs->peak_snr;
    float    pk_freq     = vs->peak_freq_mhz;
    long     frame_no    = vs->frame_count;
    viz_unlock(vs);

    ImGui::TextColored(ImVec4(0.2f, 1.0f, 0.2f, 1.0f),
                       "RTL-SDR CUDA Detector  |  "
                       "CF: %.4f MHz  |  "
                       "Noise floor: %.1f dBFS  |  "
                       "Peak: %.1f dBFS @ %.4f MHz  |  "
                       "Frame: %ld",
                       cf / 1e6f, nf_db, pk_snr, pk_freq, frame_no);
    /*
    ImGui::TextDisabled("Tune:  \xe2\x86\x90\xe2\x86\x92 \xc2\xb1100 kHz   "
                        "\xe2\x86\x91\xe2\x86\x93 \xc2\xb11 MHz   "
                        "Shift+\xe2\x86\x90\xe2\x86\x92 \xc2\xb110 kHz   "
                        "Shift+\xe2\x86\x91\xe2\x86\x93 \xc2\xb110 MHz   "
                        "Ctrl+\xe2\x86\x90\xe2\x86\x92 \xc2\xb11 kHz");
                        */
    ImGui::TextDisabled("Tune:  Left/Right +/-100 kHz   "
                    "Up/Down +/-1 MHz   "
                    "Shift+Left/Right +/-10 kHz   "
                    "Shift+Up/Down +/-10 MHz   "
                    "Ctrl+Left/Right +/-1 kHz");                       
    ImGui::Separator();

    /* Heights: spectrum 28%, waterfall 40%, bottom row 32% */
    float spec_h   = (avail_h - 80) * 0.28f;
    float water_h  = (avail_h - 80) * 0.40f;
    float bottom_h = (avail_h - 80) * 0.32f;

    /* Bottom row: map (60%) | event log (40%) */
    float map_w    = avail_w * 0.60f;
    float event_w  = avail_w - map_w - 4.0f;

    /* ── Spectrum plot ────────────────────────────────────────── */
    ImGui::Text("Spectrum  [%.1f … %.1f dBFS]  (NF: %.1f dBFS)",
                g_dyn_db_min, g_dyn_db_max, g_smoothed_nf);

    ImVec2 spec_pos  = ImGui::GetCursorScreenPos();
    ImVec2 spec_size = ImVec2(avail_w, spec_h);
    ImGui::PlotLines("##spec",
                     g_disp_db, VIZ_SPEC_W,
                     0, NULL,
                     g_dyn_db_min, g_dyn_db_max,   /* ← tracks dynamic window */
                     spec_size);

    /* Draw peak markers over the spectrum */
    ImDrawList *dl = ImGui::GetWindowDrawList();
    viz_lock(vs);
    int np = vs->n_peaks;
    VizPeak peaks_copy[MAX_PEAKS_VIZ];
    memcpy(peaks_copy, vs->peaks, np * sizeof(VizPeak));
    viz_unlock(vs);

    for (int i = 0; i < np; i++) {
        float fx = spec_pos.x + (peaks_copy[i].bin / (float)VIZ_SPEC_W) * avail_w;
        dl->AddLine(ImVec2(fx, spec_pos.y),
                    ImVec2(fx, spec_pos.y + spec_h),
                    IM_COL32(255, 80, 80, 160), 1.0f);
        char lbl[32];
        snprintf(lbl, sizeof(lbl), "%.3f", peaks_copy[i].freq_mhz);
        dl->AddText(ImVec2(fx + 2, spec_pos.y + 4),
                    IM_COL32(255, 200, 200, 255), lbl);
    }

    /* dB grid lines — spaced every 10 dB across the dynamic window */
    {
        float db_step = 10.0f;
        /* Snap start to nearest 10 dB below g_dyn_db_min */
        float db_start = floorf(g_dyn_db_min / db_step) * db_step;
        for (float db = db_start; db <= g_dyn_db_max; db += db_step) {
            float t  = (db - g_dyn_db_min) / (g_dyn_db_max - g_dyn_db_min);
            float fy = spec_pos.y + spec_h - t * spec_h;
            /* Highlight the noise-floor line in a slightly brighter colour */
            bool  is_nf = fabsf(db - g_smoothed_nf) < db_step * 0.5f;
            ImU32 col   = is_nf ? IM_COL32(80, 160, 80, 220)
                                : IM_COL32(60,  60, 60, 200);
            dl->AddLine(ImVec2(spec_pos.x,           fy),
                        ImVec2(spec_pos.x + avail_w,  fy), col, 1.0f);
            char gl[16]; snprintf(gl, sizeof(gl), "%.0f", db);
            dl->AddText(ImVec2(spec_pos.x + 2, fy - 12),
                        is_nf ? IM_COL32(120, 200, 120, 255)
                              : IM_COL32(120, 120, 120, 255), gl);
        }
    }

    ImGui::Dummy(ImVec2(0, 4));

    /* ── Waterfall texture ───────────────────────────────────── */
    ImGui::Text("Waterfall  (newest → oldest, top → bottom)");
    ImGui::Image((ImTextureID)(uintptr_t)g_wf.gl_tex,
                 ImVec2(avail_w, water_h));

    /* Peak markers on waterfall too */
    ImVec2 wf_pos = ImGui::GetItemRectMin();
    for (int i = 0; i < np; i++) {
        float fx = wf_pos.x + (peaks_copy[i].bin / (float)VIZ_SPEC_W) * avail_w;
        dl->AddLine(ImVec2(fx, wf_pos.y),
                    ImVec2(fx, wf_pos.y + water_h),
                    IM_COL32(255, 80, 80, 80), 1.0f);
    }

    /* ── Freq axis tick marks below the waterfall ────────────── */
    {
        float bw_mhz  = vs->sample_rate / 1e6f;
        float lo_mhz  = cf / 1e6f - bw_mhz / 2.0f;
        float step    = bw_mhz / 8.0f;            /* ~8 ticks */
        ImVec2 ax_pos = ImGui::GetCursorScreenPos();
        for (int t = 0; t <= 8; t++) {
            float freq_mhz = lo_mhz + t * step;
            float fx = wf_pos.x + (t / 8.0f) * avail_w;
            dl->AddLine(ImVec2(fx, ax_pos.y),
                        ImVec2(fx, ax_pos.y + 6),
                        IM_COL32(140, 140, 140, 255), 1.0f);
            char tk[20]; snprintf(tk, sizeof(tk), "%.3f", freq_mhz);
            dl->AddText(ImVec2(fx - 18, ax_pos.y + 8),
                        IM_COL32(160, 160, 160, 255), tk);
        }
    }
    ImGui::Dummy(ImVec2(0, 24));    /* space for tick labels */

    /* ── Bottom row: Map (left) + Event log (right) ──────────── */
    ImGui::BeginGroup();

    /* Map panel */
    if (g_map_ctx) {
        ImGui::Text("Map  [scroll=zoom  drag=pan]");
        ImGui::BeginChild("##map_panel",
                           ImVec2(map_w, bottom_h - 20),
                           true, ImGuiWindowFlags_NoScrollbar);
        map_render(g_map_ctx,
                   ImGui::GetContentRegionAvail().x,
                   ImGui::GetContentRegionAvail().y);
        ImGui::EndChild();
    } else {
        ImGui::BeginChild("##map_panel",
                           ImVec2(map_w, bottom_h - 20), true);
        ImGui::TextDisabled("Map unavailable (WinInet init failed)");
        ImGui::EndChild();
    }

    ImGui::EndGroup();

    ImGui::SameLine(0, 4);

    /* Event log */
    ImGui::BeginGroup();
    ImGui::Text("Detection Events");
    ImGui::BeginChild("##events",
                       ImVec2(event_w, bottom_h - 20),
                       true, ImGuiWindowFlags_HorizontalScrollbar);

    viz_lock(vs);
    DWORD now = GetTickCount();
    for (int i = vs->event_count - 1; i >= 0; i--) {
        int idx = (vs->event_head + i) % MAX_EVENTS;
        DWORD age_s = (now - vs->events[idx].tick) / 1000;
        ImVec4 col = (age_s < 5)
                     ? ImVec4(0.2f, 1.0f, 0.2f, 1.0f)
                     : ImVec4(0.6f, 0.8f, 0.6f, 1.0f);
        ImGui::TextColored(col, "[+%lus]  %s",
                           (unsigned long)age_s,
                           vs->events[idx].text);
    }
    viz_unlock(vs);

    ImGui::EndChild();
    ImGui::EndGroup();

    /* ── Controls sidebar (right-aligned if wide enough) ─────── */
    ImGui::Separator();
    ImGui::TextDisabled("DB window:  %.0f … %.0f dBFS  (smoothed NF: %.1f, α=%.2f)      "
                        "Waterfall rows: %d      "
                        "Display bins: %d",
                        g_dyn_db_min, g_dyn_db_max, g_smoothed_nf, DYN_ALPHA,
                        VIZ_WATER_H, VIZ_SPEC_W);

    ImGui::End();

    /* Render */
    ImGui::Render();
    glViewport(0, 0, win_w, win_h);
    glClearColor(0.04f, 0.04f, 0.05f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
    SwapBuffers(g_hdc);

    return 1;
}

void viz_shutdown(void)
{
    waterfall_destroy();
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplWin32_Shutdown();
    ImGui::DestroyContext();
    destroy_gl_window();
}
