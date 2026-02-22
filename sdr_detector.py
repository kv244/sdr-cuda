"""
sdr_detector.py  —  RTL-SDR satellite & cosmic signal detector (Python/PyCUDA)

Dependencies:
    pip install numpy matplotlib skyfield pyrtlsdr pycuda scikit-cuda

Hardware: RTL-SDR V3 dongle (RTL2832U / R820T2)
Tested:   Python 3.11, CUDA 12.x, Singapore receiver site

Pipeline per frame
──────────────────
  1. Read raw IQ samples from RTL-SDR (uint8, interleaved I/Q)
  2. Upload to GPU, compute power spectrum via cuFFT (scikit-cuda)
  3. Detect peaks on GPU power array using PyCUDA elementwise kernel
  4. Run domain-specific detectors (solar, Jupiter, hydrogen, Doppler)
  5. Animate ground track + spectrum via matplotlib FuncAnimation
"""

import datetime
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from skyfield.api import load, EarthSatellite, wgs84
from rtlsdr import RtlSdr

import pycuda.autoinit          # initialises CUDA context on import
import pycuda.gpuarray as gpuarray
from pycuda.elementwise import ElementwiseKernel
import skcuda.fft as cufft      # GPU FFT (replaces CPU np.fft path)

# ─────────────────────────────────────────────────────────────────────
# TLE catalogue  (replace with fresh lines from celestrak.org)
# ─────────────────────────────────────────────────────────────────────

TLE_CATALOGUE = {
    "NOAA 18": (
        "1 28654U 05018A   24051.53125000  .00000023  00000-0  00000-0 0  9993",
        "2 28654  99.1960  45.1234 0012345 123.4567 234.5678 14.12345678901234",
    ),
    "NOAA 19": (
        "1 33591U 09005A   24051.53125000  .00000023  00000-0  00000-0 0  9993",
        "2 33591  99.1960  45.1234 0012345 123.4567 234.5678 14.12345678901234",
    ),
}

# ─────────────────────────────────────────────────────────────────────
# Observer  (Singapore)
# ─────────────────────────────────────────────────────────────────────

OBSERVER_LAT =  1.303
OBSERVER_LON = 103.902
MIN_ELEVATION_DEG = 10.0    # ignore passes below this elevation

# ─────────────────────────────────────────────────────────────────────
# SDR hardware constants
# ─────────────────────────────────────────────────────────────────────

SAMPLE_RATE    = 2.4e6      # Hz  — 2.4 MS/s
BLOCK_SAMPLES  = 256 * 1024 # samples per read (~107 ms @ 2.4 MS/s)
PLL_SETTLE_S   = 0.05       # seconds to wait after retuning

# Detection thresholds (linear power ratio, not dB)
SOLAR_THRESH    = 10.0      # peak / noise_floor
JUPITER_THRESH  =  6.0
HYDROGEN_THRESH =  3.0
DOPPLER_MIN_HZ  = 100.0     # minimum drift to flag as Doppler

# Frequency bands
JUPITER_LO_HZ   = 10e6
JUPITER_HI_HZ   = 40e6
HYDROGEN_HZ     = 1420e6
HYDROGEN_TOL_HZ = 1e6       # ±1 MHz window around hydrogen line

# ─────────────────────────────────────────────────────────────────────
# Sweep plan  —  bands checked when no satellite is above horizon
# ─────────────────────────────────────────────────────────────────────

SWEEP_PLAN = {
    1090e6: "aviation",     # ADS-B Mode-S
     162e6: "maritime",     # AIS VHF
   137.1e6: "satellite",    # NOAA APT downlink
    1420e6: "cosmic",       # 21-cm hydrogen line (edge of RTL-SDR range)
}

# ─────────────────────────────────────────────────────────────────────
# PyCUDA kernel — element-wise magnitude² of complex FFT output
#
# Input : complex64 FFT array (re, im pairs)
# Output: float32 power array
# ─────────────────────────────────────────────────────────────────────

_power_kernel = ElementwiseKernel(
    "pycuda::complex<float> *fft_out, float *power",
    "power[i] = fft_out[i].real() * fft_out[i].real()"
                " + fft_out[i].imag() * fft_out[i].imag();",
    "power_kernel",
)


def compute_power_gpu(samples: np.ndarray) -> np.ndarray:
    """
    FFT + magnitude² fully on the GPU.

    Parameters
    ----------
    samples : complex64 ndarray  (host)

    Returns
    -------
    power : float32 ndarray  (host, length == len(samples))
    """
    n = len(samples)

    # Allocate GPU arrays
    d_samples = gpuarray.to_gpu(samples.astype(np.complex64))
    d_fft     = gpuarray.empty(n, dtype=np.complex64)
    d_power   = gpuarray.empty(n, dtype=np.float32)

    # In-place FFT on GPU (scikit-cuda wraps cuFFT)
    plan = cufft.Plan(n, np.complex64, np.complex64)
    cufft.fft(d_samples, d_fft, plan)

    # Element-wise power
    _power_kernel(d_fft, d_power)

    return d_power.get()   # single D→H transfer


# ─────────────────────────────────────────────────────────────────────
# Peak detection  (numpy — runs on the already-retrieved host array)
# ─────────────────────────────────────────────────────────────────────

def find_peaks(power: np.ndarray, snr_threshold: float = 6.0) -> list[dict]:
    """
    Return bins whose SNR exceeds snr_threshold.

    SNR = (power - noise_floor) / noise_floor   (linear ratio)
    noise_floor = median(power)  — robust against sparse signals
    """
    noise_floor = max(float(np.median(power)), 1e-10)  # guard /0
    snr = (power - noise_floor) / noise_floor

    # Vectorised comparison — avoids Python loop over 256k bins
    hot_bins = np.where(snr > snr_threshold)[0]
    return [{"bin": int(b), "snr": float(snr[b])} for b in hot_bins]


# ─────────────────────────────────────────────────────────────────────
# Domain-specific anomaly reporters
# ─────────────────────────────────────────────────────────────────────

def report_anomalies(peaks: list[dict], center_freq: float, domain: str) -> None:
    """Print a formatted line for each detected peak."""
    icons = {
        "aviation":  "✈️",
        "maritime":  "🚢",
        "satellite": "🛰️",
        "cosmic":    "🌌",
    }
    icon = icons.get(domain, "⚠️")
    freq_mhz = center_freq / 1e6

    for p in peaks:
        print(f"{icon}  [{domain}]  {freq_mhz:.3f} MHz  "
              f"bin={p['bin']}  SNR={p['snr']:.1f}x")


# ─────────────────────────────────────────────────────────────────────
# Cosmic / astrophysical detectors
# ─────────────────────────────────────────────────────────────────────

def detect_solar_burst(power: np.ndarray, center_freq: float) -> None:
    noise_floor = max(float(np.median(power)), 1e-10)
    peak        = float(np.max(power))
    if peak > SOLAR_THRESH * noise_floor:
        print(f"🌞  Solar burst detected @ {center_freq/1e6:.3f} MHz  "
              f"peak/floor={peak/noise_floor:.1f}x")


def detect_jupiter_emission(power: np.ndarray, center_freq: float) -> None:
    if not (JUPITER_LO_HZ <= center_freq <= JUPITER_HI_HZ):
        return
    noise_floor = max(float(np.median(power)), 1e-10)
    peak        = float(np.max(power))
    if peak > JUPITER_THRESH * noise_floor:
        print(f"🪐  Jupiter emission @ {center_freq/1e6:.1f} MHz  "
              f"SNR={peak/noise_floor:.1f}x")


def detect_hydrogen_line(power: np.ndarray, center_freq: float) -> None:
    if abs(center_freq - HYDROGEN_HZ) > HYDROGEN_TOL_HZ:
        return
    # Isolate the expected hydrogen bin ±5 bins
    freq_res  = SAMPLE_RATE / len(power)
    h_bin     = int((HYDROGEN_HZ - center_freq + SAMPLE_RATE / 2) / freq_res)
    lo, hi    = max(0, h_bin - 5), min(len(power) - 1, h_bin + 5)
    if lo >= hi:
        return
    noise_floor  = max(float(np.median(power)), 1e-10)
    local_power  = float(np.mean(power[lo:hi + 1]))
    if local_power > HYDROGEN_THRESH * noise_floor:
        print(f"🌌  Hydrogen line detected  SNR={local_power/noise_floor:.1f}x")


def check_doppler(
    prev_peaks: list[dict],
    curr_peaks: list[dict],
    center_freq: float,
    freq_res: float,
) -> None:
    """
    Compare matched peaks between consecutive frames.
    Drift in bin index × freq_resolution = frequency drift (Hz).
    """
    for prev, curr in zip(prev_peaks, curr_peaks):
        drift_hz = (curr["bin"] - prev["bin"]) * freq_res
        if abs(drift_hz) > DOPPLER_MIN_HZ:
            bin_freq = center_freq + (curr["bin"] - len(curr_peaks) / 2) * freq_res
            print(f"🚀  Satellite Doppler  drift={drift_hz:+.1f} Hz  "
                  f"@ {bin_freq/1e6:.4f} MHz  SNR={curr['snr']:.1f}x")


# ─────────────────────────────────────────────────────────────────────
# Skyfield helpers
# ─────────────────────────────────────────────────────────────────────

def build_satellites(catalogue: dict, ts) -> dict:
    return {
        name: EarthSatellite(tle[0], tle[1], name, ts)
        for name, tle in catalogue.items()
    }


def get_elevation(sat: EarthSatellite, observer, ts) -> float:
    """Return current elevation of sat above observer in degrees."""
    t         = ts.now()
    topo      = (sat - observer).at(t)   # correct Skyfield subtraction
    alt, _, _ = topo.altaz()
    return alt.degrees


# ─────────────────────────────────────────────────────────────────────
# Standalone sweep (no satellite overhead)
# ─────────────────────────────────────────────────────────────────────

def run_sweep(sdr: RtlSdr) -> None:
    """Hop through SWEEP_PLAN, detect and report anomalies."""
    print("Starting anomaly detection sweep...")
    for freq, domain in SWEEP_PLAN.items():
        sdr.center_freq = freq
        time.sleep(PLL_SETTLE_S)                       # wait for PLL lock
        samples  = sdr.read_samples(BLOCK_SAMPLES)
        power    = compute_power_gpu(np.asarray(samples))
        peaks    = find_peaks(power)
        report_anomalies(peaks, freq, domain)
        detect_solar_burst(power, freq)
        detect_jupiter_emission(power, freq)
        detect_hydrogen_line(power, freq)


# ─────────────────────────────────────────────────────────────────────
# Animated live view
# ─────────────────────────────────────────────────────────────────────

def run_live(sdr: RtlSdr, satellites: dict, observer, ts) -> None:
    """Matplotlib animation: ground track (left) + spectrum (right)."""

    n_sats = len(satellites)
    fig, axes = plt.subplots(n_sats, 2, figsize=(12, 5 * n_sats))
    if n_sats == 1:
        axes = [axes]   # make always 2-D iterable

    prev_peaks: dict[str, list[dict]] = {name: [] for name in satellites}

    def update(_frame):
        for row, (name, sat) in enumerate(satellites.items()):
            t         = ts.now()
            subpoint  = sat.at(t).subpoint()
            topo      = (sat - observer).at(t)
            alt, az, dist = topo.altaz()

            # ── Ground track ──────────────────────────────────────
            ax_map = axes[row][0]
            ax_map.cla()
            ax_map.plot(subpoint.longitude.degrees,
                        subpoint.latitude.degrees, "ro", markersize=6)
            ax_map.set_title(f"{name}  ground track")
            ax_map.set_xlabel("Longitude (°)")
            ax_map.set_ylabel("Latitude (°)")
            ax_map.set_xlim(-180, 180)
            ax_map.set_ylim(-90,   90)
            ax_map.grid(True, alpha=0.4)

            # ── Spectrum (only when satellite is above horizon) ───
            ax_spec = axes[row][1]
            ax_spec.cla()

            if alt.degrees >= MIN_ELEVATION_DEG:
                sdr.center_freq = 137.1e6   # NOAA APT downlink
                time.sleep(PLL_SETTLE_S)
                samples  = sdr.read_samples(BLOCK_SAMPLES)
                power    = compute_power_gpu(np.asarray(samples))
                freq_res = SAMPLE_RATE / len(power)

                # Frequency axis in MHz
                freqs_mhz = (sdr.center_freq +
                             (np.arange(len(power)) - len(power) / 2)
                             * freq_res) / 1e6

                ax_spec.plot(freqs_mhz, 10 * np.log10(power + 1e-10),
                             color="red", linewidth=0.6)
                ax_spec.set_title(f"{name}  spectrum  (el {alt.degrees:.1f}°)")
                ax_spec.set_xlabel("Frequency (MHz)")
                ax_spec.set_ylabel("Power (dBFS)")

                # Detections
                curr_peaks = find_peaks(power)
                check_doppler(prev_peaks[name], curr_peaks,
                              sdr.center_freq, freq_res)
                prev_peaks[name] = curr_peaks

                detect_solar_burst(power, sdr.center_freq)
                detect_jupiter_emission(power, sdr.center_freq)
                detect_hydrogen_line(power, sdr.center_freq)

            else:
                ax_spec.text(0.5, 0.5, "Below horizon",
                             ha="center", va="center", fontsize=12,
                             transform=ax_spec.transAxes)
                ax_spec.set_axis_off()

    ani = FuncAnimation(fig, update, interval=2000, cache_frame_data=False)
    plt.tight_layout()
    plt.show()


# ─────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────

def main() -> None:
    ts         = load.timescale()
    satellites = build_satellites(TLE_CATALOGUE, ts)
    observer   = wgs84.latlon(OBSERVER_LAT, OBSERVER_LON)

    sdr = RtlSdr()
    try:
        sdr.sample_rate = SAMPLE_RATE
        sdr.gain        = "auto"

        # Run a quick sweep first, then launch the live view
        run_sweep(sdr)
        run_live(sdr, satellites, observer, ts)
    finally:
        sdr.close()     # always release hardware, even on exception


if __name__ == "__main__":
    main()
