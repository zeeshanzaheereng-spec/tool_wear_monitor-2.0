"""Physics core for the Tool Wear Monitoring System.

All machining physics, physical-property factors (material wear factor H,
tool coating), sample-data generation, signal cleaning, and feature
extraction in one place. Used by the training script, the web app, and the
Colab notebook alike.
"""

import numpy as np
import pandas as pd
from scipy import stats

import numpy as np
import pandas as pd
from scipy import stats

RNG_SEED = 42
FS_HZ = 250.0                    # sensor sampling rate (same as NASA dataset)
SEG_LEN = 1000                   # one recording window = 1000 readings (4 s)
SPINDLE_RPM, N_INSERTS = 826.0, 6
TOOTH_PASS_HZ = SPINDLE_RPM / 60.0 * N_INSERTS   # cutter tooth frequency
CHANNELS = ["smcAC", "smcDC", "vib_table", "vib_spindle", "AE_table", "AE_spindle"]
_EPS = 1e-12

LEVEL_EDGES = [0.10, 0.18, 0.25, 0.30]           # VB boundaries in mm
LEVELS = {
    1: ("New tool", "Sharp edge, best surface finish.", "No action needed."),
    2: ("Light wear", "Normal early wear, cutting is stable.", "No action needed."),
    3: ("Moderate wear", "Wear is building up.",
        "Start monitoring; plan a tool change."),
    4: ("Heavy wear", "Part quality is at risk.",
        "Replace the tool at the end of the current operation."),
    5: ("Worn out", "Past the safe wear limit.",
        "STOP and replace immediately - risk of breakage and machine damage."),
}
REPLACE_LIMIT = 0.30             # a tool should be replaced before this VB

# physical-property inputs
MATERIALS = {1: ("Cast iron", 1.00), 2: ("Carbon steel", 1.15),
             3: ("Stainless steel", 1.35)}   # name, wear factor H
COATINGS = {1: ("Uncoated", 1.00), 2: ("Coated", 0.70)}  # name, coating factor

def vb_to_level(vb):
    """Convert a flank-wear value (mm) to wear level 1-5."""
    return int(np.searchsorted(LEVEL_EDGES, vb, side="right") + 1)

def severity(doc, feed, H, coating=1.0):
    """Wear-rate factor: cutting conditions x material x tool coating."""
    return (feed / 0.25) ** 0.55 * (doc / 0.75) ** 0.40 * H * coating

def wear_curve(t_min, k):
    t = np.maximum(t_min, 0.0)
    return 0.055 * np.sqrt(t * k) + 0.0035 * k * t + 0.010 * (np.exp(0.045 * k * t) - 1.0)

def _chatter_band(n, rng):
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, d=1 / FS_HZ)
    spec[~((f > 55) & (f < 95))] = 0.0
    b = np.fft.irfft(spec, n)
    return b / (b.std() + _EPS)

def synth_window(vb, doc, feed, H, coating, rng, gains=None):
    n = SEG_LEN
    t = np.arange(n) / FS_HZ
    # coated tools also cut with slightly less friction (lower force)
    force = (1.0 + 2.2 * vb) * feed ** 0.8 * doc * H * (0.75 + 0.25 * coating)
    tp = np.sin(2 * np.pi * TOOTH_PASS_HZ * t + rng.uniform(0, 2 * np.pi))
    tp2 = np.sin(2 * np.pi * (FS_HZ - 2 * TOOTH_PASS_HZ) * t)
    ac = force * (0.55 * tp + (0.10 + 0.38 * vb) * tp2) + 0.10 * force * rng.standard_normal(n)
    dc = 1.30 + 0.42 * force + 0.06 * rng.standard_normal(n)
    chat = max(0.0, vb - 0.24) * 1.4
    vbse = (0.08 + 0.20 * vb) * force
    vt = vbse * rng.standard_normal(n) + chat * _chatter_band(n, rng) + 0.2 * vbse * tp
    vs = 0.8 * vbse * rng.standard_normal(n) + 0.7 * chat * _chatter_band(n, rng)
    def ae(scale):
        base = np.abs(rng.standard_normal(n)) * scale * (0.06 + 0.11 * vb) * H
        for _ in range(rng.poisson(3 + 14 * vb)):
            i = rng.integers(0, n - 12)
            base[i:i + 12] += scale * rng.uniform(0.4, 1.1) * (0.3 + 1.6 * vb) * np.exp(-np.arange(12) / 3)
        return base
    seg = dict(zip(CHANNELS, [ac, dc, vt, vs, ae(1.0), ae(0.8)]))
    if gains:
        seg = {c: gains[c] * x for c, x in seg.items()}
    return seg

FEATURES = ["smcAC_rms", "smcDC_mean", "vib_table_rms", "vib_spindle_rms",
            "AE_table_rms", "AE_spindle_rms", "AE_table_kurtosis",
            "chatter_band_ratio", "tooth_harmonic_ratio",
            "specific_cut_energy", "force_wear_index",
            "DOC", "feed", "wear_factor_H", "coating_factor",
            "cum_cut_time", "cum_mrr"]

def clean_signal(x):
    """Remove electrical spikes: values far from the typical level are pulled
    back to the nearest reasonable value (the outlier step in the outline)."""
    med = np.median(x)
    mad = np.median(np.abs(x - med)) + _EPS
    return np.clip(x, med - 6 * mad, med + 6 * mad)

def _band_ratio(x, lo, hi):
    spec = np.abs(np.fft.rfft(x - x.mean())) ** 2
    f = np.fft.rfftfreq(len(x), d=1 / FS_HZ)
    return float(spec[(f >= lo) & (f < hi)].sum() / (spec.sum() + _EPS))

def window_to_features(window, doc, feed, H, coating, cum_time_min):
    """One sensor recording (6 channels) -> 17 numbers describing it."""
    window = {c: clean_signal(np.asarray(window[c], dtype=float))
              for c in CHANNELS}
    rms = {c: float(np.sqrt(np.mean(window[c] ** 2))) for c in CHANNELS}
    mrr = feed * doc
    f_tp = TOOTH_PASS_HZ
    feats = {
        "smcAC_rms": rms["smcAC"],
        "smcDC_mean": float(np.mean(window["smcDC"])),
        "vib_table_rms": rms["vib_table"],
        "vib_spindle_rms": rms["vib_spindle"],
        "AE_table_rms": rms["AE_table"],
        "AE_spindle_rms": rms["AE_spindle"],
        "AE_table_kurtosis": float(stats.kurtosis(window["AE_table"])),
        "chatter_band_ratio": _band_ratio(window["vib_table"], 55, 95),
        "tooth_harmonic_ratio": _band_ratio(window["smcAC"], FS_HZ - 2 * f_tp - 3,
                                            FS_HZ - 2 * f_tp + 3)
        / (_band_ratio(window["smcAC"], f_tp - 3, f_tp + 3) + _EPS),
        "DOC": doc, "feed": feed,
        "wear_factor_H": H, "coating_factor": coating,
        "cum_cut_time": cum_time_min, "cum_mrr": cum_time_min * mrr,
    }
    feats["specific_cut_energy"] = feats["smcAC_rms"] * feats["smcDC_mean"] / (mrr + _EPS)
    feats["force_wear_index"] = feats["smcAC_rms"] / (feed ** 0.8 * doc * H + _EPS)
    return feats

# 16 cases: 8 cutting combos, each run uncoated and coated, materials mixed
DOE = [
    (1.5, 0.5, 1.00, 1.00), (0.75, 0.5, 1.35, 1.00), (0.75, 0.25, 1.15, 1.00),
    (1.5, 0.25, 1.35, 1.00), (1.5, 0.5, 1.35, 1.00), (1.5, 0.25, 1.00, 1.00),
    (0.75, 0.25, 1.35, 1.00), (0.75, 0.5, 1.15, 1.00),
    (1.5, 0.5, 1.00, 0.70), (0.75, 0.5, 1.35, 0.70), (0.75, 0.25, 1.00, 0.70),
    (1.5, 0.25, 1.15, 0.70), (1.5, 0.5, 1.35, 0.70), (1.5, 0.25, 1.15, 0.70),
    (0.75, 0.25, 1.35, 0.70), (0.75, 0.5, 1.00, 0.70),
]

def build_training_table(seed=RNG_SEED):
    rng = np.random.default_rng(seed)
    rows = []
    for case_id, (doc, feed, H, coat) in enumerate(DOE, 1):
        k = severity(doc, feed, H, coat)
        gains = {c: float(np.clip(rng.normal(1.0, 0.22), 0.4, 1.8)) for c in CHANNELS}
        t = 0.0
        while True:
            t += rng.uniform(0.4, 0.8) if t < 3.0 else rng.uniform(0.8, 1.6)
            vb = float(wear_curve(np.array([t]), k)[0])
            if vb > 0.45 or t > 120:
                break
            w = synth_window(vb, doc, feed, H, coat, rng, gains)
            f = window_to_features(w, doc, feed, H, coat, t)
            f.update({"case": case_id, "VB": vb})
            rows.append(f)
    return pd.DataFrame(rows)


def minutes_for_wear(vb_target, doc, feed, H, coating=1.0):
    """How many minutes of cutting produce this wear at these settings?"""
    k = severity(doc, feed, H, coating)
    t = np.linspace(0.0, 120.0, 4801)
    return float(t[np.argmin(np.abs(wear_curve(t, k) - vb_target))])
