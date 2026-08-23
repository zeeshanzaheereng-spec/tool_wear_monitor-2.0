"""Tool Wear Monitoring System - web interface.

Give the app sensor readings from a milling machine and it tells you how worn
the cutting tool is (level 1-5), what to do about it, and how much tool life
remains. Run locally with:  streamlit run app.py
"""

import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from physics_core import (CHANNELS, COATINGS, FEATURES, LEVELS, MATERIALS,
                          REPLACE_LIMIT, SEG_LEN, _EPS, minutes_for_wear,
                          synth_window, vb_to_level, window_to_features)

ROOT = Path(__file__).parent
LEVEL_COLORS = {1: "#2e7d32", 2: "#7cb342", 3: "#f9a825", 4: "#ef6c00", 5: "#c62828"}

st.set_page_config(page_title="Tool Wear Monitor", page_icon="🔧", layout="centered")


# ------------------------------------------------------------ model loading
@st.cache_resource(show_spinner="Loading the wear model...")
def load_model():
    try:
        model = joblib.load(ROOT / "model" / "wear_model.joblib")
        meta = json.loads((ROOT / "model" / "meta.json").read_text())
    except Exception:                        # first run / version mismatch
        from train_model import train        # trains in ~30 s and saves
        model, meta = train()
    return model, meta


MODEL, META = load_model()
BASE = META["baselines"]


# ------------------------------------------------------------ core check
def check_tool(feats: dict) -> dict:
    x = np.array([[feats[f] for f in FEATURES]])
    vb = float(np.clip(MODEL.predict(x)[0], 0.0, 0.60))
    lv = vb_to_level(vb)
    f2 = dict(feats)
    f2["cum_cut_time"] += 5.0
    f2["cum_mrr"] = f2["cum_cut_time"] * feats["feed"] * feats["DOC"]
    vb5 = float(MODEL.predict(np.array([[f2[f] for f in FEATURES]]))[0])
    rate = max((vb5 - vb) / 5.0, 2e-3)
    remaining = max((REPLACE_LIMIT - vb) / rate, 0.0)
    sce_base = BASE["sce_per_force"] * feats["wear_factor_H"] \
        * (0.75 + 0.25 * feats["coating_factor"])
    return {
        "vb": vb, "level": lv, "remaining": remaining,
        "progress": min(vb / REPLACE_LIMIT, 1.0),
        "sce_pct": 100.0 * (feats["specific_cut_energy"] / (sce_base + _EPS) - 1.0),
        "chatter_high": feats["chatter_band_ratio"] > 1.25 * BASE["chatter"],
        "ae_high": feats["AE_table_kurtosis"] > 1.5 * BASE["ae_kurt"],
    }


def show_report(r: dict):
    name, meaning, action = LEVELS[r["level"]]
    color = LEVEL_COLORS[r["level"]]
    st.markdown(
        f"<div style='border-left:8px solid {color}; padding:0.6rem 1rem; "
        f"background:{color}15; border-radius:6px;'>"
        f"<span style='font-size:1.5rem; font-weight:700; color:{color};'>"
        f"Level {r['level']} of 5 — {name}</span><br>"
        f"<b>What it means:</b> {meaning}<br>"
        f"<b>Recommended action:</b> {action}</div>",
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns(2)
    c1.metric("Estimated flank wear", f"{r['vb']:.3f} mm",
              help="Flank wear VB - the standard tool-wear measurement.")
    c2.metric("Remaining tool life",
              "replace now" if r["level"] >= 5 else f"~{r['remaining']:.0f} min",
              help=f"Estimated time until the replacement limit "
                   f"({REPLACE_LIMIT} mm) at the current settings.")
    st.progress(r["progress"],
                text=f"Progress toward replacement: {r['progress']*100:.0f}% "
                     f"of the {REPLACE_LIMIT} mm limit")
    st.markdown("**Why the system thinks so:**")
    e = r["sce_pct"]
    st.write(("⚠️" if e > 25 else "✅") + f" Cutting energy: {e:+.0f}% vs a new "
             "tool of the same material & coating "
             + ("— clear sign of wear friction" if e > 25 else "— normal range"))
    st.write(("⚠️ Chatter vibration: rising — the cut is becoming unstable"
              if r["chatter_high"] else "✅ Chatter vibration: normal"))
    st.write(("⚠️ Sound-emission spikes: high — the cutting edge is chipping"
              if r["ae_high"] else "✅ Sound-emission spikes: normal"))


def settings_inputs(key: str, ask_time: bool = True):
    c1, c2 = st.columns(2)
    doc = c1.number_input("Depth of cut (mm)", 0.1, 5.0, 1.5, 0.05, key=f"d{key}")
    feed = c2.number_input("Feed (mm per revolution)", 0.05, 2.0, 0.5, 0.05,
                           key=f"f{key}")
    choice = c1.selectbox(
        "Workpiece material", [1, 2, 3, 0], index=2,
        format_func=lambda m: "Other (enter wear factor)" if m == 0
        else MATERIALS[m][0], key=f"m{key}",
        help="How hard the material is on the tool. Presets: cast iron 1.00, "
             "carbon steel 1.15, stainless steel 1.35.")
    if choice == 0:
        H = c1.number_input("Material wear factor H", 0.6, 2.5, 1.20, 0.05,
                            key=f"h{key}",
                            help="1.0 = wears the tool like cast iron; "
                                 "higher = harder on the tool.")
    else:
        H = MATERIALS[choice][1]
    coat_choice = c2.radio("Tool coating", [1, 2], horizontal=True,
                           format_func=lambda c: COATINGS[c][0], key=f"c{key}",
                           help="A coated insert wears about 30% slower and "
                                "cuts with slightly less friction.")
    coat = COATINGS[coat_choice][1]
    t = None
    if ask_time:
        t = c2.number_input("Time this tool has been cutting (minutes)",
                            0.0, 300.0, 10.0, 0.5, key=f"t{key}")
    return doc, feed, H, coat, t


# ------------------------------------------------------------ page
st.title("🔧 Tool Wear Monitoring System")
st.caption("Machine learning with physics built in — give it sensor readings "
           "from a milling machine and it tells you how worn the cutting tool "
           "is, what to do, and how much tool life is left.")

with st.sidebar:
    st.header("The five wear levels")
    for lv, (name, meaning, action) in LEVELS.items():
        st.markdown(f"<span style='color:{LEVEL_COLORS[lv]}; font-weight:700;'>"
                    f"Level {lv} — {name}</span><br><small>{meaning} "
                    f"{action}</small>", unsafe_allow_html=True)
    st.divider()
    m = META["metrics"]
    st.header("Model quality")
    st.markdown(
        f"Tested only on cutting cases the model has **never seen**:\n"
        f"- Exact-level accuracy: **{m['level_accuracy_unseen_cases']:.0%}**\n"
        f"- F1-score: **{m['f1_macro']:.2f}**\n"
        f"- Within one level: **{m['within_one_level']:.0%}**")
    st.caption("Trained on physics-governed sample data (same six signals as "
               "the NASA milling dataset). Swap in the real dataset by "
               "retraining with train_model.py.")

tab_demo, tab_file, tab_manual = st.tabs(
    ["🎛️ Try a demo", "📄 Upload a sensor file", "⌨️ Type the readings"])

with tab_demo:
    st.write("Simulate a live sensor recording from a tool at the wear level "
             "you choose, then let the system analyse it.")
    lvl = st.select_slider("Simulate a tool at wear level",
                           options=[1, 2, 3, 4, 5], value=3,
                           format_func=lambda k: f"Level {k} — {LEVELS[k][0]}")
    doc, feed, H, coat, _ = settings_inputs("demo", ask_time=False)
    vb_sim = {1: 0.05, 2: 0.14, 3: 0.22, 4: 0.27, 5: 0.38}[lvl]
    t_sim = minutes_for_wear(vb_sim, doc, feed, H, coat)
    st.caption(f"At these settings, such a tool has been cutting for about "
               f"{t_sim:.0f} minutes — the demo uses that automatically.")
    if st.button("Simulate and check the tool", type="primary"):
        w = synth_window(vb_sim, doc, feed, H, coat, np.random.default_rng())
        show_report(check_tool(window_to_features(w, doc, feed, H, coat,
                                                  t_sim)))

with tab_file:
    st.write(f"Upload a CSV file with the six signal columns "
             f"(`{', '.join(CHANNELS)}`), at least {SEG_LEN} rows — the same "
             f"format as the NASA milling dataset recordings.")
    rng = np.random.default_rng(3)
    sample = pd.DataFrame({c: synth_window(0.22, 1.5, 0.5, 1.35, 1.0, rng)[c]
                           for c in CHANNELS})
    st.download_button("Need a file to try? Download a sample recording",
                       sample.to_csv(index=False).encode(),
                       "sample_window.csv", "text/csv",
                       help="A recording from a moderately worn tool. Use "
                            "depth of cut 1.5, feed 0.5, stainless steel, "
                            "uncoated, and about 4 minutes of cutting time.")
    up = st.file_uploader("Sensor recording (CSV)", type="csv")
    doc, feed, H, coat, t = settings_inputs("file")
    if up is not None and st.button("Check the tool", type="primary",
                                    key="btn_file"):
        df = pd.read_csv(up)
        missing = [c for c in CHANNELS if c not in df.columns]
        if missing or len(df) < SEG_LEN:
            st.error(f"The file needs columns {CHANNELS} and at least "
                     f"{SEG_LEN} rows. Missing: {missing or 'none'}; rows "
                     f"found: {len(df)}.")
        else:
            window = {c: df[c].to_numpy()[:SEG_LEN] for c in CHANNELS}
            show_report(check_tool(window_to_features(window, doc, feed,
                                                      H, coat, t)))

with tab_manual:
    st.write("Enter the summary sensor readings by hand — the defaults shown "
             "are typical values for a moderately used tool.")
    doc, feed, H, coat, t = settings_inputs("man")
    c1, c2 = st.columns(2)
    vals = {
        "smcAC_rms": c1.number_input("Spindle AC current — signal strength (RMS)",
                                     0.0, 10.0, 0.75, 0.01),
        "smcDC_mean": c2.number_input("Spindle DC current — average",
                                      0.0, 10.0, 1.75, 0.01),
        "vib_table_rms": c1.number_input("Table vibration — RMS",
                                         0.0, 5.0, 0.12, 0.01),
        "vib_spindle_rms": c2.number_input("Spindle vibration — RMS",
                                           0.0, 5.0, 0.10, 0.01),
        "AE_table_rms": c1.number_input("Sound emission at table — RMS",
                                        0.0, 5.0, 0.14, 0.01),
        "AE_spindle_rms": c2.number_input("Sound emission at spindle — RMS",
                                          0.0, 5.0, 0.11, 0.01),
        "AE_table_kurtosis": c1.number_input("Sound-emission spikiness (kurtosis)",
                                             0.0, 100.0, 9.0, 0.1),
        "chatter_band_ratio": c2.number_input("Share of vibration in the "
                                              "chatter range (0–1)",
                                              0.0, 1.0, 0.33, 0.01),
        "tooth_harmonic_ratio": c1.number_input("Cutter-tooth overtone "
                                                "strength in current",
                                                0.0, 10.0, 0.15, 0.01),
    }
    if st.button("Check the tool", type="primary", key="btn_man"):
        mrr = feed * doc
        feats = dict(vals, DOC=doc, feed=feed, wear_factor_H=H,
                     coating_factor=coat, cum_cut_time=t, cum_mrr=t * mrr)
        feats["specific_cut_energy"] = (feats["smcAC_rms"] * feats["smcDC_mean"]
                                        / (mrr + _EPS))
        feats["force_wear_index"] = feats["smcAC_rms"] / (feed ** 0.8 * doc
                                                          * H + _EPS)
        show_report(check_tool(feats))

st.divider()
st.caption("ENGG*6390 project — extends the case study \"Predicting Tool Wear "
           "in Manufacturing Operations Using Machine Learning\". Physics "
           "built in: realistic wear-curve sample data, cutting-energy and "
           "force-based features, and a rule that wear can only grow with "
           "tool usage — which is what makes the remaining-life estimate "
           "possible.")
