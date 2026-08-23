# 🔧 Tool Wear Monitoring System

A web-based decision-support tool that estimates **how worn a milling cutting tool is right now** from sensor readings — spindle motor current, vibration, and acoustic emission (the same six signals as the NASA milling dataset). It reports the wear on a 5-level scale with a recommended action, the flank wear value in mm, and the estimated remaining tool life.

Built for the ENGG*6390 project *"Predicting Tool Wear in Manufacturing Operations Using Machine Learning"* (University of Guelph, supervisor: Dr. Hussien Hegab), with machining physics built into the data, the features, and the model.

## The five wear levels

| Level | Flank wear VB | Name | What to do |
|---|---|---|---|
| 1 | < 0.10 mm | New tool | No action needed |
| 2 | 0.10 – 0.18 mm | Light wear | No action needed |
| 3 | 0.18 – 0.25 mm | Moderate wear | Start monitoring; plan a tool change |
| 4 | 0.25 – 0.30 mm | Heavy wear | Replace at the end of the current operation |
| 5 | > 0.30 mm | Worn out | Stop and replace immediately — breakage risk |

## Model quality (honest testing)

Tested only on cutting cases the model has **never seen** — the situation a real machine faces:

- Exact-level accuracy: **87%** · F1-score: **0.87** · Within one level: **100%** · Average wear error: ~0.013 mm

## Run it

**In the browser (free, no installation for visitors):**
1. Push this repository to your GitHub account.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, click **New app**.
3. Pick this repository, branch `main`, main file `app.py` → **Deploy**. You get a public link like `https://<your-app>.streamlit.app` to share with anyone.

**On your own computer:**
```bash
pip install -r requirements.txt
streamlit run app.py
```

**As a notebook:** open [`notebook/Tool_Wear_Monitoring_System.ipynb`](notebook/Tool_Wear_Monitoring_System.ipynb) in Google Colab — same system, menu-driven interface.
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zeeshanzaheereng-spec/tool-wear-monitor/blob/main/notebook/Tool_Wear_Monitoring_System.ipynb)
*(replace `YOUR_USERNAME` after uploading)*

## Three ways to give it sensor input

1. **Try a demo** — simulate a live recording from a tool at any wear level.
2. **Upload a sensor file** — a CSV with the six signal columns (`smcAC, smcDC, vib_table, vib_spindle, AE_table, AE_spindle`), ≥ 1000 rows; a sample file is downloadable inside the app (`sample_window.csv` is also in this repo).
3. **Type the readings** — enter summary values by hand.

## How the physics is built in

- **Sample data that behaves like real data** — wear follows the real three-stage wear curve (break-in → steady → rapid), harder cutting wears the tool faster, and the sensors react the way real sensors do (a worn tool rubs more → more motor current, more vibration, more sound-emission spikes). Generated data means the whole system can be demonstrated before real measurements are available.
- **Physical properties as inputs** — the workpiece material enters as a continuous wear factor (presets for cast iron, carbon steel, and stainless steel, or a custom value) and the tool coating as a wear-slowing factor, so one model covers a shop's real mix of materials and inserts.
- **Physics-based features** — *cutting energy* (motor power ÷ material removed) and a *force-based wear indicator* (current with the cutting settings divided out), so the model can tell a **worn tool** apart from a **heavy cut**.
- **A "wear only grows" rule inside the model** — the model is mathematically prevented from predicting less wear as cutting time increases. This removes impossible predictions and is what makes the **remaining-life estimate** possible.

## Repository structure

```
app.py                  ← the web app (Streamlit)
physics_core.py         ← machining physics, data generation, feature extraction
train_model.py          ← trains the model and saves it (run once)
model/                  ← saved model + quality metrics (shipped, so the app starts instantly)
notebook/               ← the same system as a Google Colab notebook
sample_window.csv       ← example sensor recording to try the file upload
requirements.txt
```

## Using the real NASA milling dataset

The generator in `physics_core.py` is a stand-in for real measurements. To switch: load the NASA records into the same table format inside `build_training_table()` and run `python train_model.py` — the features, the model, the app, and the notebook all stay unchanged.
