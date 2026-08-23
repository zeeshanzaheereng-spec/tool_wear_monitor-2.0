"""Train the wear model and save it, so the web app starts instantly.

Run once (or whenever physics_core.py changes):
    python train_model.py
Writes:  model/wear_model.joblib  and  model/meta.json
"""

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold

from physics_core import FEATURES, RNG_SEED, build_training_table, vb_to_level

OUT = Path(__file__).parent / "model"
OUT.mkdir(exist_ok=True)


def train():
    tbl = build_training_table()
    X, vb, cases = tbl[FEATURES].values, tbl["VB"].values, tbl["case"].values
    # physics rule: predicted wear may only increase with tool usage
    usage_rule = np.array([1 if f in ("cum_cut_time", "cum_mrr") else 0
                           for f in FEATURES])

    # honest evaluation: every test fold = cutting cases never seen in training
    accs, f1s, within1 = [], [], []
    for tr, te in GroupKFold(5).split(X, vb, cases):
        m = HistGradientBoostingRegressor(monotonic_cst=usage_rule,
                                          max_iter=350, learning_rate=0.06,
                                          random_state=RNG_SEED)
        m.fit(X[tr], vb[tr])
        lt = np.array([vb_to_level(v) for v in vb[te]])
        lp = np.array([vb_to_level(v) for v in m.predict(X[te])])
        accs.append(accuracy_score(lt, lp))
        f1s.append(f1_score(lt, lp, average="macro"))
        within1.append(float(np.mean(np.abs(lt - lp) <= 1)))

    model = HistGradientBoostingRegressor(monotonic_cst=usage_rule,
                                          max_iter=350, learning_rate=0.06,
                                          random_state=RNG_SEED)
    model.fit(X, vb)

    fresh = tbl[tbl["VB"] < 0.10]
    force_scale = fresh["wear_factor_H"] * (0.75 + 0.25 * fresh["coating_factor"])
    meta = {
        "baselines": {
            "sce_per_force": float((fresh["specific_cut_energy"]
                                    / force_scale).median()),
            "chatter": float(fresh["chatter_band_ratio"].median()),
            "ae_kurt": float(fresh["AE_table_kurtosis"].median()),
        },
        "metrics": {
            "level_accuracy_unseen_cases": round(float(np.mean(accs)), 3),
            "f1_macro": round(float(np.mean(f1s)), 3),
            "within_one_level": round(float(np.mean(within1)), 3),
            "n_training_recordings": int(len(tbl)),
        },
    }
    joblib.dump(model, OUT / "wear_model.joblib")
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print("Saved model/wear_model.joblib and model/meta.json")
    print(json.dumps(meta["metrics"], indent=2))
    return model, meta


if __name__ == "__main__":
    train()
