"""Regenerate docs/figures/overview.png (no TensorFlow needed)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from pdm_sim import data, detectors as dt, metrics, preprocess as pp, rul, windows

fig, ax = plt.subplots(2, 2, figsize=(13, 7.5))

seq, target = data.simple_rul_units()
X, y, unit = windows.make_windows(seq, target, 30)
F = rul.RidgeOnWindow.features(X)
perm = np.random.default_rng(0).permutation(len(X))
a, b = int(0.7 * len(X)), int(0.85 * len(X))
tr, _, te = windows.split_units(len(seq))
splits = [(perm[:a], perm[b:]), (np.flatnonzero(np.isin(unit, tr)), np.flatnonzero(np.isin(unit, te)))]
scores = [metrics.rmse(y[j], ExtraTreesRegressor(30, max_features=0.5, random_state=0, n_jobs=-1).fit(F[i], y[i]).predict(F[j]))
          for i, j in splits]
ax[0, 0].bar(["random window split\n(leaks)", "unseen machines"], scores, color=["#c44", "#468"])
ax[0, 0].set_title("RUL error, extra trees (RMSE, cycles)")

raw, labels, _ = data.periodic_process()
Xs = pp.impute(raw, causal=True)
t = np.arange(len(Xs))
B = np.column_stack([np.ones_like(t), t] + [f(2 * np.pi * t / P) for P in (24, 168) for f in (np.sin, np.cos)])
R = Xs - B @ np.linalg.lstsq(B[:2000], Xs[:2000], rcond=None)[0]
start = int(np.argmax(labels))
view = slice(start - 500, start + 500)
for panel, (Z, title) in zip((ax[0, 1], ax[1, 0]), ((pp.Standardizer().fit(R[:2000]).transform(R), "clean calibration: alarms"),
                                                    (pp.Standardizer().fit(Xs).transform(Xs), "fault inside calibration set: none"))):
    if panel is ax[0, 1]:
        det = dt.SequentialDetector(dt.PCAResidual(n_components=3), alpha=0.05, h=10).fit(Z[:1000], Z[1000:2000])
    else:
        det = dt.SequentialDetector(dt.KNNDistance(5), alpha=0.01, h=8).fit(Z[::2], Z[1::2])
    g, alarm = det.run(Z[view])
    panel.plot(t[view], g)
    panel.plot(t[view][alarm], g[alarm], "r.")
    panel.axvspan(start, start + labels.sum(), color="orange", alpha=0.25)
    panel.axhline(det.h, color="r", ls="--", lw=1)
    panel.set_title(f"accumulator, {title}")

rng = np.random.default_rng(0)
normal = lambda n: rng.normal([50, 5, 70], [3, 0.5, 2], size=(n, 3))
from sklearn.ensemble import IsolationForest, RandomForestClassifier

Xtr = np.vstack([normal(800), normal(80) + [15, 0, 0]])
ytr = np.r_[np.zeros(800), np.ones(80)].astype(int)
rf = RandomForestClassifier(200, random_state=0).fit(Xtr, ytr)
iso = IsolationForest(n_estimators=200, random_state=0).fit(Xtr[ytr == 0])
sc = pp.Standardizer().fit(Xtr[ytr == 0])
knn = dt.KNNDistance(5).fit(sc.transform(Xtr[ytr == 0]))
h_iso = np.quantile(dt.isolation_score(iso, normal(2000)), 0.99)
h_knn = np.quantile(knn(sc.transform(normal(2000))), 0.99)
fault = normal(500) + [0, 3, 0]
rates = [np.mean(rf.predict_proba(fault)[:, 1] > 0.5), np.mean(dt.isolation_score(iso, fault) > h_iso),
         np.mean(knn(sc.transform(fault)) > h_knn)]
ax[1, 1].bar(["random forest\n(supervised)", "isolation forest", "5-NN distance"], rates, color="#468")
ax[1, 1].set_ylim(0, 1.05)
ax[1, 1].set_title("detection rate of a fault type never seen in training")

fig.tight_layout()
fig.savefig(Path(__file__).resolve().parents[1] / "docs" / "figures" / "overview.png", dpi=110)
