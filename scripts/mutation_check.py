"""Plant one bug at a time and check that the unit tests notice. Run from the repository root."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MUTATIONS = [
    ("data", "noise_std = rng.uniform(0.05, 0.2, size=p)", "noise_std = rng.uniform(0.05, 0.3, size=p)"),
    ("data", "targets.append((T - 1) - t)", "targets.append(T - t)"),
    ("preprocess", "last = np.maximum.accumulate(np.where(good, idx, 0))", "last = np.where(good, idx, 0)"),
    ("preprocess", "lead = width - 1 if causal else (width - 1) // 2", "lead = (width - 1) // 2"),
    ("preprocess", "self.scale_ = np.where(std > 0, std, 1.0)", "self.scale_ = np.where(std > 0, 1.0, std)"),
    ("preprocess", "sigma = np.median(np.abs(details[0])) / 0.6745", "sigma = np.median(np.abs(details[0])) * 0.6745"),
    ("preprocess", "power[1:len(x) // 2 + len(x) % 2] *= 2", "power[1:1] *= 2"),
    ("preprocess", "fisher=False", "fisher=True"),
    ("windows", "y.append(tgt[s + width - 1])", "y.append(tgt[s])"),
    ("windows", "return [np.sort(part) for part in np.split(order, cuts)]", "return [np.sort(part) for part in np.split(order[:-1], cuts)]"),
    ("windows", "return X, x[width:]", "return X, x[width - 1:-1]"),
    ("metrics", "np.expm1(-d / 13.0), np.expm1(d / 10.0)", "np.expm1(-d / 10.0), np.expm1(d / 13.0)"),
    ("metrics", "a & ~np.r_[False, a[:-1]]", "a"),
    ("detectors", "return -model.score_samples(X)", "return model.score_samples(X)"),
    ("detectors", '"disagreement": 1 - majority / len(model.estimators_)', '"disagreement": majority / len(model.estimators_)'),
    ("detectors", "return np.sum((Z - (Z @ self.components_.T) @ self.components_) ** 2, axis=1)", "return np.sum(Z ** 2, axis=1)"),
    ("detectors", "return d.reshape(-1, self.k).sum(axis=1)", "return d.reshape(-1, self.k).max(axis=1)"),
    ("detectors", 'side="right")\n    return (above', 'side="left")\n    return (above'),
    ("detectors", "return (above + 1.0) / (n + 1.0)", "return np.maximum(above, 1.0) / n"),
    ("detectors", "acc = max(0.0, acc + s)", "acc = acc + s"),
    ("detectors", "            acc = 0.0\n", "            pass\n"),
    ("detectors", "return np.log(self.alpha / tail_probability", "return np.log(2 * self.alpha / tail_probability"),
    ("detectors", "self.nominal_ = np.sort(self.statistic(calibration))", "self.nominal_ = np.sort(self.statistic(reference))"),
    ("detectors", "lengths.append(hit[0] + 1)", "lengths.append(hit[0])"),
    ("fusion", 'side="right") / len(self.sorted_)', 'side="left") / len(self.sorted_)'),
    ("fusion", "weights[k] / total", "weights[k]"),
    ("rul", "slope = np.tensordot(X, t, axes=([1], [0])) / np.sum(t ** 2)", "slope = np.tensordot(X, t, axes=([1], [0])) / len(t)"),
    ("rul", "+ self.y0_\n", "\n"),
]


def main():
    caught = 0
    for module, old, new in MUTATIONS:
        path = ROOT / "src" / "pdm_sim" / f"{module}.py"
        original = path.read_text()
        assert original.count(old) >= 1, f"pattern not found in {module}: {old!r}"
        try:
            path.write_text(original.replace(old, new, 1))
            run = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-x", "--ignore=tests/test_notebooks.py",
                                  "-p", "no:cacheprovider"], cwd=ROOT, capture_output=True, timeout=900)
            ok = run.returncode != 0
        except subprocess.TimeoutExpired:
            ok = True
        finally:
            path.write_text(original)
        caught += ok
        print(("caught " if ok else "MISSED ") + f"{module}: {old.strip()[:60]!r}", flush=True)
    print(f"{caught}/{len(MUTATIONS)} planted bugs were caught")
    return 0 if caught == len(MUTATIONS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
