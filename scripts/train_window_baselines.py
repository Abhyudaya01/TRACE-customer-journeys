"""Window-feature baselines (GBDT, logistic regression) with seeds and prediction files.

Script version of the GBDT and logistic regression in
notebooks/colab/training/Criteo_Baselines_Colab.ipynb: the same inputs as the window
Transformers (the last 14 windows' 7 activity series, their sums over the windows, and the
static + full-history features), the same 1% negative sample and the same model settings. They
are the "headline" baselines on the slides; scripts/run_baselines.py has the history-features-only
versions (`gbdt`, `logistic` in results.csv), which score lower.

Prediction names: ``gbdt_window`` and ``logistic_window`` (``_w6h`` etc. on other window lengths),
so they never mix with run_baselines.py's ``gbdt`` / ``logistic`` files.

    # three seeds of the GBDT (CPU; Criteo needs ~100 GB RAM, about 15-25 min per seed)
    for s in 1 2 3; do
      python scripts/train_window_baselines.py --model gbdt --data-dir data/processed/criteo_w12h \\
          --seed $s --save-predictions results/predictions
    done
    # logistic regression, one seed (no seed-dependent training beyond the negative sample)
    python scripts/train_window_baselines.py --model logistic --data-dir data/processed/criteo_w12h \\
        --seed 1 --save-predictions results/predictions

``--seed`` draws the 1% negative sample and is the GBDT's random_state (its early-stopping split),
like the window models' seeds. ``--seed 42`` reproduces the Colab runs in results/tables/colab_v2/.

Outputs (``--out-dir``, default results/tables/window_baselines_<dataset>/):
    raw/<protocol>_<model>_window_seed<seed>.json, conversion_window_baselines.csv, run_config.json
With ``--save-predictions DIR``: DIR/<model>_window__seed<seed>__<chrono_test|user_test>.parquet
plus the ``.meta.json`` sidecar for results/tables/results.csv.
"""

from __future__ import annotations

import os

_THREADS = os.environ.get("SLURM_CPUS_PER_TASK", "8")
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, _THREADS)

from pathlib import Path
import argparse
import json
import platform
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.preprocess import write_table  # noqa: E402
from src.evaluation.metrics import best_f1_threshold, conversion_metrics  # noqa: E402
from src.training.window_data import WindowData  # noqa: E402

PRED_SPLIT_NAME = {"chronological": "chrono_test", "user_disjoint": "user_test"}
CONV_COLS = ["protocol", "model", "seed", "pr_auc", "roc_auc", "f1", "balanced_accuracy",
             "binary_cross_entropy", "brier", "expected_calibration_error", "top_decile_conversion_rate",
             "top_decile_lift", "top_decile_gain", "base_rate", "val_pr_auc", "n_test", "n_test_pos",
             "fit_seconds"]


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", nargs="+", default=["gbdt"], choices=["gbdt", "logistic"])
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--protocols", nargs="+", default=["chronological", "user_disjoint"],
                    choices=["chronological", "user_disjoint", "user_disjoint_future"])
    ap.add_argument("--seed", type=int, default=1, help="negative sample and GBDT random_state")
    ap.add_argument("--model-seed", type=int, default=None, help="GBDT random_state if different from --seed")
    ap.add_argument("--neg-rate", type=float, default=0.01)
    lb = ap.add_mutually_exclusive_group()
    lb.add_argument("--lookback-hours", type=float, default=168)
    lb.add_argument("--lookback-windows", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=2_000_000, help="positions per prediction chunk")
    ap.add_argument("--max-shards", type=int, default=None, help="debug: first N user shards only")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--save-predictions", type=Path, default=None, metavar="DIR")
    ap.add_argument("--force", action="store_true")
    return ap.parse_args(argv)


def resolve(p: Path | None) -> Path | None:
    return None if p is None else (p if p.is_absolute() else REPO_ROOT / p)


def hours_label(h: float) -> str:
    return f"{round(h * 60)}m" if h < 1 else f"{h:g}h"


def history_label(data: WindowData) -> str:
    lab = f"w{hours_label(data.window_hours)}_{data.lookback}lags"
    return lab if data.window_hours == data.target_hours else f"{lab}_in_w{hours_label(data.target_hours)}"


def model_name(model: str, data: WindowData) -> str:
    suffix = "" if data.window_hours == data.target_hours else f"_w{hours_label(data.window_hours)}"
    return f"{model}_window{suffix}"


def features(data: WindowData, idx: np.ndarray) -> np.ndarray:
    """The notebook's inputs: lookback x 7 activity series, their sums, static + history features."""
    rows, _ = data.history_rows(idx)
    X = data.Fw[rows]                                           # (n, lookback, 7), windows <= t only
    return np.concatenate([X.reshape(len(X), -1), X.sum(1), data.static_features(idx)], axis=1)


class WindowGBDT:
    def __init__(self, seed: int):
        self.m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31,
                                                early_stopping=True, validation_fraction=0.1, random_state=seed)

    def fit(self, Z, y):
        self.m.fit(Z, y)
        return {"n_iter": int(self.m.n_iter_)}

    def predict_proba(self, Z):
        return self.m.predict_proba(Z)[:, 1]


class WindowLogistic:
    def __init__(self, seed: int):
        self.scaler, self.lr = StandardScaler(), LogisticRegression(max_iter=500, C=1.0)

    def fit(self, Z, y):
        self.lr.fit(self.scaler.fit_transform(Z), y)
        return {"n_iter": int(self.lr.n_iter_[0])}

    def predict_proba(self, Z):
        return self.lr.predict_proba(self.scaler.transform(Z))[:, 1]


MODELS = {"gbdt": WindowGBDT, "logistic": WindowLogistic}


def predict(model, data: WindowData, idx: np.ndarray, chunk: int) -> np.ndarray:
    out = np.empty(len(idx), dtype=np.float64)
    for s in range(0, len(idx), chunk):
        out[s:s + chunk] = model.predict_proba(features(data, idx[s:s + chunk]))
    return data.to_true_prob(out)


def write_meta(pred_path: Path, **meta):
    try:
        from src.evaluation.results_table import write_run_meta
    except ImportError:
        return None
    return write_run_meta(pred_path, **meta)


def run_one(args, data: WindowData, protocol: str, model: str, out_dir: Path) -> dict:
    name = model_name(model, data)
    model_seed = args.seed if args.model_seed is None else args.model_seed
    tag = f"{protocol}_{name}_seed{args.seed}"
    path = out_dir / "raw" / f"{tag}.json"
    pred_dir = resolve(args.save_predictions)
    pred_path = None if pred_dir is None or protocol not in PRED_SPLIT_NAME else \
        pred_dir / f"{name}__seed{args.seed}__{PRED_SPLIT_NAME[protocol]}.parquet"
    if path.exists() and not args.force and (pred_path is None or pred_path.exists()):
        print(f"  {tag}: already done (skipping; --force to rerun)")
        return json.loads(path.read_text())

    print(f"  {tag}: training")
    m = data.split_masks(protocol)
    tr = data.train_sample(m)
    val_idx, test_idx = np.flatnonzero(m["val"]), np.flatnonzero(m["test"])
    t0 = time.time()
    clf = MODELS[model](model_seed)
    info = clf.fit(features(data, tr), data.y[tr])
    fit_s = time.time() - t0
    p_val = predict(clf, data, val_idx, args.chunk)
    thr, _ = best_f1_threshold(data.y[val_idx], p_val)
    p_test = predict(clf, data, test_idx, args.chunk)
    res = {"task": "conversion", "protocol": protocol, "model": name, "seed": args.seed, "model_seed": model_seed,
           "lookback": data.lookback, "window_hours": data.window_hours, "neg_rate": args.neg_rate,
           "val_pr_auc": float(average_precision_score(data.y[val_idx], p_val)),
           **conversion_metrics(data.y[test_idx], p_test, threshold=thr),
           "f1_threshold_from_val": thr, "n_test": int(len(test_idx)), "n_test_pos": int(data.y[test_idx].sum()),
           "n_train_sample": int(len(tr)), "n_features": int(features(data, tr[:1]).shape[1]),
           "fit_seconds": round(fit_s, 1), **info}
    if pred_path is not None:
        df = pd.DataFrame({"uid": data.pos_uid[test_idx], "window": data.pos_key_window[test_idx].astype("int32"),
                           "score": p_test})
        if df.duplicated(["uid", "window"]).any():
            raise RuntimeError(f"{name}/{protocol}: duplicate (uid, window) test rows")
        saved = write_table(df, pred_path)
        side = write_meta(saved, config=f"neg{args.neg_rate * 100:g}pct", history=history_label(data),
                          source="scripts/train_window_baselines.py", gpu_hours=0.0, hardware="cpu",
                          notes=f"{info['n_iter']} iterations, model seed {model_seed}")
        res["predictions_file"] = str(saved)
        print(f"    saved {len(test_idx):,} test predictions -> {saved}" + (f" (+ {side.name})" if side else ""))
    res["total_seconds"] = round(time.time() - t0, 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=2))
    print(f"  {tag}: test PR-AUC {res['pr_auc']:.4f} | ROC-AUC {res['roc_auc']:.4f} | {res['total_seconds']:.0f}s")
    return res


def main(argv=None) -> None:
    args = parse_args(argv)
    data_dir = resolve(args.data_dir)
    out_dir = resolve(args.out_dir) or REPO_ROOT / "results" / "tables" / f"window_baselines_{data_dir.name}"
    print(f"Models {args.model} | data {data_dir} | out {out_dir}")
    data = WindowData(data_dir, lookback_hours=args.lookback_hours, lookback_windows=args.lookback_windows,
                      neg_rate=args.neg_rate, neg_seed=args.seed, max_shards=args.max_shards)
    for prot in args.protocols:
        print(f"\n=== {prot} ===")
        for model in args.model:
            run_one(args, data, prot, model, out_dir)
    results = [json.loads(f.read_text()) for f in sorted((out_dir / "raw").glob("*.json"))]
    if results:
        df = pd.DataFrame(results)
        df[[c for c in CONV_COLS if c in df.columns] + ["lookback", "n_features", "n_iter"]].to_csv(
            out_dir / "conversion_window_baselines.csv", index=False)
    (out_dir / "run_config.json").write_text(json.dumps({
        "python": platform.python_version(), "data_dir": data_dir.name, "lookback": data.lookback,
        "history_features": data.hist_cols, **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}},
        indent=2))
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
