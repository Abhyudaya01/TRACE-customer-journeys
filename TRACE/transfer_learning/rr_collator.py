import numpy as np
import torch

class RRCollator:
    def __init__(self, arrays, length):
        self.a = arrays
        self.length = length
        self.offset = np.arange(length, dtype=np.int64)[None, :]

    def __call__(self, positions):
        a = self.a
        p = np.asarray(positions, dtype=np.int64)
        stop = a["history_stop"][p].astype(np.int64)
        full = stop - a["user_start"][p].astype(np.int64)
        assert np.all(full > 0)
        n = np.minimum(full, self.length)
        start = stop - n
        valid = self.offset < n[:, None]
        # Padding uses a safe gather index, then is explicitly zeroed.
        idx = np.where(valid, start[:, None] + self.offset, start[:, None])
        item = np.where(valid, a["item"][idx], 0).astype(np.int64)
        behavior = np.where(valid, a["behavior"][idx], 0).astype(np.int64)
        relation = np.where(valid, a["relation_id"][idx], 0).astype(np.int64)
        ts = a["timestamp"][idx].astype(np.int64)

        # RetailRocket timestamps are milliseconds; TRACE ages/gaps in hours.
        # Never use the future target timestamp for model features.
        anchor = a["timestamp"][stop - 1].astype(np.int64)
        age = np.where(valid, (anchor[:, None] - ts) / 3_600_000.0, 0).astype(np.float32)
        gap = np.zeros_like(age)
        gap[:, 1:] = np.where(valid[:, 1:], (ts[:, 1:] - ts[:, :-1]) / 3_600_000.0, 0)
        # First retained event has no gap inside the truncated input.
        engagement = (valid & (behavior >= 2)).astype(np.float32)

        # 3. Fifteen history-only context features.
        ordered = np.sort(relation, axis=1)
        unique = (ordered[:, 0] > 0).astype(np.int64)
        unique += ((ordered[:, 1:] > 0) & (ordered[:, 1:] != ordered[:, :-1])).sum(axis=1)
        views = (behavior == 1).sum(axis=1)
        carts = (behavior == 2).sum(axis=1)
        buys = (behavior == 3).sum(axis=1)
        last = behavior[np.arange(len(p)), n - 1]
        stats = np.stack([
            np.log1p(full), np.log1p(n), np.log1p(unique),
            (n - unique) / n, views / n, carts / n, buys / n,
            np.log1p(carts), np.log1p(buys), np.log1p(age.max(axis=1)),
            np.log1p(gap.sum(axis=1) / np.maximum(n - 1, 1)),
            np.log1p(gap.max(axis=1)), last == 1, last == 2, last == 3,
        ], axis=1).astype(np.float32)

        inputs = {
            "item": item, "behavior": behavior, "item_relation_id": relation,
            "age": age, "gap": gap, "valid": valid,
            "engagement": engagement, "stats": stats,
        }
        # Labels/metadata are deliberately outside the model input dictionary.
        targets = {
            "item": a["item"][p].astype(np.int64),
            "behavior": a["behavior"][p].astype(np.int64) - 1,
            "known_item": a["item"][p] >= 2,
            "position": p,
        }
        return {
            "inputs": {k: torch.from_numpy(v) for k, v in inputs.items()},
            "targets": {k: torch.from_numpy(v) for k, v in targets.items()},
        }
