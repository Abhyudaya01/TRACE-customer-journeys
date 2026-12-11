# ============================================================
# B04 — RETAILROCKET DATASET LOADER & TRACE INPUT CONSTRUCTION
# Reuse B03 cache; no training, no model changes
# ============================================================
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

B04_START = time.monotonic()
BATCH_SIZE = 512
NUM_WORKERS = 0
STAT_DIM = 15
EXPECTED_PROTOCOL_SHA = "faf582aefcd512ed80eedf89bc68ae7374dd5c3b54a2edbbf9773dc5e759fa9c"
RR_CACHE = Path("/content/TRACE_BITRec/caches/retailrocket_v1")
PERSISTENT_CACHE = Path("/content/drive/MyDrive/TRACE_BITRec/caches/retailrocket_v1")
RR_CACHE.mkdir(parents=True, exist_ok=True)

print("=" * 75)
print("B04 — RETAILROCKET DATASET LOADER")
print("=" * 75)

# 1. Verify and restore the locked B03 cache if needed.
def b04_sha(path):
    with open(path, "rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def b04_verified_file(name, expected_sha):
    local = RR_CACHE / name
    if not local.is_file() or b04_sha(local) != expected_sha:
        remote = PERSISTENT_CACHE / name
        assert remote.is_file(), f"Missing persistent cache: {remote}"
        assert b04_sha(remote) == expected_sha, f"Invalid persistent cache: {remote}"
        shutil.copy2(remote, local)
        assert b04_sha(local) == expected_sha, f"Copy verification failed: {local}"
    return local


protocol_path = b04_verified_file("protocol.json", EXPECTED_PROTOCOL_SHA)
PROTOCOL = json.loads(protocol_path.read_text())
PROTOCOL_SHA = EXPECTED_PROTOCOL_SHA
SEQ_LEN = int(PROTOCOL["sequence_length"])
SEED = int(PROTOCOL["seed"])
PAD_ID = int(PROTOCOL["padding_id"])
OOV_ID = int(PROTOCOL["unknown_id"])
N_ITEMS = int(PROTOCOL["n_training_items"])
N_BEHAVIORS = len(PROTOCOL["behavior_mapping"])
N_ITEM_TOKENS = N_ITEMS + 2
assert (SEQ_LEN, PAD_ID, OOV_ID, N_BEHAVIORS) == (25, 0, 1, 3)
assert PROTOCOL["behavior_mapping"] == {"view": 1, "addtocart": 2, "transaction": 3}

RR_ARRAYS = {}
for name, spec in PROTOCOL["arrays"].items():
    path = b04_verified_file(f"{name}.npy", spec["sha256"])
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    assert list(arr.shape) == spec["shape"]
    assert str(arr.dtype) == spec["dtype"]
    RR_ARRAYS[name] = arr

print("B03 cache integrity: PASSED")

# 2. Dataset returns target positions only. Collator builds whole batches.
class RRTargetDataset(Dataset):
    def __init__(self, positions):
        self.positions = positions

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, idx):
        return int(self.positions[idx])


STAT_NAMES = [
    "log_full_history_count", "log_retained_count", "log_unique_items",
    "repeat_fraction", "view_fraction", "cart_fraction", "purchase_fraction",
    "log_cart_count", "log_purchase_count", "log_span_hours",
    "log_mean_gap_hours", "log_max_gap_hours", "last_view", "last_cart",
    "last_purchase",
]
assert len(STAT_NAMES) == STAT_DIM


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


rr_collate = RRCollator(RR_ARRAYS, SEQ_LEN)

# 4. Full populations; only training is shuffled.
RR_DATASETS = {
    split: RRTargetDataset(RR_ARRAYS[key])
    for split, key in {
        "train": "train_positions", "val": "val_positions", "test": "test_positions",
        "val_purchase": "val_purchase_positions", "test_purchase": "test_purchase_positions",
    }.items()
}


def make_rr_loader(split, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS):
    return DataLoader(
        RR_DATASETS[split], batch_size=batch_size, shuffle=(split == "train"),
        drop_last=False, num_workers=num_workers, pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0), collate_fn=rr_collate,
        generator=torch.Generator().manual_seed(SEED),
    )


train_loader = make_rr_loader("train")
val_loader = make_rr_loader("val")
test_loader = make_rr_loader("test")
val_purchase_loader = make_rr_loader("val_purchase")
test_purchase_loader = make_rr_loader("test_purchase")
RR_LOADERS = dict(train=train_loader, val=val_loader, test=test_loader,
                  val_purchase=val_purchase_loader, test_purchase=test_purchase_loader)

# 5. Audit representative actual batches, without running a model.
def audit_rr_batch(batch, split):
    x, y = batch["inputs"], batch["targets"]
    b, l = x["item"].shape
    v = x["valid"]
    a = RR_ARRAYS
    p = y["position"].numpy()
    stop = a["history_stop"][p].astype(np.int64)
    full = stop - a["user_start"][p].astype(np.int64)
    n = np.minimum(full, SEQ_LEN)
    idx = (stop - n)[:, None] + np.arange(SEQ_LEN)[None, :]
    ix = idx[v.numpy()]
    assert l == SEQ_LEN and x["stats"].shape == (b, STAT_DIM)
    assert torch.equal(v.sum(1), torch.from_numpy(n))
    assert not ((~v[:, :-1]) & v[:, 1:]).any()
    assert np.all(a["uid"][ix] == np.repeat(a["uid"][p], n))
    assert np.all(a["timestamp"][ix] < np.repeat(a["timestamp"][p], n))
    assert np.all(a["event_role"][ix] <= (1 if split.startswith("test") else 0))
    assert torch.equal(x["item"][v], torch.from_numpy(a["item"][ix].astype(np.int64)))
    assert torch.equal(x["item_relation_id"][v], torch.from_numpy(a["relation_id"][ix].astype(np.int64)))
    for key in ("item", "behavior", "item_relation_id", "age", "gap", "engagement"):
        assert (x[key][~v] == 0).all(), key
    assert ((x["item"][v] >= 1) & (x["item"][v] < N_ITEM_TOKENS)).all()
    assert ((x["behavior"][v] >= 1) & (x["behavior"][v] <= N_BEHAVIORS)).all()
    for key in ("age", "gap", "stats", "engagement"):
        assert torch.isfinite(x[key]).all() and (x[key] >= 0).all(), key
    assert (x["age"][torch.arange(b), torch.from_numpy(n - 1)] == 0).all()
    assert (x["gap"][:, 0] == 0).all()
    assert (x["age"][:, :-1][v[:, 1:]] >= x["age"][:, 1:][v[:, 1:]]).all()
    assert torch.equal(y["known_item"], y["item"] >= 2)
    assert torch.equal(y["item"], torch.from_numpy(a["item"][p].astype(np.int64)))
    assert torch.equal(y["behavior"], torch.from_numpy(a["behavior"][p].astype(np.int64) - 1))
    if split == "train":
        assert y["known_item"].all()
    if split.endswith("purchase"):
        assert (y["behavior"] == 2).all()
    print(f"{split:14s} | {b:4d} samples | valid tokens {int(v.sum()):6,d} | PASSED")


print("\nBATCH AUDIT (deterministic sample from each population)")
rng = np.random.default_rng(SEED)
for split, ds in RR_DATASETS.items():
    assert len(ds) > 0
    positions = rng.choice(ds.positions, size=min(BATCH_SIZE, len(ds)), replace=False)
    audit_rr_batch(rr_collate(positions), split)

# Also verify actual DataLoader output (fresh generator, not training loader state).
example_batch = next(iter(make_rr_loader("train")))
audit_rr_batch(example_batch, "train")
print("\nINPUT TENSOR SHAPES")
for key, t in example_batch["inputs"].items():
    print(f"{key:20s} {str(tuple(t.shape)):18s} {t.dtype}")
print("\nTARGET TENSOR SHAPES")
for key, t in example_batch["targets"].items():
    print(f"{key:20s} {str(tuple(t.shape)):18s} {t.dtype}")

# 6. Save input contract separately; leave B03 cache unchanged.
B04_AUDIT = {
    "protocol_sha256": PROTOCOL_SHA, "sequence_length": SEQ_LEN,
    "batch_size": BATCH_SIZE, "num_workers": NUM_WORKERS,
    "n_items": N_ITEMS, "n_item_tokens": N_ITEM_TOKENS,
    "population": {k: len(v) for k, v in RR_DATASETS.items()},
    "context_features": STAT_NAMES, "padding": "right",
    "time_unit": "hours", "age_anchor": "last observed historical event",
    "engagement": "cart or purchase", "target_behavior_labels": "0=view, 1=cart, 2=purchase",
    "target_item_labels": "B03 IDs unchanged; known IDs 2..N_ITEMS+1",
    "pairwise_relations": "construct in B05 with original RelationalBlock conventions",
    "batch_audit": "sampled batches and train loader passed", "model_training": False,
}
AUDIT_PATH = Path("/content/drive/MyDrive/TRACE_BITRec/audits/retailrocket_loader_audit.json")
AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
AUDIT_PATH.write_text(json.dumps(B04_AUDIT, indent=2))

print("\n" + "=" * 75)
print("B04 COMPLETE")
print("=" * 75)
for split, loader in RR_LOADERS.items():
    print(f"{split:14s}: {len(loader.dataset):,} samples | {len(loader):,} batches")
print("Catalog:", f"{N_ITEMS:,}")
print("Context dimension:", STAT_DIM)
print("B03 protocol unchanged: YES")
print("Training performed: NONE")
print("Test model inference: NONE")
print("Audit saved:", AUDIT_PATH)
print("Elapsed seconds:", round(time.monotonic() - B04_START, 2))
