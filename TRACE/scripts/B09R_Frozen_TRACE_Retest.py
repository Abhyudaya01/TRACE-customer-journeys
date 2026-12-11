# B09R — restore TRACE and reproduce frozen RetailRocket results, no training.
# Self-contained with the previously verified B04/B05 interfaces and exact B07/B08 evaluator.
from google.colab import drive
drive.mount('/content/drive')
import os, math, time, json, hashlib
from pathlib import Path
ROOT = Path('/content/drive/MyDrive/TRACE_BITRec')
OLD_AUDITS = ROOT / 'audits'
assert ROOT.is_dir(), ROOT
assert (OLD_AUDITS/'retailrocket_b08_v1/evaluation.json').is_file(), 'Missing B08 audit'
ARCH_AUDIT=json.loads((OLD_AUDITS/'trace_architecture_audit.json').read_text())
B04_AUDIT=json.loads((OLD_AUDITS/'retailrocket_loader_audit.json').read_text())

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


# ============================================================
# B05 — TRACE RECOMMENDATION ARCHITECTURE (RetailRocket)
# Original relational blocks, fusion and task MoE; scratch initialization.
# CPU-only forward checks on training examples; no optimization/test inference.
# ============================================================
import hashlib
import inspect
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

B05_START = time.monotonic()
print('=' * 75)
print('B05 — TRACE RECOMMENDATION ARCHITECTURE')
print('=' * 75)
assert B04_AUDIT['protocol_sha256'] == PROTOCOL_SHA
assert (SEQ_LEN, STAT_DIM, N_BEHAVIORS, PAD_ID, OOV_ID) == (25, 15, 3, 0, 1)
assert N_ITEM_TOKENS == N_ITEMS + 2

# 1. Load the exact verified B02 source in a separate namespace.
# Do not overwrite the original TRACE classes or mutate the original files.
B05_SOURCE_SHA = '16ab887671da1d0f34188a647d56f8a6ca1bbc49c201da4acc2832446e68f405'
source_path = Path(ARCH_AUDIT['architecture_source'])
source_bytes = source_path.read_bytes()
assert hashlib.sha256(source_bytes).hexdigest() == B05_SOURCE_SHA
trace_original = {'__name__': 'trace_verified_original'}
exec(compile(source_bytes, str(source_path), 'exec'), trace_original)
OriginalRelationalBlock = trace_original['RelationalBlock']
OriginalBackbone = trace_original['Backbone']
OriginalTRACE = trace_original['TRACE']
assert trace_original['STAT_DIM'] == STAT_DIM
print('B02 architecture fingerprint: VERIFIED')

# Preserve the original TRACE backbone dimensions. A compact, tied item
# embedding is a recommendation-specific choice, not a BITRec requirement.
RR_CFG = dict(d=256, h=8, layers=4, dropout=0.1, experts=4,
              relational=True, heterogeneous=True, summary=True,
              engagement=True, seq_len=SEQ_LEN, item_dim=128,
              behavior_dim=16, n_item_tokens=N_ITEM_TOKENS,
              n_behaviors=N_BEHAVIORS, stat_dim=STAT_DIM)


class TRACERecBackbone(OriginalBackbone):
    def __init__(self, cfg):
        super().__init__(cfg)
        d = cfg['d']
        # Replace only the advertising-specific input embedding/adapter.
        del self.camp, self.cat, self.offsets
        self.item = nn.Embedding(cfg['n_item_tokens'], cfg['item_dim'], padding_idx=0)
        nn.init.normal_(self.item.weight, std=0.02)
        with torch.no_grad():
            # OOV has no positive training target; use a deterministic zero vector.
            self.item.weight[:2].zero_()
        self.behavior = nn.Embedding(cfg['n_behaviors'] + 1, cfg['behavior_dim'], padding_idx=0)
        self.adapter = nn.Sequential(
            nn.Linear(cfg['item_dim'] + cfg['behavior_dim'] + 3, d),
            nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d))

    def forward(self, b):
        # History-only inputs, never the target item, behavior or timestamp.
        c, age, valid = b['item'], b['age'], b['valid']
        B, L = c.shape
        item = self.item(c) * (c >= 2).unsqueeze(-1)
        behavior = self.behavior(b['behavior'])
        num = torch.stack([b['engagement'], torch.log1p(age), torch.log1p(b['gap'])], -1)
        # Original positional-rank and context construction.
        rank = (valid.sum(1, keepdim=True) - torch.arange(L, device=c.device)[None, :]).clamp(0, 128)
        x = self.drop(self.adapter(torch.cat([item, behavior, num], -1)) + self.rank(rank))
        context = self.context(b['stats']) if self.cfg['summary'] else torch.zeros(B, x.shape[-1], device=x.device, dtype=x.dtype)
        z = torch.cat([self.cls.expand(B, -1, -1).to(x.dtype), x], 1)
        # Original temporal buckets and repeated-interaction relations.
        cp = F.pad(b['item_relation_id'], (1, 0))
        ap = F.pad(age, (1, 0))
        vp = F.pad(valid, (1, 0), value=True)
        delta = ap[:, :, None] - ap[:, None, :]
        buckets = torch.log2(1 + delta.abs() * 60).floor().long().clamp(0, 15) + 16 * (delta < 0).long()
        repeated = (cp[:, :, None] == cp[:, None, :]) & (cp[:, :, None] > 0)
        for block in self.blocks:
            z = block(z, vp, ap, buckets, repeated, context)
        # Original pooling and three-way adaptive fusion. Engagement now
        # means a historical cart or purchase instead of an advertising click.
        tokens = z[:, 1:]
        exposure = (tokens * valid[:, :, None]).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        clicked = valid & (b['engagement'] > 0)
        engaged = (tokens * clicked[:, :, None]).sum(1) / clicked.sum(1, keepdim=True).clamp_min(1)
        eng = self.engage(torch.cat([exposure, engaged, torch.log1p(clicked.sum(1, keepdim=True).float())], 1))
        seq = self.sequence(torch.cat([z[:, 0], exposure], 1))
        weights = self.fusion(torch.cat([seq, eng, context], 1)).float()
        if not self.cfg['engagement']:
            weights[:, 1] = float('-inf')
        if not self.cfg['summary']:
            weights[:, 2] = float('-inf')
        weights = weights.softmax(-1).to(seq.dtype)
        return self.norm((torch.stack([seq, eng, context], 1) * weights[:, :, None]).sum(1))


class TRACERec(OriginalTRACE):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.backbone = TRACERecBackbone(cfg)
        # Retain original four expert networks and two task gates.
        del self.conv, self.activity, self.campaign
        d = cfg['d']
        self.item_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, cfg['item_dim']))
        self.behavior_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, cfg['n_behaviors']))

    def forward(self, b):
        z = self.backbone(b)
        ex = torch.stack([e(z) for e in self.experts], 1)
        g = torch.stack([gate(z).float().softmax(-1) for gate in self.gates], 1)
        task = z[:, None] + torch.einsum('btn,bnd->btd', g.to(ex.dtype), ex)
        # No full-catalog score matrix is materialized in forward().
        return {'item_query': self.item_head(task[:, 0]),
                'behavior_logits': self.behavior_head(task[:, 1]).float(),
                'gates': g}

    def score_candidates(self, query, item_ids):
        """Shared candidates [C] -> [B,C], or per-row candidates [B,C] -> [B,C].
        IDs must be known catalog IDs (2..N_ITEMS+1). No padding or OOV candidates.
        Uses tied input embeddings; no independent giant classification matrix.
        """
        if item_ids.ndim not in (1, 2):
            raise ValueError('candidate IDs must have shape [C] or [B,C]')
        if item_ids.dtype != torch.long:
            raise TypeError('candidate IDs must be int64')
        if item_ids.ndim == 2 and item_ids.shape[0] != query.shape[0]:
            raise ValueError('per-row candidate batch mismatch')
        # Bounds checks stay in caller/audits to avoid CUDA synchronization
        # for every training step or scoring chunk.
        w = self.backbone.item(item_ids)
        if item_ids.ndim == 1:
            return query @ w.transpose(0, 1)
        return torch.bmm(w, query.unsqueeze(-1)).squeeze(-1)

    def score_targets(self, query, target_ids):
        return self.score_candidates(query, target_ids[:, None]).squeeze(1)



def rr_move_batch(batch, device):
    return ({k: v.to(device, non_blocking=True) for k, v in batch['inputs'].items()},
            {k: v.to(device, non_blocking=True) for k, v in batch['targets'].items()})

def rr_model_fingerprint(model):
    import hashlib
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def rr_exact_ranks_from_scores(scores, target_ids, known, first_id=2, chunk=16384):
    """Exact ranks for the supplied scores; no history filtering. OOV rank 0.
    Target score is gathered from the same matrix as the candidate scores,
    avoiding numerical mismatches between different scoring kernels.
    """
    n, c = scores.shape
    col = (target_ids - first_id).clamp(0, c-1)
    pos = scores.gather(1, col[:, None])
    ranks = torch.ones(n, dtype=torch.int64, device=scores.device)
    for lo in range(0, c, chunk):
        hi = min(c, lo+chunk)
        s = scores[:, lo:hi]
        ids = torch.arange(first_id+lo, first_id+hi, device=scores.device)
        ranks += ((s > pos) | ((s == pos) & (ids[None, :] < target_ids[:, None]))).sum(1)
    return torch.where(known, ranks, 0)

class RRRankTotals:
    def __init__(self):
        self.n = 0; self.known = 0
        self.sums = {k: 0.0 for k in ('hr@10','hr@50','ndcg@10','ndcg@50','mrr')}
    def add(self, ranks):
        r = np.asarray(ranks, dtype=np.int64)
        self.n += int(r.size); self.known += int((r > 0).sum())
        if not r.size: return
        valid = r > 0
        rr = np.maximum(r, 1).astype(np.float64)
        for k in (10, 50):
            hit = valid & (r <= k)
            self.sums[f'hr@{k}'] += float(hit.sum())
            self.sums[f'ndcg@{k}'] += float((hit / np.log2(rr + 1)).sum())
        self.sums['mrr'] += float((valid / rr).sum())
    def result(self):
        assert self.n > 0
        return dict(n=self.n, known=self.known, unknown=self.n-self.known,
                    **{k: v/self.n for k,v in self.sums.items()})

def rr_rank_unit_test():
    scores = torch.tensor([[3.,3.,1.,0.], [4.,2.,1.,5.], [1.,1.,1.,1.], [0.,1.,2.,3.]])
    target = torch.tensor([3, 2, 5, 1]); known = torch.tensor([True,True,True,False])
    ranks = rr_exact_ranks_from_scores(scores,target,known,chunk=2)
    assert ranks.tolist() == [2,2,4,0], ranks
    t = RRRankTotals(); t.add(ranks.numpy()); v=t.result()
    assert v['n']==4 and v['unknown']==1 and abs(v['hr@10']-.75)<1e-12
    assert abs(v['mrr']-(.5+.5+.25)/4)<1e-12
    assert abs(v['ndcg@10']-(2/math.log2(3)+1/math.log2(5))/4)<1e-12
    t = RRRankTotals(); t.add(np.array([1,10,11,50,51,0])); v=t.result()
    assert abs(v['hr@10']-2/6)<1e-12 and abs(v['hr@50']-4/6)<1e-12
    assert abs(v['mrr']-(1+1/10+1/11+1/50+1/51)/6)<1e-12

def b08_audit_histories():
    a = RR_ARRAYS
    assert np.all((a['item'] >= 1) & (a['item'] <= N_ITEMS+1))
    # Verify full training-only vocabulary, not just targets.
    assert np.array_equal(np.unique(a['raw_item'][a['event_role']==0]), a['item_vocabulary'])
    known = a['item'] >= 2
    assert np.array_equal(a['item_vocabulary'][a['item'][known]-2], a['raw_item'][known])
    assert not np.isin(a['raw_item'][~known], a['item_vocabulary']).any()
    for role, split in enumerate(('train','val','test')):
        p = np.asarray(RR_DATASETS[split].positions, dtype=np.int64)
        expected = np.flatnonzero((a['event_role']==role)&(a['history_stop']>a['user_start']))
        assert np.array_equal(p, expected)
        for off in range(0,len(p),16384):
            q=p[off:off+16384]; stop=a['history_stop'][q].astype(np.int64)
            n=np.minimum(stop-a['user_start'][q], SEQ_LEN)
            assert np.all((stop<=q)&(n>0))
            idx=stop[:,None]-n[:,None]+np.arange(SEQ_LEN)[None,:]
            valid=np.arange(SEQ_LEN)[None,:]<n[:,None]
            ix=idx[valid]
            assert np.all(a['uid'][ix]==np.repeat(a['uid'][q],n))
            assert np.all(a['timestamp'][ix]<np.repeat(a['timestamp'][q],n))
            assert np.all(a['event_role'][ix] <= (1 if role==2 else 0))
        print(f'  {split}: {len(p):,} targets | full retained-history audit PASSED')
    for split in ('val','test'):
        p=RR_DATASETS[split].positions
        assert np.array_equal(p[a['behavior'][p]==3],RR_DATASETS[split+'_purchase'].positions)

def b08_popularity():
    # Counts of ALL training events, including singleton users; no held-out labels.
    a=RR_ARRAYS
    counts=np.bincount(a['item'][a['event_role']==0],minlength=N_ITEMS+2)
    ids=np.arange(2,N_ITEMS+2,dtype=np.int64)
    order=ids[np.lexsort((ids,-counts[ids]))]
    ranks=np.zeros(N_ITEMS+2,dtype=np.int64)
    ranks[order]=np.arange(1,N_ITEMS+1)
    return ranks

def b08_recency_ranks(items, valid, target, pop):
    # Full catalog permutation: distinct known history IDs, most recent first;
    # remaining IDs sorted by training popularity and ascending item ID.
    # OOV/padding are never candidates. Ranks are 0 for OOV targets.
    t=np.asarray(target,dtype=np.int64)
    h=np.where(valid,items,0)
    used=np.zeros_like(h,dtype=bool)
    n=np.zeros(len(t),dtype=np.int64)
    rank=np.zeros_like(n); removed_above=np.zeros_like(n)
    for j in range(h.shape[1]-1,-1,-1):
        v=h[:,j]
        fresh=(v>=2)&~((h[:,j+1:]==v[:,None])&used[:,j+1:]).any(axis=1)
        used[:,j]=fresh
        n+=fresh
        hit=fresh&(v==t)
        rank[hit]=n[hit]
        removed_above+=fresh&(pop[v]<pop[t])
    return np.where(t>=2,np.where(rank>0,rank,n+pop[t]-removed_above),0)

def b08_baseline_test():
    pop=np.array([0,0,1,2,3,4,5])
    h=np.array([[3,2,3,0],[3,2,3,0],[3,2,3,0],[1,0,0,0]])
    t=np.array([3,2,4,1])
    assert b08_recency_ranks(h,h!=0,t,pop).tolist()==[1,2,3,0]
    # Independent brute-force permutation checks.
    rng=np.random.default_rng(42)
    for _ in range(50):
        h=rng.integers(0,7,(20,5)); t=rng.integers(1,7,20)
        got=b08_recency_ranks(h,h!=0,t,pop)
        expected=[]
        for row,k in zip(h,t):
            seen=list(dict.fromkeys(int(i) for i in row[::-1] if i>=2))
            order=seen+[i for i in range(2,7) if i not in seen]
            expected.append(order.index(k)+1 if k>=2 else 0)
        assert np.array_equal(got,expected)

def b08_metrics(r):
    if len(r)==0: return None
    acc=RRRankTotals(); acc.add(r); return acc.result()

@torch.inference_mode()
def b08_eval(model, split, device, pop, bs=512):
    a=RR_ARRAYS; positions=RR_DATASETS[split].positions
    result={k:[] for k in ('position','rank_trace','rank_popularity','rank_recency','repeat','history_length','behavior','known','behavior_pred')}
    model.eval(); old=torch.get_float32_matmul_precision(); torch.set_float32_matmul_precision('highest')
    torch.cuda.synchronize(device); start=time.perf_counter()
    try:
        w=model.backbone.item.weight[2:].detach()
        assert w.shape==(N_ITEMS,RR_CFG['item_dim']) and w.dtype==torch.float32
        for off in range(0,len(positions),bs):
            p=positions[off:off+bs]; batch=rr_collate(p)
            cpu=batch['inputs']; labels=batch['targets']
            t=labels['item'].numpy(); v=cpu['valid'].numpy(); h=cpu['item'].numpy()
            repeat=((cpu['item_relation_id'].numpy()==a['relation_id'][p,None])&v).any(1)
            x,y=rr_move_batch(batch,device)
            with torch.autocast(device_type='cuda',enabled=False):
                out=model(x); scores=out['item_query'].float()@w.T
                assert torch.isfinite(scores).all().item()
                rank=rr_exact_ranks_from_scores(scores,y['item'],y['known_item'],chunk=16384)
                # Independent stable full sort on first 16 rows.
                if off==0:
                    m=min(16,len(p)); order=torch.argsort(scores[:m],dim=1,descending=True,stable=True)
                    ref=((order+2)==y['item'][:m,None]).to(torch.int64)
                    ref=(ref*torch.arange(1,N_ITEMS+1,device=device)[None,:]).sum(1)
                    assert torch.equal(rank[:m],ref), 'Independent rank audit failed'
                pred=out['behavior_logits'].argmax(-1).cpu().numpy()
            values=(p,rank.cpu().numpy(),pop[t],b08_recency_ranks(h,v,t,pop),repeat,v.sum(1),labels['behavior'].numpy(),labels['known_item'].numpy(),pred)
            for k,z in zip(result,values): result[k].append(np.array(z,copy=True))
            del scores,out,rank,x,y
            if (off//bs+1)%100==0: print(f'  {split}: {min(off+bs,len(positions)):,}/{len(positions):,}',flush=True)
        torch.cuda.synchronize(device)
        return {k:np.concatenate(z) for k,z in result.items()},time.perf_counter()-start
    finally: torch.set_float32_matmul_precision(old)

def b08_report(z):
    n=len(z['position']); k=z['known']; rep=z['repeat']; b=z['behavior']; h=z['history_length']
    masks={'all':np.ones(n,dtype=bool),'known_only':k,'repeat_in_last25':rep,
           'novel_in_last25':~rep,'known_repeat':k&rep,'known_novel':k&~rep,
           'view':b==0,'cart':b==1,'purchase':b==2,
           'purchase_repeat':(b==2)&rep,'purchase_novel':(b==2)&~rep,
           'history_1':h==1,'history_2_4':(h>=2)&(h<=4),'history_5_9':(h>=5)&(h<=9),'history_10_25':h>=10}
    report={}
    for group,mask in masks.items():
        report[group]={name:b08_metrics(z['rank_'+name][mask]) for name in ('trace','popularity','recency')}
    report['diagnostics']={'repeat_fraction':float(rep.mean()),'purchase_repeat_fraction':float(rep[b==2].mean()) if (b==2).any() else None,
                           'behavior_accuracy':float((z['behavior_pred']==b).mean())}
    return report

def b08_print(report):
    print(f'{"Group":23s} {"Model":12s} {"N":>9s} '+ ' '.join(f'{k:>9s}' for k in B08_KEYS))
    for group in ('all','purchase','repeat_in_last25','novel_in_last25','known_novel','purchase_repeat','purchase_novel','history_1','history_2_4','history_5_9','history_10_25'):
        for name,m in report[group].items():
            if m is not None: print(f'{group:23s} {name:12s} {m["n"]:9,d} '+ ' '.join(f'{m[k]:9.6f}' for k in B08_KEYS))
    print('Diagnostics:', report['diagnostics'])

B08_KEYS=('hr@10','hr@50','ndcg@10','ndcg@50','mrr')
def b09r_retest():
    assert torch.cuda.is_available(), 'Select a GPU runtime.'
    archive=OLD_AUDITS/'retailrocket_b08_v1'
    old=json.loads((archive/'evaluation.json').read_text())
    assert old['protocol_sha256']==PROTOCOL_SHA and old['epoch']==27
    ckpath=ROOT/'checkpoints/retailrocket_trace_b07_v1/best_epoch_027.pt'
    assert b04_sha(ckpath)==old['checkpoint_sha256'], 'Checkpoint hash mismatch'
    ck=torch.load(ckpath,map_location='cpu',weights_only=True)
    assert ck['epoch']==27 and ck['meta']['protocol_sha256']==PROTOCOL_SHA
    assert ck['meta']['model_config']==RR_CFG
    model=TRACERec(RR_CFG)
    model.load_state_dict(ck['model'],strict=True)
    del ck
    model.requires_grad_(False).eval()
    device=torch.device('cuda',torch.cuda.current_device())
    model.to(device)
    before=rr_model_fingerprint(model)
    assert not any(p.requires_grad for p in model.parameters())
    print('\nB09R — FROZEN TRACE REPRODUCTION')
    print('Checkpoint hash: VERIFIED | epoch 27 | trainable parameters: 0')
    rr_rank_unit_test(); b08_baseline_test(); b08_audit_histories()
    print('\nUSER AND TIME SPLIT DIAGNOSTICS')
    a=RR_ARRAYS
    raw_train_users=np.unique(a['uid'][a['event_role']==0])
    supervised_train_users=np.unique(a['uid'][RR_DATASETS['train'].positions])
    test_p=RR_DATASETS['test'].positions
    test_users=np.unique(a['uid'][test_p])
    print('Unique test users:',len(test_users))
    print('Test users present in raw train:',int(np.isin(test_users,raw_train_users).sum()))
    print('Test users present among supervised train targets:',int(np.isin(test_users,supervised_train_users).sum()))
    latest_train=a['timestamp'][a['event_role']==0].max()
    print('Test targets earlier than latest raw train timestamp:',int((a['timestamp'][test_p]<latest_train).sum()),'/',len(test_p))
    pop=b08_popularity(); report={}; rank_matches={}
    for split in ('val','test'):
        z,seconds=b08_eval(model,split,device,pop)
        result=b08_report(z)
        for group in ('all','purchase','repeat_in_last25','novel_in_last25'):
            for name in ('trace','popularity','recency'):
                got=result[group][name]; expected=old['validation' if split=='val' else 'test'][group][name]
                assert got['n']==expected['n'] and got['known']==expected['known'] and got['unknown']==expected['unknown']
                assert all(abs(got[k]-expected[k])<1e-5 for k in B08_KEYS), (split,group,name,got,expected)
        rankfile=archive/f'{split}_ranks.npz'
        if rankfile.is_file():
            with np.load(rankfile,allow_pickle=False) as saved:
                assert np.array_equal(saved['position'],z['position'])
                same=int((saved['rank_trace']==z['rank_trace']).sum())
                rank_matches[split]=dict(equal=same,total=len(z['position']))
                print(f'{split} exact rank matches: {same:,}/{len(z["position"]):,}')
        else:
            rank_matches[split]=None; print(f'{split}: saved per-target ranks absent; aggregate comparison passed')
        print(f'{split} aggregate reproduction: PASSED | {seconds:.2f}s')
        b08_print(result)
        report[split]=result
    assert before==rr_model_fingerprint(model), 'Model weights changed'
    print('Frozen model fingerprint unchanged: PASSED')
    print('\nRETAILROCKET METADATA INVENTORY')
    candidates=[]
    for f in (ROOT/'data').rglob('*'):
        if f.is_file() and any(s in f.name.lower() for s in ('item_propert','category_tree','retailrocket','category','metadata','.zip')):
            candidates.append(str(f));print(f'{f} | {f.stat().st_size/2**20:.2f} MiB')
    if not candidates: print('No category/property/archive file found under data/.')
    out=OLD_AUDITS/'retailrocket_frozen_retest_b09r.json'
    tmp=out.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(protocol_sha256=PROTOCOL_SHA,checkpoint=str(ckpath),checkpoint_sha256=old['checkpoint_sha256'],epoch=27,weights_unchanged=True,training_performed=False,rank_matches=rank_matches,reproduced=report,metadata_files=candidates),indent=2,allow_nan=False))
    os.replace(tmp,out)
    print('\nB09R COMPLETE | no training | original B08 files preserved')
    print('New audit:',out)
    return report
B09R_REPORT=b09r_retest()
