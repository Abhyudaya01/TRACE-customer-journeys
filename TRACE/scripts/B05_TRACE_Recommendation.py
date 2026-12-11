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


# 2. Scratch initialization on CPU, without changing the caller's RNG state.
# A model checkpoint from Criteo is deliberately not loaded.
with torch.random.fork_rng(devices=[]):
    torch.random.default_generator.manual_seed(SEED)
    rr_model = TRACERec(RR_CFG).cpu()
assert all(type(block) is OriginalRelationalBlock for block in rr_model.backbone.blocks)
assert len(rr_model.backbone.blocks) == 4 and len(rr_model.experts) == 4 and len(rr_model.gates) == 2
assert not any(k.startswith(('conv.', 'activity.', 'campaign.', 'backbone.camp.', 'backbone.cat.')) for k in rr_model.state_dict())
assert rr_model.backbone.item.weight.shape == (N_ITEM_TOKENS, RR_CFG['item_dim'])
assert torch.count_nonzero(rr_model.backbone.item.weight[:2]).item() == 0

# 3. Actual training-prefix forward checks. No held-out model inference.
# Use direct collator to avoid consuming the training DataLoader's RNG state.
# Include a short history for padding-invariance and examples of repeated items
# / engagement when present in the selected batch.
positions = RR_DATASETS['train'].positions[:64]
batch = rr_collate(positions)
x = batch['inputs']; y = batch['targets']
assert y['known_item'].all()
assert ((y['item'] >= 2) & (y['item'] < N_ITEM_TOKENS)).all()
rr_model.eval()
with torch.inference_mode():
    out = rr_model(x)
    b = len(positions)
    assert out['item_query'].shape == (b, RR_CFG['item_dim'])
    assert out['behavior_logits'].shape == (b, N_BEHAVIORS)
    assert out['gates'].shape == (b, 2, RR_CFG['experts'])
    assert all(torch.isfinite(t).all() for t in out.values())
    torch.testing.assert_close(out['gates'].sum(-1), torch.ones(b, 2))
    query = out['item_query']
    cand = torch.arange(2, min(N_ITEM_TOKENS, 258), dtype=torch.long)
    assert len(cand) > 0
    scores = rr_model.score_candidates(query, cand)
    row_scores = rr_model.score_candidates(query, cand[None].expand(b, -1))
    assert scores.shape == (b, len(cand)) and torch.isfinite(scores).all()
    torch.testing.assert_close(scores, row_scores, atol=2e-6, rtol=2e-5)
    target_scores = rr_model.score_targets(query, y['item'])
    assert target_scores.shape == (b,) and torch.isfinite(target_scores).all()
    torch.testing.assert_close(target_scores, (query * rr_model.backbone.item(y['item'])).sum(-1), atol=2e-6, rtol=2e-5)
    # Compare same prefix with and without right-padding (if available in batch).
    n = x['valid'].sum(1)
    short_idx = int(n.argmin())
    short_len = int(n[short_idx])
    assert short_len > 0
    if short_len < SEQ_LEN:
        a = {k: v[short_idx:short_idx + 1] for k, v in x.items()}
        c = {k: (v if k == 'stats' else v[:, :short_len]) for k, v in a.items()}
        p1, p2 = rr_model(a), rr_model(c)
        for k in p1:
            torch.testing.assert_close(p1[k], p2[k], atol=1e-5, rtol=1e-4)
        padding_status = 'PASSED'
    else:
        padding_status = 'NOT TESTED (no short history in selected batch)'
rr_model.train()

# 4. Parameter accounting. Tied item weights count only once.
RR_PARAM_COUNT = sum(p.numel() for p in rr_model.parameters())
RR_TRAINABLE_COUNT = sum(p.numel() for p in rr_model.parameters() if p.requires_grad)
RR_EMBED_PARAM_COUNT = rr_model.backbone.item.weight.numel()
RR_NON_ITEM_PARAM_COUNT = RR_PARAM_COUNT - RR_EMBED_PARAM_COUNT
print('\nARCHITECTURE')
print('Original RelationalBlock instances:', len(rr_model.backbone.blocks))
print('Hidden dimension:', RR_CFG['d'])
print('Attention heads:', RR_CFG['h'])
print('Experts / task gates:', len(rr_model.experts), '/', len(rr_model.gates))
print('Sequence length:', SEQ_LEN)
print('Item embedding dimension:', RR_CFG['item_dim'])
print('Behavior embedding dimension:', RR_CFG['behavior_dim'])
print('Candidate IDs:', f'2..{N_ITEM_TOKENS - 1:,}')
print('Input/output item embeddings: TIED')
print('\nPARAMETER ACCOUNTING')
print('Item embedding:', f'{RR_EMBED_PARAM_COUNT:,}')
print('All other parameters:', f'{RR_NON_ITEM_PARAM_COUNT:,}')
print('Total parameters:', f'{RR_PARAM_COUNT:,}')
print('Trainable parameters:', f'{RR_TRAINABLE_COUNT:,}')
print('FP32 parameter memory (MiB):', round(RR_PARAM_COUNT * 4 / 2**20, 2))
print('\nTRAINING-PREFIX FORWARD AUDIT')
for k, v in out.items():
    print(f'{k:20s} {str(tuple(v.shape)):18s} {v.dtype} | FINITE')
print('Shared candidate scores:', tuple(scores.shape), '| PASSED')
print('Per-row candidate score equivalence: PASSED')
print('Target score equivalence: PASSED')
print('Gate normalization: PASSED')
print('Right-padding invariance:', padding_status)

B05_AUDIT = dict(protocol_sha256=PROTOCOL_SHA, original_source_sha256=B05_SOURCE_SHA,
                 config=RR_CFG, parameter_count=RR_PARAM_COUNT,
                 trainable_parameter_count=RR_TRAINABLE_COUNT,
                 item_embedding_parameters=RR_EMBED_PARAM_COUNT,
                 other_parameters=RR_NON_ITEM_PARAM_COUNT,
                 original_relational_block=True, original_moe=True,
                 original_fusion=True, tied_item_embeddings=True,
                 initialization='scratch', oov_input='zero item vector; behavior/time retained',
                 padding_invariance=padding_status, forward_population='training only',
                 forward_examples=b, training_performed=False, test_inference=False,
                 ranking_objective='not yet selected', original_files_modified=False)
audit_path = Path('/content/drive/MyDrive/TRACE_BITRec/audits/retailrocket_architecture_audit.json')
audit_path.parent.mkdir(parents=True, exist_ok=True)
audit_path.write_text(json.dumps(B05_AUDIT, indent=2))
print('\n' + '=' * 75)
print('B05 COMPLETE')
print('=' * 75)
print('Model variable: rr_model (CPU)')
print('Original TRACE checkpoint loaded: NO')
print('Training performed: NONE')
print('Validation/test model inference: NONE')
print('Audit saved:', audit_path)
print('Elapsed seconds:', round(time.monotonic() - B05_START, 2))
