# B09D — Full TRACE recommendation architecture, Taobao.
# CPU-only scratch initialization and training-prefix inference checks.
# No Criteo checkpoint loaded, no gradient updates, no held-out inference.
import hashlib, json, os, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TB_SOURCE_SHA = '16ab887671da1d0f34188a647d56f8a6ca1bbc49c201da4acc2832446e68f405'

def b09d_load_original(path):
    path=Path(path)
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==TB_SOURCE_SHA, 'Original TRACE source fingerprint mismatch'
    ns={'__name__':'trace_verified_taobao_original'}
    exec(compile(raw,str(path),'exec'),ns)
    assert ns['STAT_DIM']==15
    return ns

# Classes are defined against the exact verified original source.
# Audit file is the B02 output already saved to Drive.
if __name__=='__main__':
    assert 'B09C_AUDIT' in globals(), 'Execute B09C first in this runtime'
    assert B09C_AUDIT['protocol_sha256']==TB_PROTOCOL_SHA==TB_EXPECTED_SHA
    assert (TB_SEQ_LEN,TB_STAT_DIM,TB_N_BEHAVIORS,TB_N_ITEM_TOKENS)==(50,18,4,4127404)
    tb_arch_audit=json.loads((TB_ROOT/'audits/trace_architecture_audit.json').read_text())
    TB_ORIGINAL_PATH=Path(tb_arch_audit['architecture_source'])
    tb_original=b09d_load_original(TB_ORIGINAL_PATH)
else:
    # Explicit test-only import path; not used in Colab execution.
    TB_ORIGINAL_PATH=Path(os.environ['TRACE_VERIFIED_SOURCE'])
    tb_original=b09d_load_original(TB_ORIGINAL_PATH)
TBOriginalBackbone=tb_original['Backbone']
TBOriginalTRACE=tb_original['TRACE']
TBOriginalRelationalBlock=tb_original['RelationalBlock']

class TBTRACERecBackbone(TBOriginalBackbone):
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
        # Original context encoder uses 15 Criteo features. Only its first
        # projection changes width; the rest of the encoder stays unchanged.
        self.context[0] = nn.Linear(cfg['stat_dim'], d)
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
        # means a historical favorite, cart or purchase instead of an advertising click.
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


class TBTRACERec(TBOriginalTRACE):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.backbone = TBTRACERecBackbone(cfg)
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



def b09d_forward_audit(model, x, y, cfg):
    model.eval()
    with torch.inference_mode():
        b=x['item'].shape[0]
        assert y['known_item'].all()
        assert ((y['item']>=2)&(y['item']<cfg['n_item_tokens'])).all()
        out=model(x)
        assert out['item_query'].shape==(b,cfg['item_dim'])
        assert out['behavior_logits'].shape==(b,cfg['n_behaviors'])
        assert out['gates'].shape==(b,2,cfg['experts'])
        assert all(torch.isfinite(v).all() for v in out.values())
        torch.testing.assert_close(out['gates'].sum(-1),torch.ones(b,2))
        q=out['item_query']; cand=torch.arange(2,min(cfg['n_item_tokens'],258))
        scores=model.score_candidates(q,cand)
        assert scores.shape==(b,len(cand)) and torch.isfinite(scores).all()
        torch.testing.assert_close(scores,model.score_candidates(q,cand[None].expand(b,-1)),atol=2e-6,rtol=2e-5)
        target=model.score_targets(q,y['item'])
        assert target.shape==(b,) and torch.isfinite(target).all()
        torch.testing.assert_close(target,(q*model.backbone.item(y['item'])).sum(-1),atol=2e-6,rtol=2e-5)
        n=x['valid'].sum(1); ix=int(n.argmin()); length=int(n[ix]); assert length>0
        assert length<x['valid'].shape[1], 'Include a short training prefix for padding audit'
        padded={k:v[ix:ix+1] for k,v in x.items()}
        trimmed={k:(v if k=='stats' else v[:,:length]) for k,v in padded.items()}
        p1,p2=model(padded),model(trimmed)
        for k,v in p1.items():
            torch.testing.assert_close(v,p2[k],atol=1e-5,rtol=1e-4)
        # Masked item/behavior/relation/age/gap values must not affect outputs
        # (normal collator always zeroes padding; only perturb item/behavior).
        perturbed={k:v.clone() for k,v in padded.items()}
        perturbed['item'][~padded['valid']]=2
        perturbed['behavior'][~padded['valid']]=1
        p3=model(perturbed)
        for k,v in p1.items():
            torch.testing.assert_close(v,p3[k],atol=1e-5,rtol=1e-4)
        # OOV item vectors are zero in the forward path but behavior/time remain.
        oov={k:v.clone() for k,v in padded.items()}; oov['item'][0,0]=1
        assert all(torch.isfinite(v).all() for v in model(oov).values())
    return {'forward_shapes':{k:list(v.shape) for k,v in out.items()},'finite':True,
            'candidate_scoring_equivalence':True,'target_scoring_equivalence':True,
            'gate_normalization':True,'right_padding_invariance':True,
            'masked_input_invariance':True,'oov_forward_finite':True,'examples':b}


def b09d_run():
    global TB_CFG,tb_model,B09D_AUDIT,TB_PARAM_COUNT,TB_TRAINABLE_COUNT,TB_EMBED_PARAM_COUNT,TB_NON_ITEM_PARAM_COUNT
    start=time.monotonic(); print('B09D — TAOBAO FULL TRACE ARCHITECTURE',flush=True)
    print('Original architecture SHA256: VERIFIED |',TB_SOURCE_SHA,flush=True)
    TB_CFG=dict(d=256,h=8,layers=4,dropout=.1,experts=4,relational=True,
                heterogeneous=True,summary=True,engagement=True,seq_len=TB_SEQ_LEN,
                item_dim=128,behavior_dim=16,n_item_tokens=TB_N_ITEM_TOKENS,
                n_behaviors=TB_N_BEHAVIORS,stat_dim=TB_STAT_DIM)
    # Release only a prior B09D model on explicit rerun, not any RetailRocket model.
    if 'tb_model' in globals():
        del tb_model
    print('Initializing scratch model on CPU (approximately 2 GiB FP32 parameters)...',flush=True)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(TB_SEED)
        tb_model=TBTRACERec(TB_CFG).cpu()
    assert all(type(block) is TBOriginalRelationalBlock for block in tb_model.backbone.blocks)
    assert len(tb_model.backbone.blocks)==4 and len(tb_model.experts)==4 and len(tb_model.gates)==2
    assert tb_model.backbone.context[0].in_features==18
    assert tb_model.backbone.item.weight.shape==(TB_N_ITEM_TOKENS,128)
    assert torch.count_nonzero(tb_model.backbone.item.weight[:2]).item()==0
    assert not any(k.startswith(('conv.','activity.','campaign.','backbone.camp.','backbone.cat.')) for k in tb_model.state_dict())
    TB_PARAM_COUNT=sum(p.numel() for p in tb_model.parameters())
    TB_TRAINABLE_COUNT=sum(p.numel() for p in tb_model.parameters() if p.requires_grad)
    TB_EMBED_PARAM_COUNT=tb_model.backbone.item.weight.numel()
    TB_NON_ITEM_PARAM_COUNT=TB_PARAM_COUNT-TB_EMBED_PARAM_COUNT
    assert TB_EMBED_PARAM_COUNT==528307712 and TB_TRAINABLE_COUNT==TB_PARAM_COUNT
    # First eligible prefixes from the training set include short histories;
    # add deterministic random training positions to exercise long histories.
    rng=np.random.default_rng(TB_SEED)
    ds=TB_DATASETS['train']; positions=np.concatenate([ds.positions[:32],ds.positions[rng.choice(len(ds),32,replace=False)]])
    batch=tb_collate(positions); b09c_audit_batch(batch,'train',TB_ARRAYS,TB_N_ITEMS)
    versions={k:p._version for k,p in tb_model.named_parameters()}
    result=b09d_forward_audit(tb_model,batch['inputs'],batch['targets'],TB_CFG)
    assert versions=={k:p._version for k,p in tb_model.named_parameters()},'Model changed during audit'
    tb_model.train()
    print('Original RelationalBlock instances:',len(tb_model.backbone.blocks))
    print('Hidden / heads / experts / gates:',256,8,4,2)
    print('Context features / sequence length:',18,50)
    print('Input/output item embeddings: TIED')
    print('Item embedding parameters:',f'{TB_EMBED_PARAM_COUNT:,}')
    print('Other parameters:',f'{TB_NON_ITEM_PARAM_COUNT:,}')
    print('Total parameters:',f'{TB_PARAM_COUNT:,}')
    print('Trainable parameters:',f'{TB_TRAINABLE_COUNT:,}')
    print('FP32 parameter GiB:',round(TB_PARAM_COUNT*4/2**30,4))
    print('Estimated FP32 parameter+gradient+Adam moments GiB:',round(TB_PARAM_COUNT*16/2**30,4),'(not peak GPU memory)')
    for k,v in result['forward_shapes'].items(): print(k,tuple(v),'| FINITE')
    for k,v in result.items():
        if isinstance(v,bool): print(k,': PASSED')
    B09D_AUDIT={'protocol_sha256':TB_PROTOCOL_SHA,'original_source_sha256':TB_SOURCE_SHA,
        'config':TB_CFG,'parameter_count':TB_PARAM_COUNT,'trainable_parameter_count':TB_TRAINABLE_COUNT,
        'item_embedding_parameters':TB_EMBED_PARAM_COUNT,'other_parameters':TB_NON_ITEM_PARAM_COUNT,
        'initialization':'scratch','seed':TB_SEED,'original_relational_blocks':True,'original_moe':True,
        'original_fusion':True,'context_projection':'18 features; downstream context encoder unchanged',
        'context_features':TB_STAT_NAMES,'tied_item_embeddings':True,'training_performed':False,
        'heldout_model_inference':False,'pretrained_checkpoint_loaded':False,'forward_population':'train only',
        'parameter_versions_unchanged':True,'forward_audit':result,'elapsed_seconds':time.monotonic()-start}
    out=TB_ROOT/'audits/taobao_architecture_audit.json'; out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_suffix('.tmp'); tmp.write_text(json.dumps(B09D_AUDIT,indent=2)); os.replace(tmp,out)
    print('B09D COMPLETE | audit:',out,flush=True)
    print('Model variable: tb_model (CPU); configuration: TB_CFG')
    print('No training, held-out model inference, or pretrained checkpoint loading.')
    print('Elapsed seconds:',round(time.monotonic()-start,2))

if __name__=='__main__': b09d_run()
