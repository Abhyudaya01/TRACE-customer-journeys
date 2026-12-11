"""A05 RetailRocket MBSR frozen component sensitivity. No training or test scoring.
Original B04 collator, B05 recommendation adapter, B07/B08 exact rank protocol.
Default fixed uniform validation subset of 16384; set A05_SAMPLE=0 for full validation.
"""
import ast, hashlib, json, time, gc, math, os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ORIG_SOURCE = 'import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\nHASH_BINS = 8192\nSTAT_DIM = 15\n\nclass RelationalBlock(nn.Module):\n    def __init__(self,d,h,p,relational=True,heterogeneous=True):\n        super().__init__(); assert d%h==0\n        self.h=h; self.dh=d//h; self.p=p; self.relational=relational; self.heterogeneous=heterogeneous\n        self.n1=nn.LayerNorm(d); self.n2=nn.LayerNorm(d)\n        self.qkv=nn.Linear(d,3*d); self.out=nn.Linear(d,d)\n        self.time=nn.Embedding(32,h); nn.init.zeros_(self.time.weight)\n        self.decay=nn.Parameter(torch.full((h,),-2.)); self.repeat=nn.Parameter(torch.zeros(h))\n        self.condition=nn.Linear(d,2*h); nn.init.zeros_(self.condition.weight); nn.init.zeros_(self.condition.bias)\n        self.up=nn.Linear(d,6*d); self.down=nn.Linear(3*d,d); self.drop=nn.Dropout(p)\n    def forward(self,x,valid,age,buckets,repeated,context):\n        B,L,D=x.shape\n        q,k,v=self.qkv(self.n1(x)).reshape(B,L,3,self.h,self.dh).permute(2,0,3,1,4).unbind(0)\n        if self.relational:\n            decay,repeat=self.condition(context).float().chunk(2,-1) if self.heterogeneous else (0.,0.)\n            decay=F.softplus(self.decay+decay); repeat=self.repeat+repeat\n            bias=self.time(buckets).permute(0,3,1,2)+repeat.reshape(-1,self.h,1,1)*repeated[:,None]\n            bias=bias-decay.reshape(-1,self.h,1,1)*torch.log1p(age)[:,None,None,:]\n            mask=bias.to(q.dtype).masked_fill(~valid[:,None,None,:],float("-inf"))\n        else: mask=valid[:,None,None,:]\n        z=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=self.p if self.training else 0.)\n        x=x+self.drop(self.out(z.transpose(1,2).reshape(B,L,D)))\n        a,b=self.up(self.n2(x)).chunk(2,-1)\n        return x+self.drop(self.down(a*F.silu(b)))\n\nclass Backbone(nn.Module):\n    def __init__(self,cfg):\n        super().__init__(); d=cfg[\'d\']; self.cfg=dict(cfg)\n        self.camp=nn.Embedding(677,64,padding_idx=0)\n        self.cat=nn.Embedding(9*(HASH_BINS+1),16); self.register_buffer(\'offsets\',torch.arange(9)*(HASH_BINS+1))\n        self.adapter=nn.Sequential(nn.Linear(64+9*16+4,d),nn.LayerNorm(d),nn.GELU(),nn.Linear(d,d))\n        self.rank=nn.Embedding(129,d); self.cls=nn.Parameter(torch.randn(1,1,d)*.02)\n        self.context=nn.Sequential(nn.Linear(STAT_DIM,d),nn.LayerNorm(d),nn.GELU(),nn.Linear(d,d))\n        self.blocks=nn.ModuleList([RelationalBlock(d,cfg[\'h\'],cfg[\'dropout\'],cfg[\'relational\'],cfg[\'heterogeneous\']) for _ in range(cfg[\'layers\'])])\n        self.engage=nn.Sequential(nn.Linear(2*d+1,d),nn.LayerNorm(d),nn.GELU())\n        self.sequence=nn.Sequential(nn.Linear(2*d,d),nn.LayerNorm(d),nn.GELU())\n        self.fusion=nn.Linear(3*d,3); self.norm=nn.LayerNorm(d); self.drop=nn.Dropout(cfg[\'dropout\'])\n    def forward(self,b):\n        c=b[\'campaign\']; age=b[\'age\']; valid=b[\'valid\']; B,L=c.shape\n        cat=self.cat(b[\'cats\']+self.offsets).flatten(-2)\n        num=torch.stack([b[\'click\'],torch.log1p(b[\'cost\']*1e6),torch.log1p(age),torch.log1p(b[\'gap\'])],-1)\n        rank=(valid.sum(1,keepdim=True)-torch.arange(L,device=c.device)[None,:]).clamp(0,128)\n        x=self.drop(self.adapter(torch.cat([self.camp(c),cat,num],-1))+self.rank(rank))\n        context=self.context(b[\'stats\']) if self.cfg[\'summary\'] else torch.zeros(B,x.shape[-1],device=x.device,dtype=x.dtype)\n        z=torch.cat([self.cls.expand(B,-1,-1).to(x.dtype),x],1)\n        cp=F.pad(b[\'campaign_relation_id\'],(1,0)); ap=F.pad(age,(1,0)); vp=F.pad(valid,(1,0),value=True)\n        delta=ap[:,:,None]-ap[:,None,:]\n        buckets=torch.log2(1+delta.abs()*60).floor().long().clamp(0,15)+16*(delta<0).long()\n        repeated=(cp[:,:,None]==cp[:,None,:])&(cp[:,:,None]>0)\n        for block in self.blocks: z=block(z,vp,ap,buckets,repeated,context)\n        tokens=z[:,1:]; exposure=(tokens*valid[:,:,None]).sum(1)/valid.sum(1,keepdim=True).clamp_min(1)\n        clicked=valid&(b[\'click\']>0); engaged=(tokens*clicked[:,:,None]).sum(1)/clicked.sum(1,keepdim=True).clamp_min(1)\n        eng=self.engage(torch.cat([exposure,engaged,torch.log1p(clicked.sum(1,keepdim=True).float())],1))\n        seq=self.sequence(torch.cat([z[:,0],exposure],1))\n        weights=self.fusion(torch.cat([seq,eng,context],1)).float()\n        if not self.cfg[\'engagement\']: weights[:,1]=float(\'-inf\')\n        if not self.cfg[\'summary\']: weights[:,2]=float(\'-inf\')\n        weights=weights.softmax(-1).to(seq.dtype)\n        return self.norm((torch.stack([seq,eng,context],1)*weights[:,:,None]).sum(1))\n\nclass TRACE(nn.Module):\n    def __init__(self,cfg):\n        super().__init__(); self.cfg=dict(cfg); d=cfg[\'d\']; n=cfg[\'experts\']\n        self.backbone=Backbone(cfg)\n        self.experts=nn.ModuleList([nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Dropout(cfg[\'dropout\']),nn.Linear(2*d,d)) for _ in range(n)])\n        self.gates=nn.ModuleList([nn.Linear(d,n) for _ in range(2)])\n        self.conv=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,1)); self.activity=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,1)); self.campaign=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,675))\n    def forward(self,b):\n        z=self.backbone(b); ex=torch.stack([e(z) for e in self.experts],1)\n        g=torch.stack([gate(z).float().softmax(-1) for gate in self.gates],1)\n        task=z[:,None]+torch.einsum(\'btn,bnd->btd\',g.to(ex.dtype),ex)\n        return self.conv(task[:,0]).squeeze(-1).float(),self.activity(task[:,1]).squeeze(-1).float(),self.campaign(task[:,1]).float(),g'
REC_SOURCE = 'class TRACERecBackbone(OriginalBackbone):\n    def __init__(self, cfg):\n        super().__init__(cfg)\n        d = cfg[\'d\']\n        # Replace only the advertising-specific input embedding/adapter.\n        del self.camp, self.cat, self.offsets\n        self.item = nn.Embedding(cfg[\'n_item_tokens\'], cfg[\'item_dim\'], padding_idx=0)\n        nn.init.normal_(self.item.weight, std=0.02)\n        with torch.no_grad():\n            # OOV has no positive training target; use a deterministic zero vector.\n            self.item.weight[:2].zero_()\n        self.behavior = nn.Embedding(cfg[\'n_behaviors\'] + 1, cfg[\'behavior_dim\'], padding_idx=0)\n        self.adapter = nn.Sequential(\n            nn.Linear(cfg[\'item_dim\'] + cfg[\'behavior_dim\'] + 3, d),\n            nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d))\n\n    def forward(self, b):\n        # History-only inputs, never the target item, behavior or timestamp.\n        c, age, valid = b[\'item\'], b[\'age\'], b[\'valid\']\n        B, L = c.shape\n        item = self.item(c) * (c >= 2).unsqueeze(-1)\n        behavior = self.behavior(b[\'behavior\'])\n        num = torch.stack([b[\'engagement\'], torch.log1p(age), torch.log1p(b[\'gap\'])], -1)\n        # Original positional-rank and context construction.\n        rank = (valid.sum(1, keepdim=True) - torch.arange(L, device=c.device)[None, :]).clamp(0, 128)\n        x = self.drop(self.adapter(torch.cat([item, behavior, num], -1)) + self.rank(rank))\n        context = self.context(b[\'stats\']) if self.cfg[\'summary\'] else torch.zeros(B, x.shape[-1], device=x.device, dtype=x.dtype)\n        z = torch.cat([self.cls.expand(B, -1, -1).to(x.dtype), x], 1)\n        # Original temporal buckets and repeated-interaction relations.\n        cp = F.pad(b[\'item_relation_id\'], (1, 0))\n        ap = F.pad(age, (1, 0))\n        vp = F.pad(valid, (1, 0), value=True)\n        delta = ap[:, :, None] - ap[:, None, :]\n        buckets = torch.log2(1 + delta.abs() * 60).floor().long().clamp(0, 15) + 16 * (delta < 0).long()\n        repeated = (cp[:, :, None] == cp[:, None, :]) & (cp[:, :, None] > 0)\n        for block in self.blocks:\n            z = block(z, vp, ap, buckets, repeated, context)\n        # Original pooling and three-way adaptive fusion. Engagement now\n        # means a historical cart or purchase instead of an advertising click.\n        tokens = z[:, 1:]\n        exposure = (tokens * valid[:, :, None]).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)\n        clicked = valid & (b[\'engagement\'] > 0)\n        engaged = (tokens * clicked[:, :, None]).sum(1) / clicked.sum(1, keepdim=True).clamp_min(1)\n        eng = self.engage(torch.cat([exposure, engaged, torch.log1p(clicked.sum(1, keepdim=True).float())], 1))\n        seq = self.sequence(torch.cat([z[:, 0], exposure], 1))\n        weights = self.fusion(torch.cat([seq, eng, context], 1)).float()\n        if not self.cfg[\'engagement\']:\n            weights[:, 1] = float(\'-inf\')\n        if not self.cfg[\'summary\']:\n            weights[:, 2] = float(\'-inf\')\n        weights = weights.softmax(-1).to(seq.dtype)\n        return self.norm((torch.stack([seq, eng, context], 1) * weights[:, :, None]).sum(1))\n\nclass TRACERec(OriginalTRACE):\n    def __init__(self, cfg):\n        super().__init__(cfg)\n        self.backbone = TRACERecBackbone(cfg)\n        # Retain original four expert networks and two task gates.\n        del self.conv, self.activity, self.campaign\n        d = cfg[\'d\']\n        self.item_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, cfg[\'item_dim\']))\n        self.behavior_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, cfg[\'n_behaviors\']))\n\n    def forward(self, b):\n        z = self.backbone(b)\n        ex = torch.stack([e(z) for e in self.experts], 1)\n        g = torch.stack([gate(z).float().softmax(-1) for gate in self.gates], 1)\n        task = z[:, None] + torch.einsum(\'btn,bnd->btd\', g.to(ex.dtype), ex)\n        # No full-catalog score matrix is materialized in forward().\n        return {\'item_query\': self.item_head(task[:, 0]),\n                \'behavior_logits\': self.behavior_head(task[:, 1]).float(),\n                \'gates\': g}\n\n    def score_candidates(self, query, item_ids):\n        """Shared candidates [C] -> [B,C], or per-row candidates [B,C] -> [B,C].\n        IDs must be known catalog IDs (2..N_ITEMS+1). No padding or OOV candidates.\n        Uses tied input embeddings; no independent giant classification matrix.\n        """\n        if item_ids.ndim not in (1, 2):\n            raise ValueError(\'candidate IDs must have shape [C] or [B,C]\')\n        if item_ids.dtype != torch.long:\n            raise TypeError(\'candidate IDs must be int64\')\n        if item_ids.ndim == 2 and item_ids.shape[0] != query.shape[0]:\n            raise ValueError(\'per-row candidate batch mismatch\')\n        # Bounds checks stay in caller/audits to avoid CUDA synchronization\n        # for every training step or scoring chunk.\n        w = self.backbone.item(item_ids)\n        if item_ids.ndim == 1:\n            return query @ w.transpose(0, 1)\n        return torch.bmm(w, query.unsqueeze(-1)).squeeze(-1)\n\n    def score_targets(self, query, target_ids):\n        return self.score_candidates(query, target_ids[:, None]).squeeze(1)'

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

SOURCE_SHA = '16ab887671da1d0f34188a647d56f8a6ca1bbc49c201da4acc2832446e68f405'
PROTOCOL_SHA_A05 = 'faf582aefcd512ed80eedf89bc68ae7374dd5c3b54a2edbbf9773dc5e759fa9c'
A05_VARIANTS = ['TRACE','w/o Temporal Distance','w/o Recency Decay','w/o Conditioned Decay','w/o Item Relations','w/o Heterogeneous Conditioning','w/o All Relational Biases','w/o Engagement Branch','w/o Context Summary','w/o Adaptive Fusion','w/o Adaptive Expert Routing']
A05_KEYS = ['hr@10','hr@50','ndcg@10','ndcg@50','mrr']

def a05_sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()

def a05_model(cfg,state,variant,device):
    assert hashlib.sha256(ORIG_SOURCE.encode()).hexdigest()==SOURCE_SHA
    src=ast.unparse(ast.parse(ORIG_SOURCE)); rec=ast.unparse(ast.parse(REC_SOURCE)); cfg=dict(cfg)
    def change(s,old,new):
        assert s.count(old)==1,(variant,old,s.count(old))
        return s.replace(old,new)
    if variant=='w/o Temporal Distance':
        src=change(src,'self.time(buckets).permute(0, 3, 1, 2)','torch.zeros_like(self.time(buckets).permute(0, 3, 1, 2))')
    elif variant=='w/o Recency Decay':
        src=change(src,'bias = bias - decay.reshape(-1, self.h, 1, 1) * torch.log1p(age)[:, None, None, :]','bias = bias')
    elif variant=='w/o Conditioned Decay':
        src=change(src,'decay = F.softplus(self.decay + decay)','decay = F.softplus(self.decay)')
    elif variant=='w/o Item Relations':
        src=change(src,'* repeated[:, None]','* torch.zeros_like(repeated[:, None])')
    elif variant=='w/o Heterogeneous Conditioning': cfg['heterogeneous']=False
    elif variant=='w/o All Relational Biases': cfg['relational']=False
    elif variant=='w/o Engagement Branch': cfg['engagement']=False
    elif variant=='w/o Context Summary': cfg['summary']=False
    elif variant=='w/o Adaptive Fusion':
        rec=change(rec,'weights = self.fusion(torch.cat([seq, eng, context], 1)).float()','weights = torch.zeros_like(self.fusion(torch.cat([seq, eng, context], 1)).float())')
    elif variant=='w/o Adaptive Expert Routing':
        rec=change(rec,'gate(z).float().softmax(-1)','torch.zeros_like(gate(z).float()).softmax(-1)')
    elif variant!='TRACE': raise ValueError(variant)
    ns={}; exec(compile(src,'original_TRACE','exec'),ns)
    ns.update(OriginalBackbone=ns['Backbone'],OriginalTRACE=ns['TRACE'])
    exec(compile(rec,'B05_TRACERec','exec'),ns)
    with torch.random.fork_rng(devices=[]): model=ns['TRACERec'](cfg)
    if state is not None: model.load_state_dict(state,strict=True)
    return model.to(device).eval().requires_grad_(False)

def a05_load(root):
    cache=root/'caches/retailrocket_v1'; protocol_path=cache/'protocol.json'
    assert a05_sha(protocol_path)==PROTOCOL_SHA_A05
    p=json.loads(protocol_path.read_text()); a={}
    local=Path('/content/TRACE_BITRec/caches/retailrocket_v1')
    # Prefer a verified local cache; only read arrays needed for validation.
    for name in ('history_stop','user_start','item','behavior','relation_id','timestamp','val_positions','event_role','uid'):
        spec=p['arrays'][name]; path=local/f'{name}.npy'
        if not path.is_file() or a05_sha(path)!=spec['sha256']:
            path=cache/f'{name}.npy'; assert a05_sha(path)==spec['sha256'],name
        arr=np.load(path,mmap_mode='r',allow_pickle=False)
        assert list(arr.shape)==spec['shape'] and str(arr.dtype)==spec['dtype']; a[name]=arr
    assert p['n_training_items']==223456 and p['sequence_length']==25
    val=np.asarray(a['val_positions'],dtype=np.int64)
    assert len(val)==200191 and np.unique(val).size==len(val)
    assert np.all(a['event_role'][val]==1) and np.all(a['history_stop'][val]>a['user_start'][val])
    assert np.array_equal(val,np.flatnonzero((a['event_role']==1)&(a['history_stop']>a['user_start'])))
    audit=json.loads((root/'audits/retailrocket_training_audit.json').read_text())
    ev=json.loads((root/'audits/retailrocket_b08_v1/evaluation.json').read_text())
    path=root/'checkpoints/retailrocket_trace_b07_v1/best_epoch_027.pt'
    sha=a05_sha(path); assert sha==ev['checkpoint_sha256']
    ck=torch.load(path,map_location='cpu',weights_only=True)
    manifest=json.loads((path.parent/'run_config.json').read_text()); assert ck['meta']==manifest
    assert audit['best_epoch']==ck['epoch']==ev['epoch']==27 and manifest['protocol_sha256']==ev['protocol_sha256']==PROTOCOL_SHA_A05
    assert manifest['original_source_sha256']==SOURCE_SHA
    cfg=manifest['model_config']; assert cfg==dict(d=256,h=8,layers=4,dropout=0.1,experts=4,relational=True,heterogeneous=True,summary=True,engagement=True,seq_len=25,item_dim=128,behavior_dim=16,n_item_tokens=223458,n_behaviors=3,stat_dim=15)
    with np.load(root/'audits/retailrocket_b08_v1/val_ranks.npz',allow_pickle=False) as z:
        assert np.array_equal(z['position'],val)
        ref=z['rank_trace'].copy()
    assert len(ref)==len(val)
    expected=ck['validation']['all']; got=a05_metrics(ref)
    assert all(abs(got[k]-expected[k])<1e-5 for k in A05_KEYS)
    return a,val,ref,cfg,ck['model'],sha

def a05_metrics(r):
    if not len(r): return dict(n=0,known=0,unknown=0,**{k:None for k in A05_KEYS})
    m=RRRankTotals();m.add(r);return m.result()

@torch.inference_mode()
def a05_eval(model,a,pos,device,batch):
    collate=RRCollator(a,25); ranks=[]; beh=[]; repeats=[]; correct=[]; lengths=[]
    w=model.backbone.item.weight[2:].detach(); assert w.dtype==torch.float32
    start=time.perf_counter()
    for lo in range(0,len(pos),batch):
        p=pos[lo:lo+batch]; b=collate(p); x=b['inputs']; y=b['targets']
        repeat=((x['item_relation_id'].numpy()==a['relation_id'][p,None])&x['valid'].numpy()).any(1)
        # Verify no target/future timestamps or cross-user events in history.
        stop=a['history_stop'][p].astype(np.int64); n=x['valid'].sum(1).numpy(); ix=stop[:,None]-n[:,None]+np.arange(25)[None,:]; idx=ix[x['valid'].numpy()]
        assert np.all(a['uid'][idx]==np.repeat(a['uid'][p],n)) and np.all(a['timestamp'][idx]<np.repeat(a['timestamp'][p],n)) and np.all(a['event_role'][idx]==0)
        x={k:v.to(device) for k,v in x.items()}; t=y['item'].to(device); known=y['known_item'].to(device)
        out=model(x); scores=out['item_query'].float()@w.T
        assert torch.isfinite(scores).all().item()
        rank=rr_exact_ranks_from_scores(scores,t,known,chunk=16384)
        if lo==0:
            m=min(4,len(p)); order=torch.argsort(scores[:m],dim=1,descending=True,stable=True)
            check=(((order+2)==t[:m,None])*torch.arange(1,w.shape[0]+1,device=device)[None,:]).sum(1)
            assert torch.equal(rank[:m],check)
        ranks.append(rank.cpu().numpy());beh.append(y['behavior'].numpy());repeats.append(repeat);lengths.append(n)
        correct.append((out['behavior_logits'].argmax(-1).cpu()==y['behavior']).numpy())
        del scores,out,rank,x,t,known
    if device.type=='cuda':torch.cuda.synchronize(device)
    return dict(rank=np.concatenate(ranks),behavior=np.concatenate(beh),repeat=np.concatenate(repeats),correct=np.concatenate(correct),history_length=np.concatenate(lengths)),time.perf_counter()-start

def a05_groups(z):
    b=z['behavior']; r=z['repeat']; k=z['rank']>0
    return {'all':np.ones(len(b),bool),'purchase':b==2,'repeat':r,'novel':~r,'known_novel':k&~r,'purchase_novel':(b==2)&~r,'view':b==0,'cart':b==1,'history_1':z['history_length']==1,'history_2plus':z['history_length']>=2}

def a05_run():
    root=Path(globals().get('A05_ROOT','/content/drive/MyDrive/TRACE_BITRec'))
    device=torch.device(globals().get('A05_DEVICE','cpu')); batch=int(globals().get('A05_BATCH',128)); sample=int(globals().get('A05_SAMPLE',16384)); seed=20261210
    profile=bool(globals().get('A05_PROFILE_ONLY',True)); assert batch>0 and sample>=0
    if device.type=='cpu': torch.set_num_threads(min(8,os.cpu_count() or 1))
    torch.set_float32_matmul_precision('highest')
    a,val,ref,cfg,state,sha=a05_load(root)
    ix=np.arange(len(val)) if sample==0 or sample>=len(val) else np.sort(np.random.default_rng(seed).choice(len(val),sample,replace=False))
    pos=val[ix]; ref=ref[ix]
    print('RetailRocket validation only | device:',device,'| catalog:',cfg['n_item_tokens']-2,'| targets:',len(pos),'| checkpoint:',sha,flush=True)
    print('Known:',int((a['item'][pos]>=2).sum()),'| purchases:',int((a['behavior'][pos]==3).sum()),'| reference metrics:',a05_metrics(ref),flush=True)
    if profile:
        m=a05_model(cfg,state,'TRACE',device); n=min(1024,len(pos)); z,seconds=a05_eval(m,a,pos[:n],device,batch)
        a05_check_reference(z['rank'],ref[:n]); print('PROFILE:',round(n/seconds,2),'targets/s | estimated all variants minutes:',round(len(pos)*len(A05_VARIANTS)*seconds/n/60,1),flush=True)
        return {'profile_targets':n,'seconds':seconds,'planned_targets':len(pos)}
    out=root/'audits/retailrocket_component_sensitivity'/time.strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True,exist_ok=False)
    np.save(out/'validation_positions.npy',pos,allow_pickle=False)
    meta=dict(checkpoint_sha256=sha,protocol_sha256=PROTOCOL_SHA_A05,original_source_sha256=SOURCE_SHA,seed=seed,sample=len(pos),population=len(val),device=str(device),batch=batch,variants=A05_VARIANTS,model_config=cfg,training=False,test_inference=False,ranking='all training items FP32; OOV miss; ascending item ID ties; repeats retained')
    (out/'protocol.json').write_text(json.dumps(meta,indent=2)); rows=[]; base={}
    for i,v in enumerate(A05_VARIANTS):
        model=a05_model(cfg,state,v,device); z,seconds=a05_eval(model,a,pos,device,batch)
        if i==0: a05_check_reference(z['rank'],ref)
        for group,mask in a05_groups(z).items():
            met=a05_metrics(z['rank'][mask]); row=dict(variant=v,group=group,seconds=seconds,**met,behavior_accuracy=float(z['correct'][mask].mean()) if mask.any() else None)
            if i==0: base[group]=met
            for k in A05_KEYS:row['delta_'+k]=met[k]-base[group][k] if met[k] is not None else None
            rows.append(row)
        np.savez_compressed(out/f'variant_{i:02d}_ranks.npz',**z)
        df=pd.DataFrame(rows);df.to_csv(out/'all_groups.csv',index=False);df[df.group=='all'].to_csv(out/'summary.csv',index=False)
        print({k:rows[-len(a05_groups(z))][k] for k in ('variant','n','seconds',*A05_KEYS,'behavior_accuracy')},flush=True)
        del model,z;gc.collect()
    assert a05_sha(root/'checkpoints/retailrocket_trace_b07_v1/best_epoch_027.pt')==sha
    (out/'COMPLETE').write_text('No training or test inference. Checkpoint SHA unchanged.\n')
    print('COMPLETE:',out); print(df[df.group=='all'].to_string(index=False));return df

def a05_check_reference(got,ref):
    assert len(got)==len(ref) and np.array_equal(got==0,ref==0)
    g=a05_metrics(got);r=a05_metrics(ref);diff={k:g[k]-r[k] for k in A05_KEYS}
    agreement=float(np.mean(got==ref)); print('B08 reference rank agreement:',agreement,'metric deltas:',diff,flush=True)
    # CPU vs GPU FP32 may differ at near ties. Require near-identical ranks and metrics.
    assert agreement>=0.98 and max(abs(x) for x in diff.values())<=0.002,'Reference mismatch: investigate before interpreting variants'

if globals().get('A05_AUTORUN',True): A05_RESULTS=a05_run()
