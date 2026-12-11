"""A09-A11: controlled Criteo forecasting experiments.
Original TRACE source embedded from 03_TRACE_Model.ipynb, cells 2/4/5/7 (zero-based).
The original data builders are executed only by setup(); no original training cells execute.
Run --help for CLI. No held-out test inference or model selection on test.
"""
import argparse, copy, gc, hashlib, json, math, os, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

SOURCE_NB_SHA = "2ac974aee26f156516046cae3d432f96c2dd555e12659ea7a4d5673a38f1983b"
WINDOW=43200
STRIDE=2**22
HASH_BINS=8192
CATS=[f"cat{i}" for i in range(1,10)]
STAT_DIM=15
DEVICE=torch.device("cpu")

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

CACHE_SOURCE='# 2 — Build/reuse full event store (16.47M impressions)\n# File fingerprints guard against accidental reuse after input changes.\ndef fingerprint(p):\n    s=p.stat(); return [str(p), s.st_size, s.st_mtime_ns]\n\nvocab_path = DATA / "campaign_vocab.parquet"\nvocab = pd.read_parquet(vocab_path)\nassert sorted(vocab.campaign_idx.tolist()) == list(range(675))\nlookup = dict(zip(vocab.campaign, vocab.campaign_idx))\nevent_signature = {"version": 2, "raw": fingerprint(RAW), "vocab": fingerprint(vocab_path),\n                   "hash_bins": HASH_BINS, "stride": STRIDE, "n": META["n_impressions"]}\nevent_marker = CACHE / "events_done.json"\nfields = {"key": np.int64, "ts": np.int32, "campaign": np.int16,\n          "click": np.uint8, "cost": np.float32, "cats": np.uint16}\n\ndef valid_marker(path, signature, files):\n    try: return json.loads(path.read_text()) == signature and all(p.exists() for p in files)\n    except (OSError, ValueError): return False\n\ndef atomic_json(path, value):\n    tmp=path.with_suffix(path.suffix+".tmp"); tmp.write_text(json.dumps(value, indent=2)); tmp.replace(path)\n\nevent_files = [CACHE / f"event_{k}.npy" for k in fields]\nif not valid_marker(event_marker, event_signature, event_files):\n    event_marker.unlink(missing_ok=True)\n    N = META["n_impressions"]\n    raw = {k: np.empty((N,9) if k=="cats" else N, dtype=d) for k,d in fields.items()}\n    offset=0; started=time.monotonic()\n    for frame in pd.read_csv(RAW, sep="\\t", header=0,\n                            usecols=["uid","timestamp","campaign","click","cost"]+CATS,\n                            chunksize=500_000):\n        m=len(frame); sl=slice(offset,offset+m)\n        uid=frame.uid.to_numpy(np.int64); ts=frame.timestamp.to_numpy(np.int64)\n        assert (uid>=0).all() and (uid < np.iinfo(np.int64).max//STRIDE-1).all()\n        assert ((ts>=0)&(ts<STRIDE)).all()\n        idx=frame.campaign.map(lookup); assert idx.notna().all()\n        clicks=frame.click.to_numpy(); assert np.isin(clicks,[0,1]).all()\n        costs=frame.cost.to_numpy(np.float32); assert np.isfinite(costs).all() and (costs>=0).all()\n        raw["key"][sl]=uid*STRIDE+ts\n        raw["ts"][sl]=ts; raw["campaign"][sl]=idx.to_numpy(np.int16)+1\n        raw["click"][sl]=clicks; raw["cost"][sl]=costs\n        for j,col in enumerate(CATS):\n            x=pd.to_numeric(frame[col], errors="raise").fillna(-1).to_numpy(np.int64)\n            raw["cats"][sl,j]=np.where(x<0,0,x%HASH_BINS+1).astype(np.uint16)\n        offset+=m\n        if offset%2_000_000==0: print(f"Read {offset:,}/{N:,}", flush=True)\n    assert offset==N\n    order=np.argsort(raw["key"], kind="stable")\n    for k in fields:\n        np.save(CACHE/f"event_{k}.npy", raw[k][order], allow_pickle=False)\n    del raw, order, frame\n    atomic_json(event_marker,event_signature)\n    print(f"Event cache built in {time.monotonic()-started:.1f}s")\nE = {k:np.load(CACHE/f"event_{k}.npy", mmap_mode="r") for k in fields}\nassert len(E["key"])==META["n_impressions"]\n# Global prefix sums; subtract at user-specific start to avoid cross-user leakage.\nPCLICK=np.empty(len(E["key"])+1,dtype=np.int64); PCLICK[0]=0\nnp.cumsum(E["click"], dtype=np.int64, out=PCLICK[1:])\nPCOST=np.empty(len(E["key"])+1,dtype=np.float64); PCOST[0]=0\nnp.cumsum(E["cost"], dtype=np.float64, out=PCOST[1:])\nprint("Event store ready:", len(E["key"]), "events")\n\n# 3 — Full data cache (train/val only)\nPOS_DTYPE=np.dtype([("start","<i4"),("stop","<i4"),("next_stop","<i4"),("cutoff","<i4"),("y","u1"),("nc","<i2")])\nposition_files=sorted((DATA/"positions").glob("*.parquet"))\nassert len(position_files)==META["n_shards"]\nP={}\ndef build_positions(split):\n    path=CACHE/f"unified_positions_{split}.npy"; marker=path.with_suffix(".json")\n    sig={"version":3,"events":event_signature,"split":split,"sources":[fingerprint(p) for p in position_files]}\n    expected=META["splits"]["time_split"][split]\n    if not valid_marker(marker,sig,[path]):\n        marker.unlink(missing_ok=True)\n        out=np.lib.format.open_memmap(path,mode="w+",dtype=POS_DTYPE,shape=(expected["n_positions"],))\n        off=pos=active=empty=0\n        lo,hi=META["splits"]["boundaries"][f"{split}_label_windows"]\n        for fi,file in enumerate(position_files,1):\n            for batch in pq.ParquetFile(file).iter_batches(batch_size=500_000,columns=["uid","window","label_window","y_conversion","n_next_campaigns","time_split"]):\n                f=batch.to_pandas(); f=f.loc[f.time_split==split]\n                if f.empty: continue\n                uid=f.uid.to_numpy(np.int64); w=f.label_window.to_numpy(np.int64)\n                assert np.array_equal(w,f.window.to_numpy(np.int64)+1) and ((w>=lo)&(w<=hi)).all()\n                cutoff=w*WINDOW; base=uid*STRIDE\n                a=np.searchsorted(E["key"],base); b=np.searchsorted(E["key"],base+cutoff); c=np.searchsorted(E["key"],base+cutoff+WINDOW)\n                assert (a<len(E["key"])).all() and np.array_equal(E["key"][a]//STRIDE,uid)\n                y=f.y_conversion.to_numpy(); nc=f.n_next_campaigns.to_numpy()\n                assert (a<=b).all() and (b<=c).all() and np.array_equal(c>b,nc>0) and np.isin(y,[0,1]).all()\n                m=len(f); out[off:off+m]=(0,0,0,0,0,0)\n                for k,v in zip(POS_DTYPE.names,[a,b,c,cutoff,y,nc]): out[k][off:off+m]=v\n                off+=m; pos+=int(y.sum()); active+=int((nc>0).sum()); empty+=int((a==b).sum())\n            if fi%8==0: print(split,fi,"/64 shards",f"{off:,}",flush=True)\n        assert off==expected["n_positions"] and pos==expected["n_positive"]\n        out.flush(); del out; atomic_json(marker,sig)\n        print(split,"positive",pos,"active",active,"empty histories",empty)\n    P[split]=np.load(path,mmap_mode="r")\n    assert len(P[split])==expected["n_positions"]\nfor split in ("train","val"): build_positions(split)\nprint("Full train/validation cache ready", {s:len(p) for s,p in P.items()})\n\n\n'

# 4 — Vectorized history and future-target batches
STAT_DIM=15


def tensorize(d):
    return {k:torch.from_numpy(np.ascontiguousarray(v)).to(DEVICE) for k,v in d.items()}

def history(a,b,cutoff,base,seq_len,use_click,use_cost):
    count=b-a; length=np.minimum(count,seq_len); L=max(1,int(length.max()))
    j=np.arange(L)[None,:]; valid=j<length[:,None]
    idx=np.where(valid,(b-length)[:,None]+j,0)
    age=np.where(valid,(cutoff[:,None]-E["ts"][idx])/3600,0).astype(np.float32)
    assert (age[valid]>0).all()
    click=np.where(valid,E["click"][idx],0).astype(np.float32)
    cost=np.where(valid,E["cost"][idx],0).astype(np.float32)
    camp=np.where(valid,E["campaign"][idx],0).astype(np.int64)
    cats=np.where(valid[:,:,None],E["cats"][idx],0).astype(np.int64)
    gap=np.zeros_like(age); gap[:,1:]=np.maximum(age[:,:-1]-age[:,1:],0)*valid[:,1:]
    first=np.clip(a,0,len(E["ts"])-1); last=np.clip(b-1,0,len(E["ts"])-1)
    last_age=np.where(count>0,(cutoff-E["ts"][last])/3600,0); first_age=np.where(count>0,(cutoff-E["ts"][first])/3600,0)
    starts=[np.clip(np.searchsorted(E["key"],base+np.maximum(0,cutoff-h*3600)),a,b) for h in (12,48,168)]
    recent=[b-q for q in starts]
    allclick=PCLICK[b]-PCLICK[a]; click48=PCLICK[b]-PCLICK[starts[1]]
    allcost=np.maximum(0,PCOST[b]-PCOST[a]); cost48=np.maximum(0,PCOST[b]-PCOST[starts[1]])
    if not use_click: click.fill(0); allclick.fill(0); click48.fill(0)
    if not use_cost: cost.fill(0); allcost.fill(0); cost48.fill(0)
    phase=2*np.pi*(cutoff%86400)/86400
    stats=np.stack([np.log1p(count),np.log1p(last_age),np.log1p(first_age),*[np.log1p(x) for x in recent],np.log1p(allclick),np.log1p(click48),np.log1p(allcost*1e6),np.log1p(cost48*1e6),(count==0).astype(np.float32),np.sin(phase),np.cos(phase),allclick/np.maximum(count,1),np.log1p(cutoff/86400)],axis=1).astype(np.float32)
    return tensorize(dict(campaign=camp,cats=cats,age=age,gap=gap,click=click,cost=cost,valid=valid,stats=stats))

def get_batch(split,ids,cfg,targets=True):
    p=P[split][ids]; a=p["start"].astype(np.int64); b=p["stop"].astype(np.int64); cutoff=p["cutoff"].astype(np.int64)
    base=(E["key"][a]//STRIDE)*STRIDE
    x=history(a,b,cutoff,base,cfg["seq_len"],cfg["use_click"],cfg["use_cost"])
    if not targets: return x
    # Only active rows need campaign labels; expand ragged future interval exactly, no cap.
    lengths=p["next_stop"].astype(np.int64)-b
    rows=np.flatnonzero(lengths); lens=lengths[rows]; yy=np.zeros((len(rows),675),np.float32)
    if len(rows):
        rr=np.repeat(np.arange(len(rows)),lens)
        within=np.arange(int(lens.sum()))-np.repeat(np.cumsum(lens)-lens,lens)
        cc=E["campaign"][np.repeat(b[rows],lens)+within].astype(np.int64)-1
        yy[rr,cc]=1
        assert np.array_equal(yy.sum(1),p["nc"][rows]),"Campaign target mismatch"
    return x,tensorize(dict(y=p["y"].astype(np.float32),active=(lengths>0).astype(np.float32),rows=rows.astype(np.int64),campaign=yy))

def future_batch(ids,h,cfg):
    p=P["train"][ids]; a=p["stop"].astype(np.int64); cutoff=p["cutoff"].astype(np.int64)+h*WINDOW
    assert (cutoff<=TRAIN_END).all(),"JEPA future crosses training boundary"
    base=(E["key"][p["start"]]//STRIDE)*STRIDE; b=np.searchsorted(E["key"],base+cutoff)
    return history(a,b,cutoff,base,cfg["seq_len"],cfg["use_click"],cfg["use_cost"]),torch.from_numpy(b>a).to(DEVICE)

def subset(split,n,seed):
    total=len(P[split]); rng=np.random.default_rng(seed)
    return np.arange(total,dtype=np.int32) if n is None or n>=total else rng.choice(total,size=n,replace=False).astype(np.int32)
def make_groups(split, ids, seq_len):
    # Chunking avoids copying all position records at once.
    buckets=[[] for _ in range(6)]
    for k in range(0,len(ids),1_000_000):
        sub=ids[k:k+1_000_000]; p=P[split][sub]
        size=np.minimum(p["stop"]-p["start"],seq_len)
        g=np.searchsorted(np.array([4,8,16,32,64,128]),size,side="left")
        for j in range(6):
            if np.any(g==j): buckets[j].append(sub[g==j])
    return [np.concatenate(x) for x in buckets if x]

def iter_ids(groups, batch_size, rng=None):
    # Randomize within lengths, and interleave length buckets during training.
    # No balancing / no dropped examples. Validation deterministic.
    chunks=[]
    for g in groups:
        a=rng.permutation(g) if rng is not None else g
        chunks.extend(a[i:i+batch_size] for i in range(0,len(a),batch_size))
    order=rng.permutation(len(chunks)) if rng is not None else range(len(chunks))
    for i in order: yield chunks[i]



# 5 — Architecture
class RelationalBlock(nn.Module):
    def __init__(self,d,h,p,relational=True,heterogeneous=True):
        super().__init__(); assert d%h==0
        self.h=h; self.dh=d//h; self.p=p; self.relational=relational; self.heterogeneous=heterogeneous
        self.n1=nn.LayerNorm(d); self.n2=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d); self.out=nn.Linear(d,d)
        self.time=nn.Embedding(32,h); nn.init.zeros_(self.time.weight)
        self.decay=nn.Parameter(torch.full((h,),-2.)); self.repeat=nn.Parameter(torch.zeros(h))
        self.condition=nn.Linear(d,2*h); nn.init.zeros_(self.condition.weight); nn.init.zeros_(self.condition.bias)
        self.up=nn.Linear(d,6*d); self.down=nn.Linear(3*d,d); self.drop=nn.Dropout(p)
    def forward(self,x,valid,age,buckets,repeated,context):
        B,L,D=x.shape
        q,k,v=self.qkv(self.n1(x)).reshape(B,L,3,self.h,self.dh).permute(2,0,3,1,4).unbind(0)
        if self.relational:
            decay,repeat=self.condition(context).float().chunk(2,-1) if self.heterogeneous else (0.,0.)
            decay=F.softplus(self.decay+decay); repeat=self.repeat+repeat
            bias=self.time(buckets).permute(0,3,1,2)+repeat.reshape(-1,self.h,1,1)*repeated[:,None]
            bias=bias-decay.reshape(-1,self.h,1,1)*torch.log1p(age)[:,None,None,:]
            mask=bias.to(q.dtype).masked_fill(~valid[:,None,None,:],float("-inf"))
        else: mask=valid[:,None,None,:]
        z=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=self.p if self.training else 0.)
        x=x+self.drop(self.out(z.transpose(1,2).reshape(B,L,D)))
        a,b=self.up(self.n2(x)).chunk(2,-1)
        return x+self.drop(self.down(a*F.silu(b)))

class Backbone(nn.Module):
    def __init__(self,cfg):
        super().__init__(); d=cfg['d']; self.cfg=dict(cfg)
        self.camp=nn.Embedding(676,64,padding_idx=0)
        self.cat=nn.Embedding(9*(HASH_BINS+1),16); self.register_buffer('offsets',torch.arange(9)*(HASH_BINS+1))
        self.adapter=nn.Sequential(nn.Linear(64+9*16+4,d),nn.LayerNorm(d),nn.GELU(),nn.Linear(d,d))
        self.rank=nn.Embedding(129,d); self.cls=nn.Parameter(torch.randn(1,1,d)*.02)
        self.context=nn.Sequential(nn.Linear(STAT_DIM,d),nn.LayerNorm(d),nn.GELU(),nn.Linear(d,d))
        self.blocks=nn.ModuleList([RelationalBlock(d,cfg['h'],cfg['dropout'],cfg['relational'],cfg['heterogeneous']) for _ in range(cfg['layers'])])
        self.engage=nn.Sequential(nn.Linear(2*d+1,d),nn.LayerNorm(d),nn.GELU())
        self.sequence=nn.Sequential(nn.Linear(2*d,d),nn.LayerNorm(d),nn.GELU())
        self.fusion=nn.Linear(3*d,3); self.norm=nn.LayerNorm(d); self.drop=nn.Dropout(cfg['dropout'])
    def forward(self,b):
        c=b['campaign']; age=b['age']; valid=b['valid']; B,L=c.shape
        cat=self.cat(b['cats']+self.offsets).flatten(-2)
        num=torch.stack([b['click'],torch.log1p(b['cost']*1e6),torch.log1p(age),torch.log1p(b['gap'])],-1)
        rank=(valid.sum(1,keepdim=True)-torch.arange(L,device=c.device)[None,:]).clamp(0,128)
        x=self.drop(self.adapter(torch.cat([self.camp(c),cat,num],-1))+self.rank(rank))
        context=self.context(b['stats']) if self.cfg['summary'] else torch.zeros(B,x.shape[-1],device=x.device,dtype=x.dtype)
        z=torch.cat([self.cls.expand(B,-1,-1).to(x.dtype),x],1)
        cp=F.pad(c,(1,0)); ap=F.pad(age,(1,0)); vp=F.pad(valid,(1,0),value=True)
        delta=ap[:,:,None]-ap[:,None,:]
        buckets=torch.log2(1+delta.abs()*60).floor().long().clamp(0,15)+16*(delta<0).long()
        repeated=(cp[:,:,None]==cp[:,None,:])&(cp[:,:,None]>0)
        for block in self.blocks: z=block(z,vp,ap,buckets,repeated,context)
        tokens=z[:,1:]; exposure=(tokens*valid[:,:,None]).sum(1)/valid.sum(1,keepdim=True).clamp_min(1)
        clicked=valid&(b['click']>0); engaged=(tokens*clicked[:,:,None]).sum(1)/clicked.sum(1,keepdim=True).clamp_min(1)
        eng=self.engage(torch.cat([exposure,engaged,torch.log1p(clicked.sum(1,keepdim=True).float())],1))
        seq=self.sequence(torch.cat([z[:,0],exposure],1))
        weights=self.fusion(torch.cat([seq,eng,context],1)).float()
        if not self.cfg['engagement']: weights[:,1]=float('-inf')
        if not self.cfg['summary']: weights[:,2]=float('-inf')
        weights=weights.softmax(-1).to(seq.dtype)
        return self.norm((torch.stack([seq,eng,context],1)*weights[:,:,None]).sum(1))

class TRACE(nn.Module):
    def __init__(self,cfg):
        super().__init__(); self.cfg=dict(cfg); d=cfg['d']; n=cfg['experts']
        self.backbone=Backbone(cfg)
        self.experts=nn.ModuleList([nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Dropout(cfg['dropout']),nn.Linear(2*d,d)) for _ in range(n)])
        self.gates=nn.ModuleList([nn.Linear(d,n) for _ in range(2)])
        self.conv=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,1)); self.activity=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,1)); self.campaign=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,675))
    def forward(self,b):
        z=self.backbone(b); ex=torch.stack([e(z) for e in self.experts],1)
        g=torch.stack([gate(z).float().softmax(-1) for gate in self.gates],1)
        task=z[:,None]+torch.einsum('btn,bnd->btd',g.to(ex.dtype),ex)
        return self.conv(task[:,0]).squeeze(-1).float(),self.activity(task[:,1]).squeeze(-1).float(),self.campaign(task[:,1]).float(),g

class PredictivePretraining(nn.Module):
    def __init__(self,backbone):
        super().__init__(); d=backbone.cfg['d']; self.student=backbone
        self.teacher=copy.deepcopy(backbone).requires_grad_(False); self.teacher.eval()
        self.horizon=nn.Embedding(3,d); self.predict=nn.Sequential(nn.Linear(2*d,2*d),nn.GELU(),nn.Linear(2*d,d)); self.activity=nn.Linear(2*d,1)
    def forward(self,x,future,active,h):
        z=self.student(x).float(); hh=self.horizon.weight[{1:0,2:1,4:2}[h]].expand_as(z); zh=torch.cat([z,hh],1)
        pred=self.predict(zh).float(); activity=self.activity(zh).squeeze(-1).float()
        with torch.no_grad(): target=self.teacher(future).float()
        active=active.bool(); n=active.sum().clamp_min(1)
        distances=1-F.cosine_similarity(pred,target,dim=-1); latent=(distances*active).sum()/n
        # Anti-collapse regularization on student representations across examples, not featurewise LayerNorm.
        centered=z-z.mean(0); std=(centered.square().mean(0)+1e-4).sqrt()
        var=F.relu(.5-std).mean(); cov=centered.T@centered/max(1,len(z)-1)
        covloss=(cov.square().sum()-cov.diag().square().sum())/z.shape[1]
        loss=latent+F.binary_cross_entropy_with_logits(activity,active.float())+.1*var+.01*covloss
        target_mean=(target*active[:,None]).sum(0)/n
        target_std=(((target-target_mean).square()*active[:,None]).sum(0)/n+1e-6).sqrt().mean()
        return loss,torch.stack([latent.detach(),std.mean().detach(),active.float().mean(),target_std.detach()])
    @torch.no_grad()
    def ema(self,m):
        for t,s in zip(self.teacher.parameters(),self.student.parameters()): t.lerp_(s,1-m)

BASE=dict(d=256,h=8,layers=4,dropout=.10,experts=4,relational=True,heterogeneous=True,summary=True,engagement=True,seq_len=64,batch=1024,lr=3e-4,weight=100.,conversion_weight=1.,campaign_weight=.5,activity_weight=.2,expert_weight=.01,use_click=True,use_cost=True,ema=.996)

def amp(): return torch.autocast(DEVICE.type,dtype=torch.bfloat16,enabled=DEVICE.type=='cuda' and torch.cuda.is_bf16_supported())
def loss_terms(model,x,t,cfg):
    with amp(): z,a,c,g=model(x)
    cv=F.binary_cross_entropy_with_logits(z,t['y'],pos_weight=z.new_tensor(cfg['weight']))
    act=F.binary_cross_entropy_with_logits(a,t['active'])
    # Balance rare positive campaign identities within active windows only.
    r=t['rows']; target=t['campaign']; cp=c[r]
    if len(r):
        raw=F.binary_cross_entropy_with_logits(cp,target,reduction='none')
        cl=.5*((raw*target).sum()/target.sum().clamp_min(1)+(raw*(1-target)).sum()/(1-target).sum().clamp_min(1))
    else: cl=c.sum()*0
    balance=(g.mean(0).square().sum(-1)*cfg['experts']-1).mean()
    total=cfg['conversion_weight']*cv+cfg['activity_weight']*act+cfg['campaign_weight']*cl+cfg['expert_weight']*balance
    return total,torch.stack([cv.detach(),act.detach(),cl.detach()]),g.detach()


# --------------------- Controlled models ---------------------
A09_VARIANTS = ('Plain Transformer','Temporal-relational attention','+ Engagement','+ Context','+ Adaptive fusion','TRACE')
A10_VARIANTS = ('Plain Transformer','w/o Recency Decay','w/o Conditioned Decay','w/o All Relational Biases','TRACE')

def variant_flags(name):
    if name in A09_VARIANTS:
        i=A09_VARIANTS.index(name)
        return dict(relational=i>=1, engagement=i>=2, summary=i>=3,
                    heterogeneous=i>=3, adaptive=i>=4, routed=i==5,
                    recency=True, conditioned=True)
    if name not in A10_VARIANTS: raise ValueError(name)
    return dict(relational=name!='w/o All Relational Biases', engagement=True, summary=True,
                heterogeneous=name!='w/o All Relational Biases', adaptive=True, routed=True,
                recency=name!='w/o Recency Decay', conditioned=name not in ('w/o Conditioned Decay','w/o Recency Decay'))

class ControlledBlock(RelationalBlock):
    def __init__(self,cfg,flags):
        super().__init__(cfg['d'],cfg['h'],cfg['dropout'],flags['relational'],flags['heterogeneous'])
        self.flags=flags
        if not flags['relational']:
            del self.time,self.decay,self.repeat,self.condition
        else:
            if not flags['recency']: del self.decay
            if not flags['heterogeneous']: del self.condition
            elif not flags['conditioned']:
                self.condition=nn.Linear(cfg['d'],cfg['h'])
                nn.init.zeros_(self.condition.weight); nn.init.zeros_(self.condition.bias)
    def forward(self,x,valid,age,buckets,repeated,context):
        B,L,D=x.shape
        q,k,v=self.qkv(self.n1(x)).reshape(B,L,3,self.h,self.dh).permute(2,0,3,1,4).unbind(0)
        if self.relational:
            decay_delta=repeat_delta=0.
            if self.heterogeneous:
                vcond=self.condition(context).float()
                if self.flags['conditioned']: decay_delta,repeat_delta=vcond.chunk(2,-1)
                else: repeat_delta=vcond
            repeat=self.repeat+repeat_delta
            bias=self.time(buckets).permute(0,3,1,2)+repeat.reshape(-1,self.h,1,1)*repeated[:,None]
            if self.flags['recency']:
                decay=F.softplus(self.decay+decay_delta)
                bias=bias-decay.reshape(-1,self.h,1,1)*torch.log1p(age)[:,None,None,:]
            mask=bias.to(q.dtype).masked_fill(~valid[:,None,None,:],float('-inf'))
        else: mask=valid[:,None,None,:]
        z=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=self.p if self.training else 0.)
        x=x+self.drop(self.out(z.transpose(1,2).reshape(B,L,D)))
        a,b=self.up(self.n2(x)).chunk(2,-1)
        return x+self.drop(self.down(a*F.silu(b)))

class ControlledBackbone(Backbone):
    def __init__(self,cfg,flags):
        super().__init__(dict(cfg,**{k:flags[k] for k in ('relational','heterogeneous','summary','engagement')}))
        self.flags=flags
        self.blocks=nn.ModuleList([ControlledBlock(cfg,flags) for _ in range(cfg['layers'])])
        if not flags['summary']: del self.context
        if not flags['engagement']: del self.engage
        if not flags['adaptive']: del self.fusion
    def forward(self,b):
        c=b['campaign']; age=b['age']; valid=b['valid']; B,L=c.shape
        cat=self.cat(b['cats']+self.offsets).flatten(-2)
        num=torch.stack([b['click'],torch.log1p(b['cost']*1e6),torch.log1p(age),torch.log1p(b['gap'])],-1)
        rank=(valid.sum(1,keepdim=True)-torch.arange(L,device=c.device)[None,:]).clamp(0,128)
        x=self.drop(self.adapter(torch.cat([self.camp(c),cat,num],-1))+self.rank(rank))
        context=self.context(b['stats']) if self.flags['summary'] else None
        z=torch.cat([self.cls.expand(B,-1,-1).to(x.dtype),x],1)
        cp=F.pad(c,(1,0)); ap=F.pad(age,(1,0)); vp=F.pad(valid,(1,0),value=True)
        delta=ap[:,:,None]-ap[:,None,:]
        buckets=torch.log2(1+delta.abs()*60).floor().long().clamp(0,15)+16*(delta<0).long()
        repeated=(cp[:,:,None]==cp[:,None,:])&(cp[:,:,None]>0)
        for block in self.blocks: z=block(z,vp,ap,buckets,repeated,context)
        tokens=z[:,1:]; exposure=(tokens*valid[:,:,None]).sum(1)/valid.sum(1,keepdim=True).clamp_min(1)
        seq=self.sequence(torch.cat([z[:,0],exposure],1)); reps=[seq]
        if self.flags['engagement']:
            clicked=valid&(b['click']>0)
            engaged=(tokens*clicked[:,:,None]).sum(1)/clicked.sum(1,keepdim=True).clamp_min(1)
            reps.append(self.engage(torch.cat([exposure,engaged,torch.log1p(clicked.sum(1,keepdim=True).float())],1)))
        if self.flags['summary']: reps.append(context)
        stacked=torch.stack(reps,1)
        if self.flags['adaptive']:
            weights=self.fusion(torch.cat(reps,1)).float().softmax(-1).to(seq.dtype)
            return self.norm((stacked*weights[:,:,None]).sum(1))
        return self.norm(stacked.mean(1))

class ControlledTRACE(nn.Module):
    def __init__(self,cfg,flags,width):
        super().__init__(); d=cfg['d']; n=cfg['experts']; self.flags=flags
        self.backbone=ControlledBackbone(cfg,flags)
        def mlp(): return nn.Sequential(nn.Linear(d,width),nn.GELU(),nn.Dropout(cfg['dropout']),nn.Linear(width,d))
        if flags['routed']:
            self.experts=nn.ModuleList([mlp() for _ in range(n)])
            self.gates=nn.ModuleList([nn.Linear(d,n) for _ in range(2)])
        else: self.dense=mlp()
        self.conv=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,1)); self.activity=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,1)); self.campaign=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,675))
    def forward(self,b):
        z=self.backbone(b)
        if self.flags['routed']:
            ex=torch.stack([e(z) for e in self.experts],1)
            g=torch.stack([gate(z).float().softmax(-1) for gate in self.gates],1)
            task=z[:,None]+torch.einsum('btn,bnd->btd',g.to(ex.dtype),ex)
        else:
            task=(z+self.dense(z))[:,None].expand(-1,2,-1)
            g=torch.ones(len(z),2,1,device=z.device,dtype=torch.float32)
        return self.conv(task[:,0]).squeeze(-1).float(),self.activity(task[:,1]).squeeze(-1).float(),self.campaign(task[:,1]).float(),g

def count(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)

def make_model(name,cfg,seed):
    flags=variant_flags(name)
    seed_everything(seed); ref=TRACE(cfg); target=count(ref)
    if name=='TRACE': return ref,2*cfg['d'],target,dict(cfg)
    del ref
    trial=ControlledTRACE(cfg,flags,1); small=count(trial); del trial
    slope=(2*cfg['d']+1)*(cfg['experts'] if flags['routed'] else 1)
    width=max(1,1+round((target-small)/slope)); seed_everything(seed)
    model=ControlledTRACE(cfg,flags,width)
    assert abs(count(model)-target)/target < .001, (name,count(model),target)
    return model,width,target,dict(cfg,experts=cfg['experts'] if flags['routed'] else 1)

# --------------------- Data and horizon reconstruction ---------------------
def setup(args):
    global DATA,RAW,CACHE,RUN,META,DEVICE,TRAIN_END,pq
    import pyarrow.parquet as pq
    DATA=Path(args.data).expanduser().resolve(); RAW=Path(args.raw).expanduser().resolve()
    CACHE=Path(args.cache).expanduser().resolve(); RUN=Path(args.out).expanduser().resolve()
    for p in (CACHE,RUN): p.mkdir(parents=True,exist_ok=True)
    if not DATA.is_dir() or not RAW.is_file(): raise FileNotFoundError(f'Need original processed 12h directory and raw TSV: {DATA}, {RAW}')
    META=json.loads((DATA/'meta.json').read_text()); assert META['window_hours']==12 and META['timestamp_unit']=='seconds' and META['n_campaigns']==675
    DEVICE=torch.device(args.device)
    if DEVICE.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA runtime required; select --device cpu only for tiny checks')
    TRAIN_END=(META['splits']['boundaries']['train_label_windows'][1]+1)*WINDOW
    torch.set_float32_matmul_precision('highest')
    exec(CACHE_SOURCE,globals())
    print('Train/val positions:',{k:len(v) for k,v in P.items()},flush=True)

def atomic_write(path,data):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(data,indent=2,allow_nan=False)); tmp.replace(path)

def atomic_torch(path,data):
    tmp=path.with_suffix('.tmp'); torch.save(data,tmp); tmp.replace(path)

def sha_ids(ids): return hashlib.sha256(np.ascontiguousarray(ids,dtype=np.int32).tobytes()).hexdigest()

def sha_json(obj): return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def split_end(split): return (META['splits']['boundaries'][split+'_label_windows'][1]+1)*WINDOW

def eligible_ids(split):
    # Original 12h forecast landmarks, all 48h labels contained in their own split.
    end=split_end(split); chunks=[]
    for i in range(0,len(P[split]),1_000_000):
        cut=P[split]['cutoff'][i:i+1_000_000].astype(np.int64)
        chunks.append((np.flatnonzero(cut+48*3600<=end)+i).astype(np.int32))
    return np.concatenate(chunks)

def conversion_keys():
    # Criteo conversion=1 may repeat for several impressions of one conversion.
    # Deduplicate user+conversion timestamp; the prediction target is any conversion.
    path=CACHE/'a10_conversion_keys.npy'; marker=path.with_suffix('.json')
    sig=dict(version=1,raw=fingerprint(RAW),stride=STRIDE)
    if valid_marker(marker,sig,[path]): return np.load(path,mmap_mode='r')
    parts=[]; n=0
    for f in pd.read_csv(RAW,sep='\t',usecols=['uid','conversion','conversion_timestamp'],chunksize=500_000):
        assert f.conversion.isin([0,1]).all()
        pos=f.loc[f.conversion==1]; ts=pd.to_numeric(pos.conversion_timestamp,errors='raise').to_numpy(np.float64)
        assert np.isfinite(ts).all() and (ts==np.floor(ts)).all() and ((ts>=0)&(ts<STRIDE)).all(), 'Invalid raw conversion timestamps'
        uid=pos.uid.to_numpy(np.int64); assert (uid>=0).all() and (uid<np.iinfo(np.int64).max//STRIDE-1).all()
        parts.append(uid*STRIDE+ts.astype(np.int64)); n+=len(f)
    assert n==META['n_impressions']; keys=np.unique(np.concatenate(parts)); assert len(keys)>0
    tmp=path.with_name(path.stem+'.tmp.npy'); np.save(tmp,keys,allow_pickle=False); tmp.replace(path); atomic_write(marker,sig)
    return np.load(path,mmap_mode='r')

def horizon_labels(p,keys,hours):
    a=p['start'].astype(np.int64); b=p['stop'].astype(np.int64); cut=p['cutoff'].astype(np.int64)
    base=E['key'][a]//STRIDE*STRIDE; end=cut+hours*3600
    assert ((cut>=0)&(end<STRIDE)).all()
    c=np.searchsorted(E['key'],base+end); assert (c>=b).all()
    first=np.searchsorted(keys,base+cut); last=np.searchsorted(keys,base+end)
    return (last>first).astype(np.uint8),c.astype(np.int32)

def audit_horizon(split,ids,keys):
    mismatches=0; act_mismatch=0; positives=0
    for i in range(0,len(ids),200_000):
        p=P[split][ids[i:i+200_000]]; y,c=horizon_labels(p,keys,12)
        mismatches+=int((y!=p['y']).sum()); act_mismatch+=int((c!=p['next_stop']).sum()); positives+=int(y.sum())
    rec=dict(split=split,n=len(ids),raw_positive=positives,conversion_mismatches=mismatches,future_interval_mismatches=act_mismatch)
    print('A10 label audit',rec,flush=True)
    return rec

class Cohort:
    def __init__(self,split,ids,hours=12,keys=None):
        self.split=split; self.ids=np.asarray(ids,dtype=np.int32); self.hours=hours
        self.labels=None; self.next_stop=None
        if keys is not None:
            self.labels=np.empty(len(ids),np.uint8); self.next_stop=np.empty(len(ids),np.int32)
            for i in range(0,len(ids),200_000):
                sl=slice(i,i+200_000); self.labels[sl],self.next_stop[sl]=horizon_labels(P[split][self.ids[sl]],keys,hours)
        # Use local indexes; same length bucket algorithm as original notebook.
        chunks=[[] for _ in range(6)]
        for i in range(0,len(ids),1_000_000):
            p=P[split][self.ids[i:i+1_000_000]]; sizes=np.minimum(p['stop']-p['start'],64)
            group=np.searchsorted([4,8,16,32,64,128],sizes,side='left')
            for j in range(6):
                if (group==j).any(): chunks[j].append((np.flatnonzero(group==j)+i).astype(np.int32))
        self.groups=[np.concatenate(c) for c in chunks if c]
    def batch(self,ii,cfg):
        ids=self.ids[ii]
        if self.labels is None: return get_batch(self.split,ids,cfg)
        p=P[self.split][ids]; a=p['start'].astype(np.int64); b=p['stop'].astype(np.int64); cutoff=p['cutoff'].astype(np.int64)
        base=E['key'][a]//STRIDE*STRIDE
        x=history(a,b,cutoff,base,cfg['seq_len'],cfg['use_click'],cfg['use_cost'])
        lengths=self.next_stop[ii].astype(np.int64)-b; rows=np.flatnonzero(lengths); lens=lengths[rows]; yy=np.zeros((len(rows),675),np.float32)
        if len(rows):
            rr=np.repeat(np.arange(len(rows)),lens); within=np.arange(int(lens.sum()))-np.repeat(np.cumsum(lens)-lens,lens)
            cc=E['campaign'][np.repeat(b[rows],lens)+within].astype(np.int64)-1; yy[rr,cc]=1
        return x,tensorize(dict(y=self.labels[ii].astype(np.float32),active=(lengths>0).astype(np.float32),rows=rows.astype(np.int64),campaign=yy))

# --------------------- Fixed historical subgroups ---------------------
SUBGROUPS=('all','empty_history','long_history_17plus','multiple_campaigns_retained','irregular_gap_cv_ge1','inactive_gt48h','high_engagement_5plus_impressions48h')

def subgroup_masks(x):
    v=x['valid']; n=v.sum(1); c=x['campaign']; age=x['age']; gap=x['gap']
    minc=c.masked_fill(~v,676).min(1).values; maxc=c.masked_fill(~v,0).max(1).values
    gvalid=v.clone(); gvalid[:,0]=False; gn=gvalid.sum(1).clamp_min(1)
    mean=(gap*gvalid).sum(1)/gn; var=((gap-mean[:,None]).square()*gvalid).sum(1)/gn
    return torch.stack([torch.ones_like(n,dtype=torch.bool),n==0,n>=17,(n>=2)&(minc!=maxc),
                        (n>=4)&(mean>0)&(var.sqrt()>=mean),
                        (n>0)&(age.masked_fill(~v,float('inf')).min(1).values>48),
                        x['stats'][:,4]>=math.log1p(5)-1e-6],1)

def binary_metrics(y,z):
    n=len(y); pos=int(y.sum()); out=dict(n=n,positive=pos,prevalence=pos/n if n else None,auc=None,ap=None,capture10=None,lift10=None)
    if not (0<pos<n): return out
    k=math.ceil(.1*n); cut=np.partition(z,n-k)[n-k]; above=z>cut; tied=z==cut
    capture=float((y[above].sum()+(k-above.sum())*y[tied].mean())/pos)
    out.update(auc=float(roc_auc_score(y,z)),ap=float(average_precision_score(y,z)),capture10=capture,lift10=capture/(k/n)); return out

@torch.inference_mode()
def evaluate(model,cohort,cfg):
    model.eval(); labels=[]; logits=[]; activities=[]; act_logits=[]; masks=[]; ranking=[]; novel=[]
    disc=1/torch.log2(torch.arange(2,12,device=DEVICE,dtype=torch.float32)); ranks=torch.arange(1,11,device=DEVICE,dtype=torch.float32)
    for ii in iter_ids(cohort.groups,cfg['batch']):
        x,t=cohort.batch(ii,cfg); z,a,c,g=model(x)
        assert torch.isfinite(z).all() and torch.isfinite(c).all() and torch.isfinite(a).all()
        labels.append(t['y'].cpu().numpy()); logits.append(z.cpu().numpy()); activities.append(t['active'].cpu().numpy()); act_logits.append(a.cpu().numpy()); masks.append(subgroup_masks(x).cpu().numpy())
        r=t['rows']; target=t['campaign']; rr=torch.zeros(len(ii),4,device=DEVICE); nnv=torch.zeros(len(ii),2,device=DEVICE)
        if len(r):
            # Stable ordering for exact ties: lower campaign id wins.
            top=torch.argsort(c[r],dim=1,descending=True,stable=True)[:,:10]; hits=target.gather(1,top); cnt=target.sum(1)
            ideal=(torch.arange(10,device=DEVICE)[None,:]<cnt[:,None]).float()@disc
            rr[r]=torch.stack([(hits.sum(1)>0).float(),hits.sum(1)/cnt,(hits*disc).sum(1)/ideal,(hits/ranks).max(1).values],1)
            seen=torch.zeros_like(target,dtype=torch.int32)
            seen.scatter_reduce_(1,(x['campaign'][r]-1).clamp_min(0),x['valid'][r].int(),reduce='amax',include_self=True)
            novel_target=target*(seen==0); ncnt=novel_target.sum(1)
            nnv[r,0]=(ncnt>0).float(); nnv[r,1]=novel_target.gather(1,top).sum(1)/ncnt.clamp_min(1)
        ranking.append(rr.cpu().numpy()); novel.append(nnv.cpu().numpy())
    y=np.concatenate(labels); z=np.concatenate(logits); active=np.concatenate(activities).astype(bool); a=np.concatenate(act_logits); mask=np.concatenate(masks); rank=np.concatenate(ranking); nov=np.concatenate(novel)
    assert len(y)==len(cohort.ids)
    result=[]
    for j,name in enumerate(SUBGROUPS):
        m=mask[:,j]; act=m&active; no=m&(nov[:,0]>0); metrics=binary_metrics(y[m],z[m]); act_metrics=binary_metrics(active[m],a[m]); metrics.update(subgroup=name,active=int(act.sum()),activity_ap=act_metrics['ap'],novel_target_rows=int(no.sum()),novel_recall10=float(nov[no,1].mean(dtype=np.float64)) if no.any() else None)
        metrics.update({key:float(rank[act,k].mean(dtype=np.float64)) if act.any() else None for k,key in enumerate(('hr10','recall10','ndcg10','mrr10'))}); result.append(metrics)
    return result

# --------------------- Durable training ---------------------
class BudgetStop(Exception): pass

def train_one(stage,name,train,val,cfg,seed,epochs,deadline):
    flags=variant_flags(name); spec=dict(name=name,config=cfg,flags=flags,seed=seed,epochs=epochs,train_n=len(train.ids),val_n=len(val.ids),train_sha=sha_ids(train.ids),val_sha=sha_ids(val.ids),hours=train.hours,raw_horizon_labels=train.labels is not None,source=SOURCE_NB_SHA,script_sha=SCRIPT_SHA,data_sha=DATA_SHA,training_precision='bf16' if DEVICE.type=='cuda' and torch.cuda.is_bf16_supported() else 'fp32',device=str(DEVICE),torch_version=str(torch.__version__))
    folder=RUN/'runs'/sha_json(spec)[:20]; folder.mkdir(parents=True,exist_ok=True)
    if (folder/'spec.json').exists(): assert json.loads((folder/'spec.json').read_text())==spec
    else: atomic_write(folder/'spec.json',spec)
    if (folder/'result.json').exists():
        print('REUSE',stage,name,folder.name,flush=True); return json.loads((folder/'result.json').read_text())
    if time.monotonic()>=deadline: raise BudgetStop()
    model,width,target,lc=make_model(name,cfg,seed); params=count(model); model=model.to(DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=.01,fused=DEVICE.type=='cuda')
    steps=sum(math.ceil(len(g)/cfg['batch']) for g in train.groups); total=steps*epochs; warm=max(1,min(500,int(.03*total)))
    ck=folder/'last.pt'; hist=[]; start_epoch=0
    if ck.exists():
        state=torch.load(ck,map_location='cpu',weights_only=True); assert state['spec']==spec
        model.load_state_dict(state['model'],strict=True); opt.load_state_dict(state['optimizer']); hist=state['history']; start_epoch=state['epoch']; del state
    print('TRAIN',stage,name,'params',params,'width',width,'hours',train.hours,'seed',seed,'n',len(train.ids),'resume',start_epoch,flush=True)
    try:
        for ep in range(start_epoch+1,epochs+1):
            seed_everything(seed+ep); rng=np.random.default_rng(seed+ep); model.train(); tic=time.monotonic(); seen=0; sum_loss=0.
            for k,ii in enumerate(iter_ids(train.groups,cfg['batch'],rng),1):
                if time.monotonic()>=deadline: raise BudgetStop()
                step=(ep-1)*steps+k; scale=step/warm if step<=warm else .1+.9*.5*(1+math.cos(math.pi*(step-warm)/max(1,total-warm)))
                for pg in opt.param_groups: pg['lr']=cfg['lr']*scale
                x,t=train.batch(ii,lc); opt.zero_grad(set_to_none=True); loss,parts,g=loss_terms(model,x,t,lc)
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True); opt.step(); seen+=len(ii); sum_loss+=float(loss.detach())*len(ii)
                if k%250==0 or k==steps: print(f'{name} | epoch {ep}/{epochs} | {k}/{steps} | loss {sum_loss/seen:.5f} | {seen/max(.01,time.monotonic()-tic):.0f} examples/s',flush=True)
            assert seen==len(train.ids)
            hist.append(dict(epoch=ep,train_loss=sum_loss/seen,seconds=time.monotonic()-tic,examples=seen)); atomic_torch(ck,dict(spec=spec,model=model.state_dict(),optimizer=opt.state_dict(),epoch=ep,history=hist))
            atomic_write(folder/'history.json',hist)
        # If time expired, defer validation. Completed epochs remain durable.
        if time.monotonic()>=deadline: raise BudgetStop()
        results=evaluate(model,val,lc)
        rec=dict(spec=spec,parameters=params,width=width,reference_parameters=target,train_seconds=sum(r['seconds'] for r in hist),metrics=results,run_id=folder.name)
        atomic_write(folder/'result.json',rec); print('COMPLETE',name,results[0],flush=True); return rec
    finally:
        del model,opt; gc.collect()
        if DEVICE.type=='cuda': torch.cuda.empty_cache()

def export(stage,records):
    rows=[]; sub=[]
    for label,r in records:
        s=r['spec']; base=dict(condition=label,architecture=s['name'],seed=s['seed'],horizon_hours=s['hours'],train_n=s['train_n'],val_n=s['val_n'],epochs=s['epochs'],parameters=r['parameters'],head_width=r['width'],train_seconds=r['train_seconds'],run_id=r['run_id'])
        for m in r['metrics']:
            sub.append(dict(base,**m))
            if m['subgroup']=='all': rows.append(dict(base,**m))
    for name,items in ((stage,rows),(stage+'_subgroups',sub)):
        p=RUN/f'{name}.csv'; tmp=p.with_suffix('.tmp'); pd.DataFrame(items).to_csv(tmp,index=False); tmp.replace(p)
    for suffix,items in (('',rows),('_subgroups',sub)):
        if not items: continue
        df=pd.DataFrame(items); metrics=['auc','ap','capture10','lift10','activity_ap','hr10','recall10','ndcg10','mrr10','novel_recall10']
        df[metrics]=df[metrics].apply(pd.to_numeric,errors='coerce')
        grouped=df.groupby(['condition','architecture','horizon_hours','train_n','val_n','epochs','parameters']+(['subgroup'] if suffix else []),sort=False,dropna=False)[metrics].agg(['mean','std','count'])
        grouped.columns=['_'.join(c) for c in grouped.columns]; p=RUN/f'{stage}{suffix}_seed_summary.csv'; tmp=p.with_suffix('.tmp'); grouped.reset_index().to_csv(tmp,index=False); tmp.replace(p)

def draw_ids(split,n,seed,eligible=None):
    total=len(P[split]) if eligible is None else len(eligible); n=min(n,total); rng=np.random.default_rng(seed)
    idx=rng.choice(total,n,replace=False,shuffle=True).astype(np.int32)
    return idx if eligible is None else eligible[idx]

def run_suite(args):
    global SCRIPT_SHA,DATA_SHA
    if not args.stages or not set(args.stages.split(',')) <= {'a09','a10','a11'}: raise ValueError('Valid stages: a09,a10,a11')
    setup(args); SCRIPT_SHA=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(); DATA_SHA=sha_json(dict(events=event_signature,positions={s:json.loads((CACHE/f'unified_positions_{s}.json').read_text()) for s in ('train','val')}))
    cfg=dict(BASE,batch=args.batch,weight=args.positive_weight,use_click=args.retrospective_features,use_cost=args.retrospective_features)
    # Include objective and all feature availability decisions in every run manifest.
    seeds=[int(x) for x in args.seeds.split(',')]; assert len(seeds)==len(set(seeds))
    n,v,epochs={'pilot':(1_000_000,100_000,2),'full':(16_000_000,1_000_000,3),'tiny':(4096,4096,1)}[args.profile]
    n=args.train_n or n; v=args.val_n or v; epochs=args.epochs or epochs
    train_ids=draw_ids('train',n,333); val_ids=draw_ids('val',v,222)
    deadline=time.monotonic()+args.max_hours*3600 if args.max_hours else float('inf')
    if os.environ.get('SLURM_JOB_END_TIME','').isdigit(): deadline=min(deadline,time.monotonic()+int(os.environ['SLURM_JOB_END_TIME'])-time.time()-300)
    chosen=args.stages.split(','); assert set(chosen)<={'a09','a10','a11'}
    meta=dict(profile=args.profile,stages=chosen,config=cfg,seeds=seeds,train_n=len(train_ids),val_n=len(val_ids),epochs=epochs,source=SOURCE_NB_SHA,script_sha=SCRIPT_SHA,data_sha=DATA_SHA,efficiency_pool=args.efficiency_pool,selection='fixed final epoch; validation only',subgroup_definitions=list(SUBGROUPS),novel_definition='future campaigns absent from retained input history; outcome-defined diagnostic',horizon_definition='same original 12h-aligned landmarks; any conversion/impression in [cutoff,cutoff+h); exclude anchors crossing split end')
    # Stage-specific exports share only identical suite settings; avoid overwriting other profiles.
    global RUN
    suite_key=sha_json({k:v for k,v in meta.items() if k!='stages'})[:16]; RUN=RUN/f'{args.profile}_{suite_key}'; RUN.mkdir(exist_ok=True); atomic_write(RUN/'suite.json',meta)
    print('SUITE',RUN,flush=True)
    val=Cohort('val',val_ids); train=Cohort('train',train_ids)
    if 'a09' in chosen:
        records=[]
        for seed in seeds:
            for name in A09_VARIANTS:
                records.append(('cumulative',train_one('A09',name,train,val,cfg,seed,epochs,deadline))); export('A09',records)
        # A09_subgroups.csv is A09-B; no extra training.
    if 'a10' in chosen:
        # Horizon label reconstruction is a hard gate, not an assumption.
        keys=conversion_keys(); htrain=draw_ids('train',n,1333,eligible_ids('train')); hval=draw_ids('val',v,1222,eligible_ids('val'))
        audit=[audit_horizon('train',htrain,keys),audit_horizon('val',hval,keys)]; atomic_write(RUN/'A10_label_audit.json',audit)
        if any(r['conversion_mismatches'] or r['future_interval_mismatches'] for r in audit):
            print('A10 BLOCKED: raw conversion/impression labels disagree with original 12h labels. Inspect A10_label_audit.json; no horizon claims.',flush=True)
        else:
            records=[]
            for hours in (6,12,24,48):
                ht=Cohort('train',htrain,hours,keys); hv=Cohort('val',hval,hours,keys)
                for seed in seeds:
                    for name in A10_VARIANTS:
                        records.append((f'{hours}h',train_one('A10',name,ht,hv,cfg,seed,epochs,deadline))); export('A10',records)
                del ht,hv; gc.collect()
    if 'a11' in chosen:
        pool=train_ids if args.efficiency_pool=='sample' else draw_ids('train',len(P['train']),333)
        records=[]
        for fraction in (.01,.10,.25,.50,1.):
            nn_=max(1,round(len(pool)*fraction)); small=Cohort('train',pool[:nn_]); label=f'{100*fraction:g}% of {len(pool)} positions'
            for seed in seeds:
                for name in ('Plain Transformer','TRACE'):
                    records.append((label,train_one('A11',name,small,val,cfg,seed,epochs,deadline))); export('A11',records)
            del small; gc.collect()
    print('SUITE FINISHED (see A10 audit for any blocked stage):',RUN,flush=True)

# --------------------- Synthetic verification (no dataset) ---------------------
def self_test():
    global DEVICE,E,PCLICK,PCOST,P
    DEVICE=torch.device('cpu'); torch.set_num_threads(2)
    cfg=dict(BASE,d=32,h=4,layers=2,batch=4,seq_len=64,use_click=False,use_cost=False)
    # Full production dimensions parameter matching (no forward at large size).
    for name in dict.fromkeys(A09_VARIANTS+A10_VARIANTS):
        model,w,t,lc=make_model(name,BASE,42); print('PARAMETERS',name,count(model),w,'delta%',100*(count(model)-t)/t); del model
    # Tiny synthetic user events and forecast labels, including empty history and duplicate campaigns.
    E=dict(key=np.array([0*STRIDE+10,0*STRIDE+20,0*STRIDE+44000,0*STRIDE+45000,1*STRIDE+10,1*STRIDE+44000],np.int64),ts=np.array([10,20,44000,45000,10,44000],np.int32),campaign=np.array([1,2,3,3,4,5],np.int16),click=np.zeros(6,np.uint8),cost=np.zeros(6,np.float32),cats=np.zeros((6,9),np.uint16)); PCLICK=np.zeros(7,np.int64); PCOST=np.zeros(7,np.float64)
    dtype=np.dtype([('start','<i4'),('stop','<i4'),('next_stop','<i4'),('cutoff','<i4'),('y','u1'),('nc','<i2')])
    arr=np.array([(0,2,4,43200,1,1),(4,5,6,43200,0,1),(0,0,2,0,0,2),(4,4,5,0,0,1)],dtype=dtype); P={'train':arr,'val':arr}
    keys=np.array([0*STRIDE+44500],np.int64); y,c=horizon_labels(arr,keys,12); assert np.array_equal(y,arr['y']) and np.array_equal(c,arr['next_stop'])
    cohort=Cohort('val',np.arange(4,dtype=np.int32)); hcohort=Cohort('val',np.arange(4,dtype=np.int32),12,keys)
    x,t=cohort.batch(np.arange(4),cfg); xx,tt=hcohort.batch(np.arange(4),cfg); assert all(torch.equal(x[k],xx[k]) for k in x) and all(torch.equal(t[k],tt[k]) for k in t)
    full=TRACE(cfg).eval(); controlled=ControlledTRACE(cfg,variant_flags('TRACE'),2*cfg['d']).eval(); controlled.load_state_dict(full.state_dict(),strict=True)
    with torch.no_grad(): assert all(torch.allclose(a,b,atol=1e-6,rtol=1e-5) for a,b in zip(full(x),controlled(x)))
    del full,controlled
    for name in dict.fromkeys(A09_VARIANTS+A10_VARIANTS):
        model,w,target,lc=make_model(name,cfg,42); loss,_,_=loss_terms(model,x,t,lc); loss.backward(); assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        m=evaluate(model,cohort,lc); assert m[0]['n']==4 and m[0]['active']==4; print('SMOKE PASS',name,float(loss.detach()),m[0]['ap']); del model
    print('ALL SYNTHETIC TESTS PASSED')

def main():
    root=Path.home()/'scratch.msml612'; p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default=str(root/'criteo-project/data/processed/criteo_w12h_full')); p.add_argument('--raw',default=str(root/'criteo-project/data/raw/criteo_attribution_dataset/criteo_attribution_dataset.tsv.gz')); p.add_argument('--cache',default=str(root/'TRACE/data/trace_v2_cache')); p.add_argument('--out',default=str(root/'TRACE/results/forecast_ablation_suite'))
    p.add_argument('--profile',choices=['tiny','pilot','full'],default='pilot'); p.add_argument('--stages',default='a09,a10,a11'); p.add_argument('--seeds',default='42'); p.add_argument('--train-n',type=int); p.add_argument('--val-n',type=int); p.add_argument('--epochs',type=int); p.add_argument('--batch',type=int,default=1024); p.add_argument('--device',default='cuda'); p.add_argument('--positive-weight',type=float,default=100.); p.add_argument('--retrospective-features',action='store_true',help='Enable original click/cost inputs; availability limitations apply to all variants'); p.add_argument('--efficiency-pool',choices=['sample','full'],default='sample'); p.add_argument('--max-hours',type=float,default=0.); p.add_argument('--self-test',action='store_true'); args=p.parse_args()
    if args.self_test: self_test(); return
    if args.batch<1 or args.positive_weight<=0 or any(v is not None and v<1 for v in (args.train_n,args.val_n,args.epochs)): p.error('positive batch, weight, counts, epochs required')
    try: run_suite(args)
    except BudgetStop: print('Budget reached; rerun identical command to resume from last completed epoch.',flush=True)

if __name__=='__main__': main()
