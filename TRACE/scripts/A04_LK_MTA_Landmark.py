"""A04: new Lu & Kannan landmark journey classifier; validation-only sensitivity.
Backbone source: 14_TRACE_Lu_Kannan_Public_Dataset.ipynb cell index 3.
Adaptation: individual impression tokens, fixed landmark, one conversion gate/head.
"""
import ast, hashlib, json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import expit
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss

ARCH = 'class TRACEPublicRelationalBlock(nn.Module):\n\n    def __init__(self, cfg):\n\n        super().__init__()\n\n        d = cfg["d"]\n        h = cfg["h"]\n\n        assert d % h == 0\n\n        self.h = h\n        self.dh = d // h\n        self.p = cfg["dropout"]\n\n        self.relational = cfg["relational"]\n        self.heterogeneous = cfg["heterogeneous"]\n\n        self.n1 = nn.LayerNorm(d)\n        self.n2 = nn.LayerNorm(d)\n\n        self.qkv = nn.Linear(d, 3 * d)\n        self.out = nn.Linear(d, d)\n\n        self.time = nn.Embedding(32, h)\n\n        nn.init.zeros_(self.time.weight)\n\n        self.decay = nn.Parameter(\n            torch.full((h,), -2.0)\n        )\n\n        self.repeat = nn.Parameter(\n            torch.zeros(h)\n        )\n\n        self.condition = nn.Linear(\n            d, 2 * h\n        )\n\n        nn.init.zeros_(self.condition.weight)\n        nn.init.zeros_(self.condition.bias)\n\n        self.up = nn.Linear(d, 6 * d)\n        self.down = nn.Linear(3 * d, d)\n\n        self.drop = nn.Dropout(self.p)\n\n    def forward(\n        self,\n        x,\n        valid,\n        age,\n        buckets,\n        repeated,\n        context\n    ):\n\n        B, L, D = x.shape\n\n        q, k, v = (\n            self.qkv(self.n1(x))\n            .reshape(\n                B, L, 3, self.h, self.dh\n            )\n            .permute(2, 0, 3, 1, 4)\n            .unbind(0)\n        )\n\n        if self.relational:\n\n            if self.heterogeneous:\n\n                decay_delta, repeat_delta = (\n                    self.condition(context)\n                    .float()\n                    .chunk(2, dim=-1)\n                )\n\n            else:\n\n                decay_delta = torch.zeros(\n                    B, self.h,\n                    device=x.device\n                )\n\n                repeat_delta = torch.zeros_like(\n                    decay_delta\n                )\n\n            decay = F.softplus(\n                self.decay + decay_delta\n            )\n\n            repeat = (\n                self.repeat + repeat_delta\n            )\n\n            temporal_bias = (\n                self.time(buckets)\n                .permute(0, 3, 1, 2)\n            )\n\n            repeat_bias = (\n                repeat[:, :, None, None]\n                * repeated[:, None]\n            )\n\n            recency_bias = (\n                decay[:, :, None, None]\n                * torch.log1p(age)[:, None, None, :]\n            )\n\n            bias = (\n                temporal_bias\n                + repeat_bias\n                - recency_bias\n            )\n\n            mask = bias.to(q.dtype).masked_fill(\n                ~valid[:, None, None, :],\n                float("-inf")\n            )\n\n        else:\n\n            mask = valid[:, None, None, :]\n\n        z = F.scaled_dot_product_attention(\n            q,\n            k,\n            v,\n            attn_mask=mask,\n            dropout_p=(\n                self.p if self.training else 0.0\n            )\n        )\n\n        z = (\n            z.transpose(1, 2)\n            .reshape(B, L, D)\n        )\n\n        x = x + self.drop(self.out(z))\n\n        a, b = self.up(\n            self.n2(x)\n        ).chunk(2, dim=-1)\n\n        x = x + self.drop(\n            self.down(a * F.silu(b))\n        )\n\n        return x\n\nclass TRACEPublicBackbone(nn.Module):\n\n    def __init__(self, cfg):\n\n        super().__init__()\n\n        self.cfg = dict(cfg)\n\n        d = cfg["d"]\n        emb_dim = cfg["channel_embedding_dim"]\n\n        # Multi-hot channel embeddings.\n        # Multiple channels in a historical period\n        # contribute additively to its embedding.\n\n        self.channel_embedding = nn.Embedding(\n            cfg["n_channels"],\n            emb_dim\n        )\n\n        # Three numerical token features:\n        # historical conversion, log age, log gap.\n\n        self.adapter = nn.Sequential(\n            nn.Linear(emb_dim + 3, d),\n            nn.LayerNorm(d),\n            nn.GELU(),\n            nn.Linear(d, d)\n        )\n\n        self.rank = nn.Embedding(\n            129, d\n        )\n\n        # Always-valid CLS token supports customers\n        # with completely empty histories.\n\n        self.cls = nn.Parameter(\n            torch.randn(1, 1, d) * 0.02\n        )\n\n        self.context = nn.Sequential(\n            nn.Linear(cfg["stat_dim"], d),\n            nn.LayerNorm(d),\n            nn.GELU(),\n            nn.Linear(d, d)\n        )\n\n        self.blocks = nn.ModuleList([\n            TRACEPublicRelationalBlock(cfg)\n            for _ in range(cfg["layers"])\n        ])\n\n        self.engage = nn.Sequential(\n            nn.Linear(2 * d + 1, d),\n            nn.LayerNorm(d),\n            nn.GELU()\n        )\n\n        self.sequence = nn.Sequential(\n            nn.Linear(2 * d, d),\n            nn.LayerNorm(d),\n            nn.GELU()\n        )\n\n        self.fusion = nn.Linear(3 * d, 3)\n\n        self.norm = nn.LayerNorm(d)\n\n        self.drop = nn.Dropout(\n            cfg["dropout"]\n        )\n\n    def forward(self, batch):\n\n        channels = batch["channels"]\n        conversion = batch["conversion"]\n\n        age = batch["age"]\n        gap = batch["gap"]\n\n        valid = batch["valid"]\n        stats = batch["stats"]\n\n        B, L, C = channels.shape\n\n        assert C == self.cfg["n_channels"]\n\n        # ----------------------------------------------------\n        # Historical token embeddings\n        # ----------------------------------------------------\n\n        channel_vector = (\n            channels\n            @ self.channel_embedding.weight\n        )\n\n        numerical = torch.stack([\n            conversion,\n            torch.log1p(age),\n            torch.log1p(gap)\n        ], dim=-1)\n\n        token_features = torch.cat([\n            channel_vector,\n            numerical\n        ], dim=-1)\n\n        rank = (\n            valid.sum(1, keepdim=True)\n            - torch.arange(\n                L, device=channels.device\n            )[None, :]\n        ).clamp(0, 128)\n\n        x = self.drop(\n            self.adapter(token_features)\n            + self.rank(rank)\n        )\n\n        x = x.masked_fill(\n            ~valid[:, :, None],\n            0.0\n        )\n\n        # ----------------------------------------------------\n        # Historical context pathway\n        # ----------------------------------------------------\n\n        if self.cfg["summary"]:\n\n            context = self.context(stats)\n\n        else:\n\n            context = torch.zeros(\n                B,\n                self.cfg["d"],\n                device=x.device,\n                dtype=x.dtype\n            )\n\n        # ----------------------------------------------------\n        # Add CLS token\n        # ----------------------------------------------------\n\n        z = torch.cat([\n            self.cls.expand(B, -1, -1).to(x.dtype),\n            x\n        ], dim=1)\n\n        padded_age = F.pad(\n            age, (1, 0)\n        )\n\n        padded_valid = F.pad(\n            valid,\n            (1, 0),\n            value=True\n        )\n\n        # ----------------------------------------------------\n        # Temporal relation buckets\n        # ----------------------------------------------------\n\n        delta = (\n            padded_age[:, :, None]\n            - padded_age[:, None, :]\n        )\n\n        buckets = (\n            torch.log2(\n                1 + delta.abs() * 60\n            )\n            .floor()\n            .long()\n            .clamp(0, 15)\n            + 16 * (delta < 0).long()\n        )\n\n        # ----------------------------------------------------\n        # Repeated-channel relation\n        #\n        # Two historical periods are related if\n        # they contain at least one common channel.\n        # CLS is excluded from repeated-channel bias.\n        # ----------------------------------------------------\n\n        padded_channels = F.pad(\n            channels,\n            (0, 0, 1, 0)\n        )\n\n        shared_channels = (\n            padded_channels\n            @ padded_channels.transpose(1, 2)\n        )\n\n        repeated = (\n            (shared_channels > 0)\n            & padded_valid[:, :, None]\n            & padded_valid[:, None, :]\n        )\n\n        # ----------------------------------------------------\n        # Relational Transformer encoder\n        #\n        # All tokens belong to the observed prefix.\n        # Bidirectional attention within this prefix\n        # cannot access future target periods.\n        # ----------------------------------------------------\n\n        for block in self.blocks:\n\n            z = block(\n                z,\n                padded_valid,\n                padded_age,\n                buckets,\n                repeated,\n                context\n            )\n\n        # ----------------------------------------------------\n        # Sequence pooling\n        # ----------------------------------------------------\n\n        tokens = z[:, 1:]\n\n        valid_float = valid[:, :, None].to(\n            tokens.dtype\n        )\n\n        exposure = (\n            (tokens * valid_float).sum(dim=1)\n            / valid.sum(\n                dim=1, keepdim=True\n            ).clamp_min(1)\n        )\n\n        sequence = self.sequence(\n            torch.cat([\n                z[:, 0],\n                exposure\n            ], dim=-1)\n        )\n\n        # ----------------------------------------------------\n        # Engagement pooling\n        #\n        # Adaptation: historical conversion tokens\n        # replace unavailable clicked-impression tokens.\n        # ----------------------------------------------------\n\n        engaged_mask = (\n            valid & (conversion > 0)\n        )\n\n        engaged_count = engaged_mask.sum(\n            dim=1, keepdim=True\n        )\n\n        engaged = (\n            (\n                tokens\n                * engaged_mask[:, :, None]\n            ).sum(dim=1)\n            / engaged_count.clamp_min(1)\n        )\n\n        engagement = self.engage(\n            torch.cat([\n                exposure,\n                engaged,\n                torch.log1p(\n                    engaged_count.float()\n                )\n            ], dim=-1)\n        )\n\n        # ----------------------------------------------------\n        # Learned three-pathway fusion\n        # ----------------------------------------------------\n\n        weights = self.fusion(\n            torch.cat([\n                sequence,\n                engagement,\n                context\n            ], dim=-1)\n        ).float()\n\n        if not self.cfg["engagement"]:\n            weights[:, 1] = float("-inf")\n\n        if not self.cfg["summary"]:\n            weights[:, 2] = float("-inf")\n\n        weights = weights.softmax(\n            dim=-1\n        ).to(sequence.dtype)\n\n        pathways = torch.stack([\n            sequence,\n            engagement,\n            context\n        ], dim=1)\n\n        fused = (\n            pathways * weights[:, :, None]\n        ).sum(dim=1)\n\n        return self.norm(fused)'

VARIANTS = ['Full TRACE','w/o Temporal Distance','w/o Recency Decay','w/o Conditioned Decay','w/o Channel Relations','w/o Heterogeneous Conditioning','w/o All Relational Biases','w/o Engagement Branch','w/o Context Summary','Uniform Fusion','Uniform Expert Routing']
EXPECTED_SHA='b17dde7505e6fb41b9fd21bdbb587adc425e53f8d9e1df0a6ccea78092df5ee4'
CUTOFF=pd.Timestamp('2018-07-22T00:00:00Z')
END=pd.Timestamp('2018-08-01T00:00:00Z')
SEED=42
CFG=dict(d=128,h=4,layers=2,dropout=.1,experts=4,relational=True,heterogeneous=True,summary=True,engagement=True,seq_len=32,n_channels=5,stat_dim=10,channel_embedding_dim=64)

def a04_sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()

def a04_model(variant='Full TRACE',state=None,device='cpu'):
    cfg=dict(CFG); s=ast.unparse(ast.parse(ARCH))
    def replace(old,new):
        nonlocal s
        assert s.count(old)==1,(variant,old,s.count(old))
        s=s.replace(old,new)
    if variant=='w/o Temporal Distance': replace('temporal_bias = self.time(buckets).permute(0, 3, 1, 2)','temporal_bias = torch.zeros_like(self.time(buckets).permute(0, 3, 1, 2))')
    elif variant=='w/o Recency Decay': replace('bias = temporal_bias + repeat_bias - recency_bias','bias = temporal_bias + repeat_bias')
    elif variant=='w/o Conditioned Decay': replace('decay = F.softplus(self.decay + decay_delta)','decay = F.softplus(self.decay + torch.zeros_like(decay_delta))')
    elif variant=='w/o Channel Relations': replace('bias = temporal_bias + repeat_bias - recency_bias','bias = temporal_bias - recency_bias')
    elif variant=='w/o Heterogeneous Conditioning': cfg['heterogeneous']=False
    elif variant=='w/o All Relational Biases': cfg['relational']=False
    elif variant=='w/o Engagement Branch': cfg['engagement']=False
    elif variant=='w/o Context Summary': cfg['summary']=False
    elif variant=='Uniform Fusion': replace('weights = self.fusion(torch.cat([sequence, engagement, context], dim=-1)).float()','weights = torch.zeros_like(self.fusion(torch.cat([sequence, engagement, context], dim=-1)).float())')
    elif variant not in ('Full TRACE','Uniform Expert Routing'): raise ValueError(variant)
    ns=dict(torch=torch,nn=nn,F=F);exec(compile(s,'original_LK_backbone','exec'),ns)
    class JourneyTRACE(nn.Module):
        def __init__(self):
            super().__init__();d=cfg['d'];n=cfg['experts']
            self.backbone=ns['TRACEPublicBackbone'](cfg)
            self.experts=nn.ModuleList([nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Dropout(cfg['dropout']),nn.Linear(2*d,d)) for _ in range(n)])
            self.gate=nn.Linear(d,n);self.conv=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,1))
        def forward(self,b):
            z=self.backbone(b);ex=torch.stack([e(z) for e in self.experts],1)
            logits=self.gate(z).float()
            if variant=='Uniform Expert Routing': logits=torch.zeros_like(logits)
            g=logits.softmax(-1);return self.conv(z+torch.einsum('bn,bnd->bd',g.to(ex.dtype),ex)).squeeze(-1).float()
    m=JourneyTRACE()
    if state is not None: m.load_state_dict(state,strict=True)
    return m.to(device)

def a04_prepare(path):
    actual=a04_sha(path);assert actual==EXPECTED_SHA, f'Unexpected dataset hash {actual}'
    d=pd.read_csv(path);assert len(d)==586737 and d.cookie.nunique()==240108 and d.conversion.sum()==17639
    assert d.interaction.eq('conversion').equals(d.conversion.eq(1))
    assert set(d.interaction)=={'impression','conversion'}
    d['ts']=pd.to_datetime(d.time,utc=True);assert d.ts.notna().all() and d.ts.max()<END
    users=np.sort(d.cookie.unique());perm=np.random.default_rng(SEED).permutation(len(users)).astype(np.int32)
    dev=np.sort(perm[:len(users)//2]);hold=np.sort(perm[len(users)//2:]);tr,va=next(KFold(n_splits=5,shuffle=True,random_state=SEED).split(dev));train=dev[tr];val=dev[va]
    assert len(np.intersect1d(train,val))==len(np.intersect1d(dev,hold))==0
    # Only development users enter the new cohort; holdout not scored.
    d=d[d.cookie.isin(users[dev])].copy();d['uid']=np.searchsorted(users,d.cookie.to_numpy());
    early=set(d.loc[(d.ts<CUTOFF)&d.conversion.eq(1),'uid']);future=set(d.loc[(d.ts>=CUTOFF)&(d.ts<END)&d.conversion.eq(1),'uid'])
    imp=d[(d.ts<CUTOFF)&d.interaction.eq('impression')&~d.uid.isin(early)].sort_values(['uid','ts'],kind='stable')
    # Original channel schema is known; derive mapping from training impressions only.
    vocab=sorted(imp.loc[imp.uid.isin(train),'channel'].unique());assert len(vocab)==5
    assert set(imp.channel).issubset(vocab)
    groups=imp.groupby('uid',sort=True);eligible=np.array(list(groups.indices),dtype=np.int64)
    lengths=groups.size().to_numpy();L=CFG['seq_len'];channels=np.zeros((len(eligible),L),np.int16);ages=np.zeros((len(eligible),L),np.float32);n=np.minimum(lengths,L).astype(np.int16)
    ci=imp.channel.map({c:i+1 for i,c in enumerate(vocab)}).to_numpy();a=((CUTOFF-imp.ts).dt.total_seconds()/3600).to_numpy(np.float32)
    for i,idx in enumerate(groups.indices.values()):
        idx=idx[-L:];channels[i,:len(idx)]=ci[idx];ages[i,:len(idx)]=a[idx]
    y=np.isin(eligible,list(future)).astype(np.int64);ids={'train':np.flatnonzero(np.isin(eligible,train)),'val':np.flatnonzero(np.isin(eligible,val))}
    assert sum(map(len,ids.values()))==len(y) and all(len(np.unique(y[v]))==2 for v in ids.values())
    audit=dict(dataset_sha256=actual,cutoff=CUTOFF.isoformat(),end=END.isoformat(),protocol='fixed landmark, pre-cutoff impressions only; exclude prior converters; future conversion through July 31; original development fold 1',channel_vocab=vocab,raw_duplicates_retained=True,early_converting_dev_users=len(early),excluded_no_eligible_history=int(len(dev)-len(early)-len(eligible)),split={k:dict(journeys=len(v),positives=int(y[v].sum()),prevalence=float(y[v].mean()),mean_retained_length=float(n[v].mean()),multi_touch=int((n[v]>=2).sum()),three_plus=int((n[v]>=3).sum()),truncated=int((lengths[v]>L).sum())) for k,v in ids.items()},holdout_users=len(hold),holdout_scored=False,split_hashes={k:hashlib.sha256(eligible[v].tobytes()).hexdigest() for k,v in ids.items()},config=CFG)
    print(json.dumps(audit,indent=2),flush=True)
    return dict(channels=channels,ages=ages,n=n,y=y,ids=ids,eligible=eligible,audit=audit)

def a04_batch(data,ids,device='cpu',drop_channel=None):
    c=data['channels'][ids].copy();age=data['ages'][ids].copy()
    if drop_channel is not None:
        # Remove every occurrence of a selected channel, retaining the original observation cutoff.
        for i in range(len(ids)):
            keep=(c[i]>0)&(c[i]!=drop_channel);cc=c[i,keep].copy();aa=age[i,keep].copy();c[i]=0;age[i]=0;c[i,:len(cc)]=cc;age[i,:len(aa)]=aa
    valid=c>0;n=valid.sum(1);width=max(1,int(n.max()));c=c[:,:width];age=age[:,:width];valid=valid[:,:width]
    one=np.eye(6,dtype=np.float32)[c][...,1:];gap=np.zeros_like(age);gap[:,1:]=np.maximum(age[:,:-1]-age[:,1:],0)*valid[:,1:]
    counts=one.sum(1);recent=np.where(n>0,age[np.arange(len(ids)),np.maximum(n-1,0)],0);duration=np.where(n>0,age[:,0]-recent,0)
    stats=np.column_stack([np.log1p(counts),np.log1p(n),np.log1p(recent),np.log1p(duration),np.log1p(gap.sum(1)/np.maximum(n-1,1)),(counts>0).sum(1)/5]).astype(np.float32)
    return {k:torch.as_tensor(v,device=device) for k,v in dict(channels=one,conversion=np.zeros_like(age),age=age,gap=gap,valid=valid,stats=stats).items()}

def a04_metrics(y,z):
    assert np.isfinite(z).all() and len(np.unique(y))==2
    return dict(auc=float(roc_auc_score(y,z)),ap=float(average_precision_score(y,z)),logloss=float(log_loss(y,expit(z.astype(np.float64)),labels=[0,1])))

@torch.inference_mode()
def a04_predict(m,data,ids,batch,device,drop_channel=None):
    m.eval();return np.concatenate([m(a04_batch(data,ids[i:i+batch],device,drop_channel)).cpu().numpy() for i in range(0,len(ids),batch)])

def a04_run():
    root=Path(globals().get('A04_ROOT','/content/drive/MyDrive/TRACE_LK_ABLATION'));path=root/'attribution_data.csv';device='cuda' if torch.cuda.is_available() else 'cpu';batch=int(globals().get('A04_BATCH',256));epochs=int(globals().get('A04_EPOCHS',6));mode=globals().get('A04_MODE','audit');torch.manual_seed(SEED);np.random.seed(SEED)
    if device=='cpu': torch.set_num_threads(min(8,os.cpu_count() or 1))
    data=a04_prepare(path);tr=data['ids']['train'];va=data['ids']['val'];y=data['y'];print('Device:',device,'batch:',batch,'epochs:',epochs,'mode:',mode,flush=True)
    out=root/'mta_landmark_v1';out.mkdir(parents=True,exist_ok=True);protocol=dict(data['audit'],epochs=epochs,batch=batch,seed=SEED,lr=.0003,weight_decay=.01,selection='maximum validation AP',architecture_sha256=hashlib.sha256(ARCH.encode()).hexdigest());p=out/'protocol.json';text=json.dumps(protocol,sort_keys=True,indent=2)
    if mode=='audit':
        m=a04_model(device=device);b=a04_batch(data,tr[:batch],device);t=time.monotonic();m(b).mean().backward();print('Single training batch forward/backward seconds:',time.monotonic()-t,'parameters:',sum(x.numel() for x in m.parameters()));return data['audit']
    if p.exists(): assert p.read_text()==text,'Protocol changed; use a new output directory or restore original settings.'
    else: p.write_text(text)
    ck=out/'best.pt'
    if mode=='train':
        assert not ck.exists(),'Checkpoint exists; use sensitivity mode or move the previous run directory.'
        m=a04_model(device=device);opt=torch.optim.AdamW(m.parameters(),lr=.0003,weight_decay=.01);rng=np.random.default_rng(SEED);best=-1;hist=[]
        for e in range(1,epochs+1):
            start=time.monotonic();m.train();order=rng.permutation(tr);total=0.
            for i in range(0,len(order),batch):
                ix=order[i:i+batch];target=torch.as_tensor(y[ix],dtype=torch.float32,device=device);opt.zero_grad(set_to_none=True);z=m(a04_batch(data,ix,device));loss=F.binary_cross_entropy_with_logits(z,target);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();total+=float(loss.detach())*len(ix)
            z=a04_predict(m,data,va,batch,device);row=dict(epoch=e,train_loss=total/len(tr),seconds=time.monotonic()-start,**a04_metrics(y[va],z));hist.append(row);print(row,flush=True);pd.DataFrame(hist).to_csv(out/'training_history.csv',index=False)
            if row['ap']>best:
                best=row['ap'];tmp=out/'best.tmp';torch.save(dict(model={k:v.detach().cpu() for k,v in m.state_dict().items()},epoch=e,metrics={k:row[k] for k in ('auc','ap','logloss')},protocol_sha=a04_sha(p)),tmp);os.replace(tmp,ck);np.save(out/'best_validation_logits.npy',z)
        print('TRAINING COMPLETE:',ck,'SHA256:',a04_sha(ck),flush=True);return pd.DataFrame(hist)
    if mode!='sensitivity': raise ValueError('A04_MODE must be audit, train or sensitivity')
    saved=torch.load(ck,map_location='cpu',weights_only=True);assert saved['protocol_sha']==a04_sha(p);rows=[];sub=data['n'][va]>=2
    run=out/('sensitivity_'+time.strftime('%Y%m%d_%H%M%S'));run.mkdir(exist_ok=False);np.save(run/'validation_user_indices.npy',data['eligible'][va]);np.save(run/'labels.npy',y[va]);print('Checkpoint:',a04_sha(ck),'selected epoch:',saved['epoch'],flush=True)
    for j,v in enumerate(VARIANTS):
        m=a04_model(v,saved['model'],device);t=time.monotonic();z=a04_predict(m,data,va,batch,device);row=dict(variant=v,journeys=len(va),positives=int(y[va].sum()),seconds=time.monotonic()-t,**a04_metrics(y[va],z))
        if len(np.unique(y[va][sub]))==2: row.update({'multi_'+k:val for k,val in a04_metrics(y[va][sub],z[sub]).items()})
        if j==0:
            assert abs(row['auc']-saved['metrics']['auc'])<.0005 and abs(row['ap']-saved['metrics']['ap'])<.001, 'Reference mismatch'
            # Attribution-oriented diagnostic: signed logit change when each channel is removed.
            effects=np.stack([z-a04_predict(m,data,va,batch,device,drop_channel=c) for c in range(1,6)],1);np.save(run/'full_channel_removal_logit_effects.npy',effects)
            pd.DataFrame([dict(channel=ch,exposed_journeys=int(mask.sum()),mean_signed_logit_change=float(effects[mask,c].mean()) if mask.any() else None,mean_absolute_logit_change=float(np.abs(effects[mask,c]).mean()) if mask.any() else None) for c,ch in enumerate(data['audit']['channel_vocab']) for mask in [(data['channels'][va]==c+1).any(1)]]).to_csv(run/'full_channel_removal_summary.csv',index=False)
        base=rows[0] if rows else row
        for k in ('auc','ap','logloss'):row['delta_'+k]=row[k]-base[k]
        rows.append(row);np.save(run/f'logits_{j:02d}.npy',z);pd.DataFrame(rows).to_csv(run/'component_sensitivity.csv',index=False);print(row,flush=True)
    print('COMPLETE — validation only, frozen component interventions:',run);return pd.DataFrame(rows)

if not globals().get('A04_DEFINE_ONLY',False):
    A04_RESULTS=a04_run()
