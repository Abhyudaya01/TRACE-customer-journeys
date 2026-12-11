"""A07: matched-capacity, independently retrained Criteo MTA architecture controls.
Uses the original A03/06 cohort and original TRACE tokenizer/relational block/batch source.
No test predictions; no checkpoint warm-start; no causal claims.
Set A07_ROOT, A07_TRAIN_N, A07_VAL_N, A07_EPOCHS, A07_BATCH, A07_SEED, A07_DEVICE before exec.
Run with A07_DEFINE_ONLY=True to import functions without training.
"""
import os, math, time, json, hashlib, gc, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import expit
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss
from sklearn.model_selection import train_test_split

HASH_BINS=8192
STAT_DIM=15

class RelationalBlock(nn.Module):

    def __init__(
        self,d,h,p,
        relational=True,
        heterogeneous=True
    ):

        super().__init__()
        assert d%h==0

        self.h=h
        self.dh=d//h
        self.p=p
        self.relational=relational
        self.heterogeneous=heterogeneous

        self.n1=nn.LayerNorm(d)
        self.n2=nn.LayerNorm(d)

        self.qkv=nn.Linear(d,3*d)
        self.out=nn.Linear(d,d)

        self.time=nn.Embedding(32,h)
        nn.init.zeros_(self.time.weight)

        self.decay=nn.Parameter(
            torch.full((h,),-2.)
        )

        self.repeat=nn.Parameter(
            torch.zeros(h)
        )

        self.condition=nn.Linear(d,2*h)

        nn.init.zeros_(self.condition.weight)
        nn.init.zeros_(self.condition.bias)

        self.up=nn.Linear(d,6*d)
        self.down=nn.Linear(3*d,d)
        self.drop=nn.Dropout(p)

    def forward(
        self,x,valid,age,
        buckets,repeated,context
    ):

        B,L,D=x.shape

        q,k,v=(
            self.qkv(self.n1(x))
            .reshape(B,L,3,self.h,self.dh)
            .permute(2,0,3,1,4)
            .unbind(0)
        )

        if self.relational:

            if self.heterogeneous:

                decay,repeat=(
                    self.condition(context)
                    .float().chunk(2,-1)
                )

            else:
                decay,repeat=0.,0.

            decay=F.softplus(self.decay+decay)
            repeat=self.repeat+repeat

            bias=(
                self.time(buckets)
                .permute(0,3,1,2)
                +repeat.reshape(-1,self.h,1,1)
                *repeated[:,None]
            )

            bias=(
                bias
                -decay.reshape(-1,self.h,1,1)
                *torch.log1p(age)[:,None,None,:]
            )

            mask=bias.to(q.dtype).masked_fill(
                ~valid[:,None,None,:],
                float("-inf")
            )

        else:
            mask=valid[:,None,None,:]

        z=F.scaled_dot_product_attention(
            q,k,v,
            attn_mask=mask,
            dropout_p=self.p if self.training else 0.
        )

        x=x+self.drop(
            self.out(
                z.transpose(1,2).reshape(B,L,D)
            )
        )

        a,b=self.up(self.n2(x)).chunk(2,-1)

        return x+self.drop(
            self.down(a*F.silu(b))
        )

class Backbone(nn.Module):

    def __init__(self,cfg):

        super().__init__()

        d=cfg["d"]
        self.cfg=dict(cfg)

        self.camp=nn.Embedding(
            676,64,padding_idx=0
        )

        self.cat=nn.Embedding(
            9*(HASH_BINS+1),16
        )

        self.register_buffer(
            "offsets",
            torch.arange(9)*(HASH_BINS+1)
        )

        self.adapter=nn.Sequential(
            nn.Linear(64+9*16+4,d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d,d)
        )

        self.rank=nn.Embedding(129,d)

        self.cls=nn.Parameter(
            torch.randn(1,1,d)*.02
        )

        self.context=nn.Sequential(
            nn.Linear(STAT_DIM,d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d,d)
        )

        self.blocks=nn.ModuleList([
            RelationalBlock(
                d,cfg["h"],cfg["dropout"],
                cfg["relational"],
                cfg["heterogeneous"]
            )
            for _ in range(cfg["layers"])
        ])

        self.engage=nn.Sequential(
            nn.Linear(2*d+1,d),
            nn.LayerNorm(d),
            nn.GELU()
        )

        self.sequence=nn.Sequential(
            nn.Linear(2*d,d),
            nn.LayerNorm(d),
            nn.GELU()
        )

        self.fusion=nn.Linear(3*d,3)
        self.norm=nn.LayerNorm(d)
        self.drop=nn.Dropout(cfg["dropout"])

    def forward(self,b):

        c=b["campaign"]
        age=b["age"]
        valid=b["valid"]

        B,L=c.shape

        cat=self.cat(
            b["cats"]+self.offsets
        ).flatten(-2)

        num=torch.stack([
            b["click"],
            torch.log1p(b["cost"]*1e6),
            torch.log1p(age),
            torch.log1p(b["gap"])
        ],-1)

        rank=(
            valid.sum(1,keepdim=True)
            -torch.arange(
                L,device=c.device
            )[None,:]
        ).clamp(0,128)

        x=self.drop(
            self.adapter(
                torch.cat([
                    self.camp(c),cat,num
                ],-1)
            )+self.rank(rank)
        )

        context=(
            self.context(b["stats"])
            if self.cfg["summary"]
            else torch.zeros(
                B,x.shape[-1],
                device=x.device,
                dtype=x.dtype
            )
        )

        z=torch.cat([
            self.cls.expand(B,-1,-1)
            .to(x.dtype),
            x
        ],1)

        cp=F.pad(c,(1,0))
        ap=F.pad(age,(1,0))
        vp=F.pad(valid,(1,0),value=True)

        delta=ap[:,:,None]-ap[:,None,:]

        buckets=(
            torch.log2(
                1+delta.abs()*60
            ).floor().long().clamp(0,15)
            +16*(delta<0).long()
        )

        repeated=(
            (cp[:,:,None]==cp[:,None,:])
            &(cp[:,:,None]>0)
        )

        for block in self.blocks:

            z=block(
                z,vp,ap,buckets,
                repeated,context
            )

        tokens=z[:,1:]

        exposure=(
            (tokens*valid[:,:,None]).sum(1)
            /valid.sum(1,keepdim=True).clamp_min(1)
        )

        clicked=valid&(b["click"]>0)

        engaged=(
            (tokens*clicked[:,:,None]).sum(1)
            /clicked.sum(1,keepdim=True).clamp_min(1)
        )

        eng=self.engage(
            torch.cat([
                exposure,
                engaged,
                torch.log1p(
                    clicked.sum(1,keepdim=True).float()
                )
            ],1)
        )

        seq=self.sequence(
            torch.cat([z[:,0],exposure],1)
        )

        weights=self.fusion(
            torch.cat([seq,eng,context],1)
        ).float()

        if not self.cfg["engagement"]:
            weights[:,1]=float("-inf")

        if not self.cfg["summary"]:
            weights[:,2]=float("-inf")

        weights=weights.softmax(-1).to(seq.dtype)

        return self.norm(
            (
                torch.stack([seq,eng,context],1)
                *weights[:,:,None]
            ).sum(1)
        )

class TRACE(nn.Module):

    def __init__(self,cfg):

        super().__init__()

        self.cfg=dict(cfg)

        d=cfg["d"]
        n=cfg["experts"]

        self.backbone=Backbone(cfg)

        self.experts=nn.ModuleList([
            nn.Sequential(
                nn.Linear(d,2*d),
                nn.GELU(),
                nn.Dropout(cfg["dropout"]),
                nn.Linear(2*d,d)
            )
            for _ in range(n)
        ])

        self.gates=nn.ModuleList([
            nn.Linear(d,n) for _ in range(2)
        ])

        self.conv=nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d,1)
        )

        self.activity=nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d,1)
        )

        self.campaign=nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d,675)
        )

    def forward(self,b):

        z=self.backbone(b)

        ex=torch.stack([
            e(z) for e in self.experts
        ],1)

        g=torch.stack([
            gate(z).float().softmax(-1)
            for gate in self.gates
        ],1)

        task=z[:,None]+torch.einsum(
            "btn,bnd->btd",
            g.to(ex.dtype),ex
        )

        return (
            self.conv(task[:,0])
                .squeeze(-1).float(),
            self.activity(task[:,1])
                .squeeze(-1).float(),
            self.campaign(task[:,1]).float(),
            g
        )

BATCH_SOURCE = 'def mta_batch(ids,use_click):\n\n    a=j_start[ids]\n    b=j_stop[ids]\n\n    length=b-a\n\n    assert length.min()>=3\n    assert length.max()<=20\n\n    width=int(length.max())\n\n    offsets=np.arange(width)[None,:]\n\n    valid=offsets<length[:,None]\n\n    idx=np.where(\n        valid,\n        a[:,None]+offsets,\n        0\n    )\n\n    # Observation boundary defined exclusively\n    # from the supplied impression sequence.\n\n    cutoff=event_ts[b-1].astype(np.int64)+1\n\n    age=np.where(\n        valid,\n        (cutoff[:,None]-event_ts[idx])/3600.,\n        0\n    ).astype(np.float32)\n\n    assert (age[valid]>0).all()\n\n    gap=np.zeros_like(age)\n\n    gap[:,1:]=(\n        np.maximum(\n            age[:,:-1]-age[:,1:],0\n        )*valid[:,1:]\n    )\n\n    campaign=np.where(\n        valid,event_campaign[idx],0\n    ).astype(np.int64)\n\n    cats=np.where(\n        valid[:,:,None],\n        event_cats[idx],\n        0\n    ).astype(np.int64)\n\n    if use_click:\n\n        click=np.where(\n            valid,event_click[idx],0\n        ).astype(np.float32)\n\n    else:\n\n        click=np.zeros_like(age)\n\n    # Cost is excluded from both arms.\n    cost=np.zeros_like(age)\n\n    recent12=(\n        valid&(age<=12)\n    ).sum(1)\n\n    recent48=(\n        valid&(age<=48)\n    ).sum(1)\n\n    recent168=(\n        valid&(age<=168)\n    ).sum(1)\n\n    total_click=click.sum(1)\n\n    recent_click=(\n        click*(valid&(age<=48))\n    ).sum(1)\n\n    last_age=(\n        cutoff-event_ts[b-1]\n    )/3600.\n\n    first_age=(\n        cutoff-event_ts[a]\n    )/3600.\n\n    phase=2*np.pi*(cutoff%86400)/86400.\n\n    stats=np.column_stack([\n        np.log1p(length),\n        np.log1p(last_age),\n        np.log1p(first_age),\n        np.log1p(recent12),\n        np.log1p(recent48),\n        np.log1p(recent168),\n        np.log1p(total_click),\n        np.log1p(recent_click),\n        np.zeros(len(ids)),\n        np.zeros(len(ids)),\n        np.zeros(len(ids)),\n        np.sin(phase),\n        np.cos(phase),\n        total_click/length,\n        np.log1p(cutoff/86400.)\n    ]).astype(np.float32)\n\n    arrays=dict(\n        campaign=campaign,\n        cats=cats,\n        age=age,\n        gap=gap,\n        click=click,\n        cost=cost,\n        valid=valid,\n        stats=stats\n    )\n\n    return {\n        k:torch.as_tensor(\n            np.ascontiguousarray(v),\n            device=DEVICE\n        )\n        for k,v in arrays.items()\n    }'

# Plain attention and fixed-relational controls use exactly the original token
# encoder, positional rank embedding, attention/GLU blocks and sequence pooling.
# Full TRACE uses the original Backbone unmodified. The reduced backbone removes
# the three representation branches and disables context-conditioned relations.
class SequenceBackbone(Backbone):
    def __init__(self,cfg):
        super().__init__(cfg)
        del self.context, self.engage, self.fusion
        for block in self.blocks:
            del block.condition
            if not cfg['relational']:
                del block.time, block.decay, block.repeat

    def forward(self,b):
        c,age,valid=b['campaign'],b['age'],b['valid']
        B,L=c.shape
        cat=self.cat(b['cats']+self.offsets).flatten(-2)
        num=torch.stack([b['click'],torch.log1p(b['cost']*1e6),torch.log1p(age),torch.log1p(b['gap'])],-1)
        rank=(valid.sum(1,keepdim=True)-torch.arange(L,device=c.device)[None,:]).clamp(0,128)
        x=self.drop(self.adapter(torch.cat([self.camp(c),cat,num],-1))+self.rank(rank))
        z=torch.cat([self.cls.expand(B,-1,-1).to(x.dtype),x],1)
        cp=F.pad(c,(1,0)); ap=F.pad(age,(1,0)); vp=F.pad(valid,(1,0),value=True)
        delta=ap[:,:,None]-ap[:,None,:]
        buckets=torch.log2(1+delta.abs()*60).floor().long().clamp(0,15)+16*(delta<0).long()
        repeated=(cp[:,:,None]==cp[:,None,:])&(cp[:,:,None]>0)
        for block in self.blocks:
            z=block(z,vp,ap,buckets,repeated,None)
        exposure=(z[:,1:]*valid[:,:,None]).sum(1)/valid.sum(1,keepdim=True).clamp_min(1)
        return self.norm(self.sequence(torch.cat([z[:,0],exposure],1)))

VARIANTS=('Plain Transformer','Temporal-relational Transformer','TRACE w/o representation branches','TRACE')
CFG=dict(d=256,h=8,layers=4,dropout=.10,experts=4,relational=True,heterogeneous=True,summary=True,engagement=True,seq_len=20)

class ConversionModel(nn.Module):
    def __init__(self,variant,cfg,width):
        super().__init__()
        self.variant=variant
        self.cfg=dict(cfg)
        d=cfg['d']; n=cfg['experts']; p=cfg['dropout']
        self.routed=variant in VARIANTS[2:]
        if variant=='TRACE':
            self.backbone=Backbone(cfg)
        else:
            reduced=dict(cfg,relational=variant!='Plain Transformer',heterogeneous=False,summary=False,engagement=False)
            self.backbone=SequenceBackbone(reduced)
        def mlp(): return nn.Sequential(nn.Linear(d,width),nn.GELU(),nn.Dropout(p),nn.Linear(width,d))
        if self.routed:
            self.experts=nn.ModuleList([mlp() for _ in range(n)])
            self.gate=nn.Linear(d,n)
        else:
            self.dense=mlp()
        self.conv=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,1))

    def forward(self,b):
        z=self.backbone(b)
        if self.routed:
            ex=torch.stack([e(z) for e in self.experts],1)
            g=self.gate(z).float().softmax(-1).to(ex.dtype)
            z=z+torch.einsum('bn,bnd->bd',g,ex)
        else:
            z=z+self.dense(z)
        return self.conv(z).squeeze(-1).float()

def count(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)
def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def make_model(variant,cfg,seed):
    # Count conversion-only full TRACE, excluding the unused campaign/activity heads.
    seed_all(seed)
    ref=ConversionModel('TRACE',cfg,2*cfg['d']); target=count(ref)
    if variant=='TRACE': return ref,2*cfg['d'],target
    del ref
    seed_all(seed)
    trial=ConversionModel(variant,cfg,1); small=count(trial); del trial
    slope=(2*cfg['d']+1)*(cfg['experts'] if variant==VARIANTS[2] else 1)
    width=max(1,1+round((target-small)/slope))
    seed_all(seed)
    model=ConversionModel(variant,cfg,width)
    assert abs(count(model)-target)/target<.001
    return model,width,target

def sha_file(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()

def sha_ids(ids): return hashlib.sha256(np.asarray(ids,dtype=np.int64).tobytes()).hexdigest()

def load_data(root,device):
    folder=Path(root)/'criteo'
    def arr(name): return np.load(folder/f'benchmark_{name}.npy',mmap_mode='r',allow_pickle=False)
    ns=dict(np=np,torch=torch,DEVICE=device)
    for k,name in [('event_ts','event_ts'),('event_campaign','event_campaign'),('event_cats','event_cats'),('event_click','event_click'),('j_start','journey_start'),('j_stop','journey_stop'),('j_length','journey_length'),('j_y','journey_y')]: ns[k]=arr(name)
    y=ns['j_y']; uid=arr('journey_uid'); hard=arr('all_clicked').astype(bool)
    assert len(y)==866914 and int(y.sum())==55930 and len(ns['event_ts'])==3713264
    assert np.array_equal(ns['j_stop']-ns['j_start'],ns['j_length'])
    assert ns['j_length'].min()>=3 and ns['j_length'].max()<=20
    split_path=folder/'user_disjoint_splits.npz'
    with np.load(split_path,allow_pickle=False) as s: tr,va,te=[np.array(s[k],dtype=np.int64) for k in ('train','val','test')]
    assert (len(tr),len(va),len(te))==(606844,86685,173385)
    assert np.unique(np.concatenate([tr,va,te])).size==len(y)
    for a,b in [(tr,va),(tr,te),(va,te)]: assert np.intersect1d(uid[a],uid[b]).size==0
    assert int(y[va].sum())==5534
    exec(compile(BATCH_SOURCE,'original_criteo_mta_batch','exec'),ns)
    return tr,va,y,hard,lambda ids:ns['mta_batch'](ids,False),sha_file(split_path)

def subset(ids,y,n,seed):
    if n is None or n>=len(ids): return np.sort(ids)
    assert n>0
    selected,_=train_test_split(ids,train_size=n,random_state=seed,stratify=y[ids])
    return np.sort(selected)

def metrics(y,z):
    assert len(y)==len(z) and np.isfinite(z).all() and np.unique(y).size==2
    return dict(auc=float(roc_auc_score(y,z)),ap=float(average_precision_score(y,z)),logloss=float(log_loss(y,expit(z.astype(np.float64)),labels=[0,1])))

def atomic_json(path,data):
    temp=path.with_suffix(path.suffix+'.tmp'); temp.write_text(json.dumps(data,indent=2)); os.replace(temp,path)

def atomic_save(path,state):
    temp=path.with_suffix(path.suffix+'.tmp'); torch.save(state,temp); os.replace(temp,path)

@torch.inference_mode()
def evaluate(model,ids,y,hard,batchfn,batch):
    model.eval(); parts=[]
    for i in range(0,len(ids),batch):
        # FP32 for all models, including those trained with BF16.
        parts.append(model(batchfn(ids[i:i+batch])).cpu().numpy())
    z=np.concatenate(parts); result=metrics(y[ids],z)
    h=hard[ids]
    if np.unique(y[ids][h]).size==2:
        result.update({'hard_'+k:v for k,v in metrics(y[ids][h],z[h]).items()})
    return result,z

def run():
    root=Path(globals().get('A07_ROOT','/content/drive/MyDrive/TRACE_MTA_ABLATION'))
    device=torch.device(globals().get('A07_DEVICE','cuda' if torch.cuda.is_available() else 'cpu'))
    if device.type=='cuda': assert torch.cuda.is_available()
    seed=int(globals().get('A07_SEED',4601))
    epochs=int(globals().get('A07_EPOCHS',3)); batch=int(globals().get('A07_BATCH',256))
    train_n=int(globals().get('A07_TRAIN_N',65536)); val_n=int(globals().get('A07_VAL_N',16384))
    assert epochs>0 and batch>0 and train_n>0 and val_n>0
    torch.set_num_threads(min(8,os.cpu_count() or 2))
    torch.set_float32_matmul_precision('highest')
    if device.type=='cuda': torch.backends.cuda.matmul.allow_tf32=False
    use_bf16=device.type=='cuda' and torch.cuda.is_bf16_supported()
    # On T4 use FP32, avoiding fp16 overflow and ensuring identical precision.
    tr0,va0,y,hard,batchfn,split_sha=load_data(root,device)
    tr=subset(tr0,y,train_n,seed); va=subset(va0,y,val_n,seed+1)
    cfg=dict(CFG)
    protocol=dict(dataset='Criteo raw attribution, original A03 cohort',cohort='866914 journeys; user-disjoint split',train_n=len(tr),val_n=len(va),train_positive=int(y[tr].sum()),val_positive=int(y[va].sum()),train_ids_sha256=sha_ids(tr),val_ids_sha256=sha_ids(va),split_file_sha256=split_sha,seed=seed,epochs=epochs,batch=batch,config=cfg,training_dtype='BF16 autocast' if use_bf16 else 'FP32',validation_dtype='FP32',device=str(device),optimizer='AdamW lr=3e-4 wd=.01 clip=1; warmup cosine',objective='unweighted binary cross entropy',selection='fixed final epoch (no best-metric cherry-picking)',test_inference=False,click_inputs=False,cost_inputs=False,variants=list(VARIANTS),parameter_matching='adjust dense or expert hidden widths; identical encoder d/h/layers',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest() if '__file__' in globals() and Path(__file__).is_file() else None)
    key=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()[:12]
    out=root/'retrained_architecture_ablation'/key; out.mkdir(parents=True,exist_ok=True)
    pp=out/'protocol.json'
    if pp.exists(): assert json.loads(pp.read_text())==protocol
    else: atomic_json(pp,protocol)
    np.save(out/'train_ids.npy',tr); np.save(out/'validation_ids.npy',va)
    print(json.dumps(protocol,indent=2),flush=True)
    print('OUTPUT:',out,flush=True)
    probe=batchfn(tr[:min(batch,32)])
    assert probe['click'].count_nonzero().item()==0 and probe['cost'].count_nonzero().item()==0
    assert probe['stats'][:,[6,7,13]].count_nonzero().item()==0
    # Smoke all four before spending compute, including finite gradients.
    for variant in VARIANTS:
        m,width,target=make_model(variant,cfg,seed); m=m.to(device)
        m.train(); z=m(probe); assert z.shape==(len(probe['click']),) and torch.isfinite(z).all()
        z.mean().backward(); assert all(torch.isfinite(p.grad).all().item() for p in m.parameters() if p.grad is not None)
        inactive=[n for n,p in m.named_parameters() if p.requires_grad and p.grad is None]
        assert not inactive, (variant,inactive)
        print('SMOKE PASSED',variant,'parameters',count(m),'head width',width,'difference %',100*(count(m)/target-1),flush=True)
        del m,z; gc.collect()
        if device.type=='cuda': torch.cuda.empty_cache()
    del probe
    rows=[]; steps=math.ceil(len(tr)/batch); total_steps=epochs*steps; warmup=min(200,max(1,int(.1*total_steps)))
    for vi,variant in enumerate(VARIANTS):
        result_path=out/f'{vi:02d}_result.json'; state_path=out/f'{vi:02d}_last.pt'; hist_path=out/f'{vi:02d}_history.json'
        if result_path.exists():
            row=json.loads(result_path.read_text()); rows.append(row); print('RESTORED RESULT',row,flush=True); continue
        model,width,target=make_model(variant,cfg,seed); model=model.to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01,fused=device.type=='cuda')
        start_epoch=1; history=[]
        if state_path.exists():
            state=torch.load(state_path,map_location='cpu',weights_only=True)
            assert state['protocol_key']==key and state['variant']==variant
            model.load_state_dict(state['model'],strict=True); opt.load_state_dict(state['optimizer'])
            start_epoch=state['epoch']+1; history=state['history']; del state
            print('RESUMED',variant,'epoch',start_epoch,flush=True)
        for epoch in range(start_epoch,epochs+1):
            seed_all(seed+epoch)  # Same epoch-specific RNG on resumed runs.
            order=np.random.default_rng(seed+epoch).permutation(tr)
            model.train(); loss_sum=0.; seen=0; started=time.monotonic()
            for step,i in enumerate(range(0,len(order),batch),1):
                ids=np.sort(order[i:i+batch]); x=batchfn(ids)
                yy=torch.as_tensor(y[ids],device=device,dtype=torch.float32)
                g=(epoch-1)*steps+step
                scale=g/warmup if g<=warmup else .1+.9*.5*(1+math.cos(math.pi*(g-warmup)/max(1,total_steps-warmup)))
                for pg in opt.param_groups: pg['lr']=3e-4*scale
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=use_bf16): z=model(x)
                loss=F.binary_cross_entropy_with_logits(z,yy); assert torch.isfinite(loss)
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True); opt.step()
                loss_sum+=float(loss.detach())*len(ids);seen+=len(ids)
                if step%50==0 or step==steps: print(f'{variant} | epoch {epoch}/{epochs} | {step}/{steps} | loss {loss_sum/seen:.5f} | {seen/(time.monotonic()-started):.1f} journeys/s',flush=True)
            assert seen==len(tr)
            row=dict(epoch=epoch,train_loss=loss_sum/seen,train_seconds=time.monotonic()-started,train_examples=seen)
            history.append(row)
            atomic_save(state_path,dict(protocol_key=key,variant=variant,epoch=epoch,model=model.state_dict(),optimizer=opt.state_dict(),history=history))
            atomic_json(hist_path,history)
            print('EPOCH SAVED',variant,row,flush=True)
        started=time.monotonic(); result,z=evaluate(model,va,y,hard,batchfn,batch)
        np.save(out/f'{vi:02d}_val_logits.npy',z)
        row=dict(architecture=variant,parameters=count(model),head_width=width,train_n=len(tr),val_n=len(va),epochs=epochs,train_seconds=sum(h['train_seconds'] for h in history),val_seconds=time.monotonic()-started,**result)
        atomic_json(result_path,row); rows.append(row)
        pd.DataFrame(rows).to_csv(out/'architecture_ablation.csv',index=False)
        print('VALIDATION COMPLETE',row,flush=True)
        del model,opt,z;gc.collect()
        if device.type=='cuda': torch.cuda.empty_cache()
    df=pd.DataFrame(rows); ref=df.loc[df.architecture=='TRACE'].iloc[0]
    for metric in ('auc','ap','logloss','hard_auc','hard_ap','hard_logloss'):
        if metric in df: df['delta_'+metric]=df[metric]-ref[metric]
    df.to_csv(out/'architecture_ablation.csv',index=False)
    print('COMPLETE — independent training; validation only; fixed final epoch:',out,flush=True)
    print(df.to_string(index=False),flush=True)
    return df

if not globals().get('A07_DEFINE_ONLY',False):
    A07_RESULTS=run()
