"""New, controlled frozen-core transfer experiment; not historical benchmark replay."""
import argparse, hashlib, json, random, gc
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from trace_core import Backbone
from rr_collator import RRCollator

NAMES=['full_recovered_223712_best.pt','supervised_best.pt','jepa_finetune_best.pt']
CAMPAIGN_SHA='744052ed9d2ce96e84a202f36ca259327222ddf3de5cb94690425e7b062099f5'
RR_SHA='faf582aefcd512ed80eedf89bc68ae7374dd5c3b54a2edbbf9773dc5e759fa9c'
CFG=dict(d=256,h=8,layers=4,dropout=.1,relational=True,heterogeneous=True,summary=True,engagement=True)

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for x in iter(lambda:f.read(8<<20),b''): h.update(x)
    return h.hexdigest()
def seed(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
def write(p,d):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False));tmp.replace(p)
def cpu_state(m):return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
def fingerprint(m):
    h=hashlib.sha256()
    for k,v in sorted(m.state_dict().items()):
        h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

class Transfer(nn.Module):
    """Source backbone minus domain-specific vocabulary; new domain adapters and heads."""
    def __init__(self,n_tokens,n_classes,task,source=None):
        super().__init__(); self.task=task; self.n_tokens=n_tokens;self.n_classes=n_classes
        self.core=Backbone(CFG)
        # Never identify a target channel or item with a Criteo campaign ID.
        del self.core.camp,self.core.cat
        del self.core.offsets
        if source is not None:
            ck=torch.load(source,map_location='cpu',weights_only=True)
            config=ck.get('config',ck.get('cfg'))
            if not isinstance(config,dict):raise ValueError(f'{source}: missing source architecture config')
            for k in ('d','h','layers','relational','heterogeneous','summary','engagement'):
                if config.get(k)!=CFG[k]:raise ValueError(f'{source}: incompatible {k}: {config.get(k)}')
            if 'model' in ck: state={k.removeprefix('backbone.'):v for k,v in ck['model'].items() if k.startswith('backbone.')}
            elif 'backbone' in ck:state=ck['backbone']
            else:raise ValueError('Unsupported checkpoint container; require model or backbone')
            expected=self.core.state_dict()
            allowed={'camp.weight','cat.weight','offsets'}
            if set(state)-set(expected)-allowed or set(expected)-set(state):raise ValueError('Nonmatching source core keys')
            self.core.load_state_dict({k:state[k] for k in expected},strict=True)
            del ck,state
        self.core.requires_grad_(False).eval()
        # All candidates receive the same newly initialized trainable modules.
        self.token=nn.Embedding(n_tokens,64,padding_idx=0)
        self.behavior=nn.Embedding(4,64,padding_idx=0)
        self.stats_adapter=nn.Linear(15,15)
        with torch.no_grad():self.stats_adapter.weight.copy_(torch.eye(15));self.stats_adapter.bias.zero_()
        d=CFG['d'];self.experts=nn.ModuleList([nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d)) for _ in range(4)])
        self.gates=nn.ModuleList([nn.Linear(d,4) for _ in range(2)])
        self.binary=nn.Linear(d,1) if task!='mbsr' else None
        self.channel=nn.Linear(d,n_classes) if task=='forecast' else None
        self.query=nn.Linear(d,64) if task=='mbsr' else None
        self.behavior_head=nn.Linear(d,3) if task=='mbsr' else None
    def train(self,mode=True):
        super().train(mode);self.core.eval();return self
    def forward(self,b):
        c=self.core;age=b['age'];v=b['valid'];B,L=v.shape
        tok=self.token(b['token'])+self.behavior(b['behavior'])
        numeric=torch.stack([b['engagement'],torch.zeros_like(age),torch.log1p(age),torch.log1p(b['gap'])],-1)
        rank=(v.sum(1,keepdim=True)-torch.arange(L,device=v.device)[None,:]).clamp(0,128)
        x=c.adapter(torch.cat([tok,tok.new_zeros(B,L,144),numeric],-1))+c.rank(rank)
        ctx=c.context(self.stats_adapter(b['stats']))
        z=torch.cat([c.cls.expand(B,-1,-1).to(x.dtype),x],1)
        ap=F.pad(age,(1,0));vp=F.pad(v,(1,0),value=True);cp=F.pad(b['relation'],(1,0));delta=ap[:,:,None]-ap[:,None,:]
        buckets=torch.log2(1+delta.abs()*60).floor().long().clamp(0,15)+16*(delta<0).long()
        repeat=(cp[:,:,None]==cp[:,None,:])&(cp[:,:,None]>0)
        for block in c.blocks:z=block(z,vp,ap,buckets,repeat,ctx)
        t=z[:,1:];exposure=(t*v[:,:,None]).sum(1)/v.sum(1,keepdim=True).clamp_min(1)
        clicked=v&(b['engagement']>0);engaged=(t*clicked[:,:,None]).sum(1)/clicked.sum(1,keepdim=True).clamp_min(1)
        eng=c.engage(torch.cat([exposure,engaged,torch.log1p(clicked.sum(1,keepdim=True).float())],1))
        seq=c.sequence(torch.cat([z[:,0],exposure],1));w=c.fusion(torch.cat([seq,eng,ctx],1)).float().softmax(-1).to(seq.dtype)
        z=c.norm((torch.stack([seq,eng,ctx],1)*w[:,:,None]).sum(1))
        ex=torch.stack([e(z) for e in self.experts],1);g=torch.stack([g(z).softmax(-1) for g in self.gates],1)
        task=z[:,None]+torch.einsum('btn,bnd->btd',g,ex)
        if self.task=='mbsr':return self.query(task[:,0]),self.behavior_head(task[:,1])
        return self.binary(task[:,0]).squeeze(1), self.channel(task[:,1]) if self.channel is not None else None

def sample(ids,n,rng):
    return np.sort(rng.choice(ids,min(n,len(ids)),replace=False))

class Attribution:
    """Public LK format: cookie,time,interaction,conversion,channel. UTC; impression-only input."""
    def __init__(self,path,task,train_n,val_n,test_n,seed_value,seq=32,landmark=None):
        self.task=task;self.seq=seq; self.data_hash=sha(path)
        d=pd.read_csv(path,usecols=['cookie','time','interaction','conversion','channel'])
        assert d.cookie.notna().all() and d.channel.notna().all()
        d['ts']=pd.to_datetime(d.time,utc=True,errors='raise').astype('datetime64[ns, UTC]').astype('int64')//10**9
        assert set(d.conversion.unique())<={0,1} and set(d.interaction.unique())<={'impression','conversion'}
        assert np.array_equal(d.conversion.eq(1),d.interaction.eq('conversion'))
        d=d.sort_values(['cookie','ts'],kind='stable');users=np.sort(d.cookie.unique());n=len(users)
        rng=np.random.default_rng(seed_value);perm=rng.permutation(n);a=int(.7*n);b=int(.85*n)
        roles=np.zeros(n,np.int8);roles[perm[a:b]]=1;roles[perm[b:]]=2
        d['uid']=np.searchsorted(users,d.cookie);imp=d[d.interaction.eq('impression')].copy();conv=d[d.conversion.eq(1)]
        channels=sorted(imp.loc[roles[imp.uid.to_numpy()]==0,'channel'].unique());self.channels=channels;self.n_classes=len(channels);self.n_tokens=len(channels)+2
        assert len(channels)>0
        self.uid=imp.uid.to_numpy(np.int64);self.ts=imp.ts.to_numpy(np.int64);self.tokens=imp.channel.map({v:i+2 for i,v in enumerate(channels)}).fillna(1).to_numpy(np.int64)
        self.relation=pd.factorize(imp.channel,sort=True)[0]+1
        self.origin=int(d.ts.min()//43200*43200);self.end=int(d.ts.max());self.stride=self.end-self.origin+43201
        self.keys=self.uid*self.stride+self.ts-self.origin;self.cvkeys=conv.uid.to_numpy(np.int64)*self.stride+conv.ts.to_numpy(np.int64)-self.origin
        self.splits={}; self.examples={}; self.info={'dataset_sha256':self.data_hash,'task':task,'channels':channels,'user_split':'70/15/15 seed '+str(seed_value),'history_length':seq,'origin_utc':str(pd.to_datetime(self.origin,unit='s',utc=True))}
        for i,(split,limit) in enumerate(zip(['train','val','test'],[train_n,val_n,test_n])):
            u=np.flatnonzero(roles==i)
            if task=='forecast':
                # Complete observed 12h windows; no labels outside the observation period.
                first=self.origin+43200 if int(d.ts.min())>self.origin else self.origin
                W=(self.end-first)//43200;assert W>1
                ix=sample(np.arange(len(u)*W,dtype=np.int64),limit,rng);uid=u[ix//W];cut=first+(ix%W)*43200;end=cut+43200
            else:
                cut0=int(pd.to_datetime(landmark,utc=True).timestamp()) if landmark else self.origin+int(.7*(self.end-self.origin))
                assert self.origin<cut0<self.end
                base=u*self.stride;past=np.searchsorted(self.cvkeys,base+cut0-self.origin)-np.searchsorted(self.cvkeys,base)
                hist=np.searchsorted(self.keys,base+cut0-self.origin)-np.searchsorted(self.keys,base)
                uid=sample(u[(past==0)&(hist>0)],limit,rng);cut=np.full(len(uid),cut0,np.int64);end=np.full(len(uid),self.end+1,np.int64);self.info['landmark_utc']=str(pd.to_datetime(cut0,unit='s',utc=True))
            base=uid*self.stride;lo=base+cut-self.origin;hi=base+end-self.origin
            y=(np.searchsorted(self.cvkeys,hi)-np.searchsorted(self.cvkeys,lo)>0).astype(np.float32)
            stop=np.searchsorted(self.keys,lo);start=np.maximum(np.searchsorted(self.keys,base),stop-seq)
            labels=np.zeros((len(uid),len(channels)),np.float32)
            if task=='forecast':
                nxt=np.searchsorted(self.keys,hi)
                for j,(st,en) in enumerate(zip(stop,nxt)):
                    ids=self.tokens[st:en];labels[j,ids[ids>=2]-2]=1
            self.examples[split]=(start,stop,cut,y,labels,uid); self.splits[split]=np.arange(len(uid))
            self.info[split]={'n':len(uid),'positives':int(y.sum()),'examples_sha256':hashlib.sha256(np.stack([uid,cut],1).tobytes()).hexdigest()}
            if len(np.unique(y))<2:raise ValueError(f'{split} has no positive or negative examples; increase sample')
    def batch(self,split,ids,device,omit=None):
        start,stop,cut,y,labels,uid=self.examples[split];s=start[ids];e=stop[ids];n=e-s
        offs=np.arange(self.seq)[None,:];v=offs<n[:,None];ix=np.where(v,s[:,None]+offs,0)
        if omit is not None:v=v&(offs!=omit)
        tok=np.where(v,self.tokens[ix],0);rel=np.where(v,self.relation[ix],0);ts=self.ts[ix]
        age=np.where(v,(cut[ids,None]-ts)/3600,0).astype(np.float32);gap=np.zeros_like(age)
        # Recompute gaps after removing a touchpoint, retaining the original cutoff.
        for j in range(len(ids)):
            k=np.flatnonzero(v[j]);gap[j,k[1:]]=np.diff(ts[j,k])/3600
        count=v.sum(1);den=np.maximum(count,1);unique=np.array([len(np.unique(rel[j,v[j]])) for j in range(len(ids))]);last=np.zeros(len(ids),np.float32)
        for j in range(len(ids)):
            k=np.flatnonzero(v[j]);last[j]=age[j,k[-1]] if len(k) else 0
        stats=np.stack([np.log1p(count),np.log1p(unique),np.log1p(age.max(1)),np.log1p(last),np.log1p(gap.sum(1)/np.maximum(count-1,1)),np.log1p(gap.max(1)),1-unique/den,*[np.zeros(len(ids)) for _ in range(8)]],1).astype(np.float32)
        assert (age>=0).all() and (gap>=0).all()
        x=dict(token=tok,relation=rel,behavior=np.zeros_like(tok),age=age,gap=gap,valid=v,engagement=np.zeros_like(age),stats=stats)
        return {k:torch.as_tensor(v,device=device) for k,v in x.items()},torch.as_tensor(y[ids],device=device),torch.as_tensor(labels[ids],device=device)

class Retail:
    def __init__(self,root,train_n,val_n,test_n,seed_value):
        root=Path(root);p=root/'protocol.json';assert sha(p)==RR_SHA,'Wrong RetailRocket cache protocol';pr=json.loads(p.read_text()); self.n_tokens=int(pr['n_training_items'])+2;self.n_classes=3
        keys=['history_stop','user_start','item','behavior','relation_id','timestamp','train_positions','val_positions','test_positions'];self.a={}
        for k in keys:
            f=root/(k+'.npy');assert sha(f)==pr['arrays'][k]['sha256'],k;self.a[k]=np.load(f,mmap_mode='r',allow_pickle=False)
        self.collate=RRCollator(self.a,25);rng=np.random.default_rng(seed_value);self.splits={};self.info={'protocol_sha256':RR_SHA,'task':'mbsr','candidate_catalog':self.n_tokens-2,'sequence_length':25}
        for split,n in zip(['train','val','test'],[train_n,val_n,test_n]):
            ids=sample(self.a[split+'_positions'],n,rng);self.splits[split]=ids;self.info[split]={'n':len(ids),'ids_sha256':hashlib.sha256(ids.tobytes()).hexdigest()}
    def batch(self,split,ids,device):
        d=self.collate(ids);x=d['inputs'];y=d['targets'];return {k:v.to(device) for k,v in dict(token=x['item'],relation=x['item_relation_id'],behavior=x['behavior'],age=x['age'],gap=x['gap'],valid=x['valid'],engagement=x['engagement'],stats=x['stats']).items()},y['item'].to(device),y['behavior'].to(device)

def batches(ids,batch):
    for i in range(0,len(ids),batch):yield ids[i:i+batch]
def metrics(y,p):return dict(ap=float(average_precision_score(y,p)),auc=float(roc_auc_score(y,p)))
@torch.no_grad()
def evaluate(m,data,split,batch,device):
    m.eval(); ys=[];ps=[];cs=[];ct=[];ranks=[];acc=[]
    for ids in batches(data.splits[split],batch):
        x,y,c=data.batch(split,ids,device);z,w=m(x)
        if m.task=='mbsr':
            known=y>=2;target=z.new_zeros(len(y));r=torch.ones_like(y)
            for start in range(2,m.n_tokens,4096):
                end=min(start+4096,m.n_tokens);hit=known&(y>=start)&(y<end)
                if hit.any():
                    item=torch.arange(start,end,device=device);scores=z@m.token(item).T;target[hit]=scores[hit,y[hit]-start]
            for start in range(2,m.n_tokens,4096):
                item=torch.arange(start,min(start+4096,m.n_tokens),device=device);scores=z@m.token(item).T
                # explicitly exclude target ID; ties sorted by ascending ID.
                r+=(((scores>target[:,None])|((scores==target[:,None])&(item[None,:]<y[:,None])))&(item[None,:]!=y[:,None])).sum(1)
            r=torch.where(known,r,torch.full_like(r,m.n_tokens+1));ranks.append(r.cpu().numpy());acc.append((w.argmax(1)==c).cpu().numpy());ys.append(known.cpu().numpy())
        else:
            ys.append(y.cpu().numpy());ps.append(z.cpu().numpy())
            if w is not None:cs.append(w.cpu().numpy());ct.append(c.cpu().numpy())
    if m.task=='mbsr':
        r=np.concatenate(ranks);known=np.concatenate(ys);inv=np.where(known,1/r,0);nd=np.where(known&(r<=10),1/np.log2(r+1),0)
        return dict(ndcg10=float(nd.mean()),hr10=float((known&(r<=10)).mean()),hr50=float((known&(r<=50)).mean()),ndcg50=float(np.where(known&(r<=50),1/np.log2(r+1),0).mean()),mrr=float(inv.mean()),behavior_accuracy=float(np.concatenate(acc).mean()))
    out=metrics(np.concatenate(ys),np.concatenate(ps))
    if cs:
        c=np.concatenate(ct);w=np.concatenate(cs);cols=[i for i in range(c.shape[1]) if len(np.unique(c[:,i]))==2];out['channel_macro_ap']=float(np.mean([average_precision_score(c[:,i],w[:,i]) for i in cols])) if cols else 0.;out['channel_evaluable']=len(cols)
    return out

def train_one(source,data,a,out,device):
    seed(a.seed);m=Transfer(data.n_tokens,data.n_classes,a.task,source).to(device);before=fingerprint(m.core);opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=a.lr,weight_decay=.01)
    best=-1;history=[];rng=np.random.default_rng(a.seed);key='ndcg10' if a.task=='mbsr' else 'ap';beststate=None
    for epoch in range(a.epochs):
        m.train();losses=[]
        for ids in batches(rng.permutation(data.splits['train']),a.batch):
            x,y,c=data.batch('train',ids,device);z,w=m(x)
            if a.task=='mbsr':
                k=y>=2;loss=F.cross_entropy(w,c)
                if k.any():
                    q=z[k];t=y[k];neg=torch.randint(2,m.n_tokens,(a.negatives,),device=device);scores=q@m.token(neg).T;scores=scores.masked_fill(neg[None,:]==t[:,None],-1e9);pos=(q*m.token(t)).sum(1,keepdim=True);loss=loss+F.cross_entropy(torch.cat([pos,scores],1),torch.zeros(len(q),dtype=torch.long,device=device))
            else:
                # Fixed training-only prevalence weighting for rare conversion labels.
                yy=data.examples['train'][3];ratio=min(100.,max(1.,(len(yy)-yy.sum())/max(yy.sum(),1)))
                loss=F.binary_cross_entropy_with_logits(z,y,pos_weight=z.new_tensor(ratio))
                if w is not None:loss=loss+F.binary_cross_entropy_with_logits(w,c)
            opt.zero_grad(set_to_none=True);loss.backward();assert all(p.grad is None for p in m.core.parameters());torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad],1.);opt.step();losses.append(float(loss.detach()))
        val=evaluate(m,data,'val',a.batch,device);row=dict(epoch=epoch+1,loss=float(np.mean(losses)),**val);history.append(row);print(Path(source).name if source else 'random',row,flush=True)
        if val[key]>best:best=val[key];beststate=cpu_state(m);bestval=val;bestepoch=epoch+1
    assert before==fingerprint(m.core),'Frozen core changed'
    record={'source':str(source) if source else 'random','source_sha256':sha(source) if source else None,'frozen_core_sha256':before,'best_epoch':bestepoch,'validation':bestval,'history':history,'trainable_parameters':sum(p.numel() for p in m.parameters() if p.requires_grad),'total_parameters':sum(p.numel() for p in m.parameters())}
    torch.save({'model':beststate,'task':a.task,'n_tokens':data.n_tokens,'n_classes':data.n_classes,'core_config':CFG,'data_protocol':data.info,'record':record},out/'best.pt');write(out/'result.json',record);del m,beststate;gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache()
    return record

def main(a):
    device=torch.device(a.device);assert device.type!='cuda' or torch.cuda.is_available()
    src=[Path(x).resolve() for x in a.checkpoints];assert len(src)==3 and all(x.is_file() for x in src),'Provide all three original Criteo checkpoint paths'
    hashes=[sha(x) for x in src];assert len(set(hashes))==3,'Duplicate checkpoint bytes'
    for p in src:
        seed(a.seed);probe=Transfer(7,5,'forecast',p);del probe
    gc.collect()
    for p,h in zip(src,hashes):
        if p.name==NAMES[0]:assert h==CAMPAIGN_SHA,'Wrong locked campaign checkpoint'
    print('Source candidates:',list(zip(map(str,src),hashes)),flush=True)
    if a.task=='mbsr':data=Retail(a.rr_cache,a.train_n,a.val_n,a.test_n,a.seed)
    else:data=Attribution(a.attribution,a.task,a.train_n,a.val_n,a.test_n,a.seed,landmark=a.landmark)
    root=Path(a.out)/a.task;root.mkdir(parents=True,exist_ok=False);write(root/'protocol.json',dict(data=data.info,args=vars(a),source_sha256=hashes))
    results=[]
    for i,p in enumerate(src):
        out=root/f'candidate_{i+1}';out.mkdir();results.append(train_one(p,data,a,out,device))
    key='ndcg10' if a.task=='mbsr' else 'ap';winner=max(range(3),key=lambda i:results[i]['validation'][key]);p=root/f'candidate_{winner+1}'/'best.pt'
    ck=torch.load(p,map_location='cpu',weights_only=True);seed(a.seed);m=Transfer(data.n_tokens,data.n_classes,a.task).to(device);m.load_state_dict(ck['model'],strict=True);assert fingerprint(m.core)==results[winner]['frozen_core_sha256'];test=evaluate(m,data,'test',a.batch,device)
    # Test is computed only for the validation-selected candidate, not used to pick a winner.
    ck['heldout_test']=test;torch.save(ck,root/f'TRACE_{a.task}_frozen_best.pt');write(root/'selection.json',dict(primary_metric=key,selected_candidate=winner+1,selected_source=results[winner]['source'],selected_source_sha256=results[winner]['source_sha256'],validation=results[winner]['validation'],test=test,checkpoint_sha256=sha(root/f'TRACE_{a.task}_frozen_best.pt')))
    if a.task=='mta':
        # One retrospective explanation example, not a causal attribution estimate.
        ids=data.splits['test'][:1];x,_,_=data.batch('test',ids,device);m.eval()
        with torch.no_grad():
            full=float(m(x)[0].sigmoid().item());credits=[]
            for j in torch.where(x['valid'][0])[0].tolist():
                # Compact the remaining history after removal so ranks and padding remain consistent.
                xx,_,_=data.batch('test',ids,device,omit=j);keep=xx['valid'][0];n=int(keep.sum());compact={}
                for k,v in xx.items():
                    if k=='stats':compact[k]=v;continue
                    q=torch.zeros_like(v);q[0,:n]=v[0,keep];compact[k]=q
                p=float(m(compact)[0].sigmoid().item());credits.append({'historical_token_index':j,'channel_token':int(x['token'][0,j]),'probability_drop':full-p})
        write(root/'occlusion_example.json',{'full_probability':full,'credits':credits,'interpretation':'signed predictive sensitivity; not causal attribution'})
    print('SELECTED',a.task,results[winner]['source'],test,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--task',choices=['forecast','mta','mbsr'],required=True);p.add_argument('--checkpoints',nargs=3,required=True);p.add_argument('--attribution');p.add_argument('--rr-cache');p.add_argument('--out',required=True);p.add_argument('--device',default='cuda');p.add_argument('--seed',type=int,default=42);p.add_argument('--epochs',type=int,default=3);p.add_argument('--batch',type=int,default=128);p.add_argument('--train-n',type=int,default=65536);p.add_argument('--val-n',type=int,default=16384);p.add_argument('--test-n',type=int,default=16384);p.add_argument('--lr',type=float,default=3e-4);p.add_argument('--negatives',type=int,default=256);p.add_argument('--landmark',default=None);a=p.parse_args();assert a.epochs>0 and min(a.train_n,a.val_n,a.test_n,a.batch,a.negatives)>0;main(a)
