# B09C — Taobao memory-mapped loader and history-only feature audit.
# No model creation, training, or model inference. Restores B09B if needed.
import hashlib, json, math, os, shutil, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Sampler

TB_ROOT = Path('/content/drive/MyDrive/TRACE_BITRec')
TB_LOCAL = Path('/content/TRACE_BITRec/caches/taobao_v1')
TB_DRIVE = TB_ROOT/'caches/taobao_v1'
TB_EXPECTED_SHA = 'afa47120a9b20f5c5b596092e604e0fd9a6317ef7a63f6230ae70783542ec6d9'
TB_SEED = 42
TB_SEQ_LEN = 50
TB_STAT_NAMES = [
    'log_full_history_count','log_retained_count','log_unique_items','repeat_fraction',
    'view_fraction','favorite_fraction','cart_fraction','purchase_fraction',
    'log_favorite_count','log_cart_count','log_purchase_count',
    'log_span_hours','log_mean_gap_hours','log_max_gap_hours',
    'last_view','last_favorite','last_cart','last_purchase']
TB_STAT_DIM = len(TB_STAT_NAMES)
TB_BATCH_SIZE = 512 # Loader smoke-test only, not the final training batch size.

def b09c_sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(16*1024*1024),b''): h.update(block)
    return h.hexdigest()

def b09c_restore(local, remote, expected_sha):
    local,remote=Path(local),Path(remote)
    mp=local/'manifest.json'
    if not mp.is_file(): mp=remote/'manifest.json'
    m=json.loads(mp.read_text())
    core={k:v for k,v in m.items() if k not in ('protocol_sha256','elapsed_pre_mirror_seconds')}
    digest=hashlib.sha256(json.dumps(core,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    assert digest==m['protocol_sha256']==expected_sha, 'B09B manifest fingerprint mismatch'
    local.mkdir(parents=True,exist_ok=True)
    arrays={}
    for name,spec in m['arrays'].items():
        f=local/(name+'.npy')
        if not f.is_file() or b09c_sha(f)!=spec['sha256']:
            source=remote/f.name
            assert source.is_file(), f'Missing Drive cache: {source}'
            tmp=f.with_suffix('.npy.restore')
            shutil.copyfile(source,tmp)
            assert b09c_sha(tmp)==spec['sha256'], f'Corrupt Drive cache: {name}'
            os.replace(tmp,f)
        a=np.load(f,mmap_mode='r',allow_pickle=False)
        assert list(a.shape)==spec['shape'] and str(a.dtype)==spec['dtype'],name
        arrays[name]=a
    if not (local/'manifest.json').exists(): shutil.copyfile(mp,local/'manifest.json')
    return m,arrays

class TBTargetDataset(Dataset):
    def __init__(self,positions): self.positions=positions
    def __len__(self): return len(self.positions)
    def __getitem__(self,index): return int(self.positions[index])
    def __getitems__(self,indices): # PyTorch vectorized batch fetch, still compatible with __getitem__.
        return self.positions[np.asarray(indices,dtype=np.int64)]

class TBBatchSampler(Sampler):
    """Full epoch permutation in compact int32, no 97M Python ints or torch randperm.tolist()."""
    def __init__(self,n,batch_size,shuffle,seed=42):
        self.n=int(n); self.batch_size=int(batch_size); self.shuffle=shuffle; self.seed=seed; self.epoch=0
        assert 0<=self.n<2**31 and self.batch_size>0
    def set_epoch(self,epoch): self.epoch=int(epoch)
    def __len__(self): return math.ceil(self.n/self.batch_size)
    def __iter__(self):
        if self.shuffle:
            order=np.arange(self.n,dtype=np.int32)
            np.random.default_rng(np.random.SeedSequence([self.seed,self.epoch])).shuffle(order)
            for lo in range(0,self.n,self.batch_size): yield order[lo:lo+self.batch_size]
        else:
            for lo in range(0,self.n,self.batch_size): yield np.arange(lo,min(self.n,lo+self.batch_size),dtype=np.int32)

class TBCollator:
    def __init__(self,arrays,length=50):
        self.a=arrays; self.length=length; self.offset=np.arange(length,dtype=np.int64)[None,:]
    def __call__(self,positions):
        a=self.a; p=np.asarray(positions,dtype=np.int64)
        stop=a['history_stop'][p].astype(np.int64); full=stop-a['user_start'][p].astype(np.int64)
        assert np.all(full>0)
        n=np.minimum(full,self.length); start=stop-n; valid=self.offset<n[:,None]
        idx=np.where(valid,start[:,None]+self.offset,start[:,None])
        item=np.where(valid,a['item'][idx],0).astype(np.int64)
        behavior=np.where(valid,a['behavior'][idx],0).astype(np.int64)
        relation=np.where(valid,a['relation_id'][idx],0).astype(np.int64)
        ts=a['timestamp'][idx].astype(np.int64); anchor=a['timestamp'][stop-1].astype(np.int64)
        # Taobao timestamps are seconds, not RetailRocket milliseconds.
        age=np.where(valid,(anchor[:,None]-ts)/3600.,0).astype(np.float32)
        gap=np.zeros_like(age); gap[:,1:]=np.where(valid[:,1:],(ts[:,1:]-ts[:,:-1])/3600.,0)
        # Favorites are explicit engagement, along with cart and buy.
        engagement=(valid & (behavior>=2)).astype(np.float32)
        ordered=np.sort(relation,axis=1)
        unique=(ordered[:,0]>0).astype(np.int64)+((ordered[:,1:]>0)&(ordered[:,1:]!=ordered[:,:-1])).sum(axis=1)
        views,favs,carts,buys=[(behavior==k).sum(axis=1) for k in (1,2,3,4)]
        last=behavior[np.arange(len(p)),n-1]
        stats=np.stack([np.log1p(full),np.log1p(n),np.log1p(unique),(n-unique)/n,
                        views/n,favs/n,carts/n,buys/n,np.log1p(favs),np.log1p(carts),np.log1p(buys),
                        np.log1p(age.max(axis=1)),np.log1p(gap.sum(axis=1)/np.maximum(n-1,1)),np.log1p(gap.max(axis=1)),
                        last==1,last==2,last==3,last==4],axis=1).astype(np.float32)
        x=dict(item=item,behavior=behavior,item_relation_id=relation,age=age,gap=gap,valid=valid,engagement=engagement,stats=stats)
        y=dict(item=a['item'][p].astype(np.int64),behavior=a['behavior'][p].astype(np.int64)-1,known_item=a['item'][p]>=2,position=p)
        return {'inputs':{k:torch.from_numpy(v) for k,v in x.items()},'targets':{k:torch.from_numpy(v) for k,v in y.items()}}

def make_tb_loader(split,batch_size=TB_BATCH_SIZE,num_workers=0,epoch=0,shuffle=None):
    ds=TB_DATASETS[split]
    if shuffle is None: shuffle=(split=='train')
    if split!='train' and shuffle: raise ValueError('Evaluation order must remain fixed')
    sampler=TBBatchSampler(len(ds),batch_size,shuffle,TB_SEED); sampler.set_epoch(epoch)
    return DataLoader(ds,batch_sampler=sampler,num_workers=num_workers,pin_memory=torch.cuda.is_available(),
                      persistent_workers=num_workers>0,collate_fn=tb_collate)

def b09c_audit_batch(batch,split,a,n_items,seq_len=50):
    x,y=batch['inputs'],batch['targets']; p=y['position'].numpy(); valid=x['valid'].numpy(); n=valid.sum(1)
    stop=a['history_stop'][p].astype(np.int64); full=stop-a['user_start'][p].astype(np.int64)
    assert np.all(n==np.minimum(full,seq_len)) and np.all(n>0)
    assert x['stats'].shape==(len(p),TB_STAT_DIM) and x['item'].shape==(len(p),seq_len)
    assert not np.any(~valid[:,:-1]&valid[:,1:])
    ix=((stop-n)[:,None]+np.arange(seq_len)[None,:])[valid]
    assert np.all(a['uid'][ix]==np.repeat(a['uid'][p],n))
    assert np.all(a['timestamp'][ix]<np.repeat(a['timestamp'][p],n))
    role=0 if split=='train' else (1 if split.startswith('val') else 2)
    assert np.all(a['event_role'][p]==role) and np.all(a['event_role'][ix]<=max(0,role-1))
    for out,src in [('item','item'),('behavior','behavior'),('item_relation_id','relation_id')]:
        assert np.array_equal(x[out].numpy()[valid],a[src][ix])
    for k in ('item','behavior','item_relation_id','age','gap','engagement'):
        assert not np.any(x[k].numpy()[~valid]),k
    assert np.all((x['item'].numpy()[valid]>=1)&(x['item'].numpy()[valid]<n_items+2))
    assert np.all((x['behavior'].numpy()[valid]>=1)&(x['behavior'].numpy()[valid]<=4))
    for k in ('age','gap','engagement','stats'):
        assert torch.isfinite(x[k]).all() and (x[k]>=0).all(),k
    assert np.all(x['age'].numpy()[np.arange(len(p)),n-1]==0) and np.all(x['gap'].numpy()[:,0]==0)
    assert np.allclose(x['age'].numpy()[:,:-1][valid[:,1:]]-x['age'].numpy()[:,1:][valid[:,1:]],x['gap'].numpy()[:,1:][valid[:,1:]],atol=3e-5)
    assert np.allclose(x['stats'].numpy()[:,4:8].sum(1),1) and np.all(x['stats'].numpy()[:,14:18].sum(1)==1)
    assert np.array_equal(y['item'].numpy(),a['item'][p]) and np.array_equal(y['behavior'].numpy(),a['behavior'][p]-1)
    assert np.array_equal(y['known_item'].numpy(),a['item'][p]>=2)
    assert np.array_equal(x['engagement'].numpy(),valid&(x['behavior'].numpy()>=2))
    if split=='train': assert y['known_item'].all()
    if split.endswith('purchase'): assert (y['behavior']==3).all()
    return int(n.sum())

def b09c_sampler_test():
    for shuffle in (False,True):
        s=TBBatchSampler(101,16,shuffle,42); a=np.concatenate(list(s)); b=np.concatenate(list(s)); assert np.array_equal(a,b)
        assert np.array_equal(np.sort(a),np.arange(101)); s.set_epoch(1); c=np.concatenate(list(s))
        assert np.array_equal(np.sort(c),np.arange(101)); assert np.array_equal(a,c)==(not shuffle)

def b09c_run():
    global TB_PROTOCOL,TB_ARRAYS,TB_DATASETS,tb_collate,TB_LOADERS,TB_N_ITEMS,TB_N_ITEM_TOKENS,TB_N_BEHAVIORS,TB_PROTOCOL_SHA,B09C_AUDIT
    start=time.perf_counter(); print('B09C — TAOBAO DATASET LOADER',flush=True)
    TB_PROTOCOL,TB_ARRAYS=b09c_restore(TB_LOCAL,TB_DRIVE,TB_EXPECTED_SHA)
    TB_PROTOCOL_SHA=TB_PROTOCOL['protocol_sha256']; TB_N_ITEMS=TB_PROTOCOL['train_catalog_items']; TB_N_ITEM_TOKENS=TB_N_ITEMS+2; TB_N_BEHAVIORS=4
    assert TB_N_ITEMS==4127402 and TB_PROTOCOL['events']==100095182
    assert TB_PROTOCOL['sequence_length']==50 and TB_PROTOCOL['behavior_ids']=={'pv':1,'fav':2,'cart':3,'buy':4}
    assert TB_PROTOCOL['timestamp_unit']=='seconds' and TB_PROTOCOL['pad_id']==0 and TB_PROTOCOL['unknown_id']==1
    print('B09B cache integrity: PASSED |',TB_PROTOCOL_SHA,flush=True)
    tb_collate=TBCollator(TB_ARRAYS,TB_SEQ_LEN)
    TB_DATASETS={s:TBTargetDataset(TB_ARRAYS[s+'_positions'] if not s.endswith('_purchase') else TB_ARRAYS[s.replace('_purchase','_purchase_positions')]) for s in ('train','val','test','val_purchase','test_purchase')}
    expected={'train':97119135,'val':992730,'test':994028,'val_purchase':36498,'test_purchase':60040}
    assert {k:len(v) for k,v in TB_DATASETS.items()}==expected
    b09c_sampler_test(); print('Compact sampler coverage and reproducibility: PASSED',flush=True)
    rng=np.random.default_rng(TB_SEED); audits={}
    for split,ds in TB_DATASETS.items():
        # Sample by index, not by materializing the full population.
        ix=rng.choice(len(ds),size=min(8192,len(ds)),replace=False); p=ds.positions[ix]
        tokens=0
        for lo in range(0,len(p),TB_BATCH_SIZE): tokens+=b09c_audit_batch(tb_collate(p[lo:lo+TB_BATCH_SIZE]),split,TB_ARRAYS,TB_N_ITEMS)
        audits[split]={'sampled_targets':len(p),'valid_tokens':tokens,'passed':True}
        print(f'{split:14s} | {len(ds):,} total | {len(p):,} sampled | {tokens:,} history tokens | PASSED',flush=True)
    TB_LOADERS={s:make_tb_loader(s) for s in TB_DATASETS}
    # Exercise actual DataLoader with non-shuffled train batches; do not allocate a full permutation just for the smoke test.
    sample=next(iter(make_tb_loader('train',shuffle=False)))
    b09c_audit_batch(sample,'train',TB_ARRAYS,TB_N_ITEMS)
    print('Actual DataLoader: PASSED | input shapes:')
    for k,v in sample['inputs'].items(): print(f'  {k:20s} {tuple(v.shape)} {v.dtype}')
    print('Target shapes:')
    for k,v in sample['targets'].items(): print(f'  {k:20s} {tuple(v.shape)} {v.dtype}')
    for s,loader in TB_LOADERS.items(): print(f'{s:14s} {len(loader):,} batches @ {TB_BATCH_SIZE}')
    B09C_AUDIT={'protocol_sha256':TB_PROTOCOL_SHA,'population':expected,'sequence_length':TB_SEQ_LEN,'stat_dim':TB_STAT_DIM,'context_features':TB_STAT_NAMES,'n_items':TB_N_ITEMS,'n_item_tokens':TB_N_ITEM_TOKENS,'n_behaviors':4,'padding':'right','age_anchor':'last observed historical event','time_unit':'hours','engagement':'favorite, cart, or purchase','behavior_target_ids':{'pv':0,'fav':1,'cart':2,'buy':3},'sampler':'compact int32 full permutation per epoch, seed 42; fixed evaluation order','batch_size_smoke_test':TB_BATCH_SIZE,'sampled_audits':audits,'global_time_split':False,'model_training':False,'model_inference':False,'elapsed_seconds':time.perf_counter()-start}
    out=TB_ROOT/'audits/taobao_loader_audit.json'; out.parent.mkdir(parents=True,exist_ok=True); tmp=out.with_suffix('.tmp'); tmp.write_text(json.dumps(B09C_AUDIT,indent=2)); os.replace(tmp,out)
    print('B09C COMPLETE | audit:',out,flush=True)
    print('No model training or inference. B09B cache unchanged. Elapsed seconds:',round(time.perf_counter()-start,2),flush=True)

if __name__=='__main__': b09c_run()
