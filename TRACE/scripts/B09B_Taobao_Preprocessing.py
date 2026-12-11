# B09B: deterministic Taobao cache; no training or inference.
import os, json, time, hashlib, shutil
from pathlib import Path
import numpy as np
import pandas as pd

TB_ROOT = Path('/content/drive/MyDrive/TRACE_BITRec')
TB_RAW = TB_ROOT/'data/taobao/UserBehavior.csv'
TB_LOCAL = Path('/content/TRACE_BITRec/caches/taobao_v1')
TB_DRIVE = TB_ROOT/'caches/taobao_v1'
TB_LO, TB_HI = 1511539200, 1512316800
TB_BEH = {'pv':1,'fav':2,'cart':3,'buy':4}
TB_COLS = ['user','item','category','behavior','timestamp']

def tb_sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(16*1024*1024),b''): h.update(block)
    return h.hexdigest()

def tb_save(root,name,a):
    np.save(root/(name+'.npy'),a,allow_pickle=False)

def tb_build(raw,local,mirror,expected_raw,expected_inside,chunk=2_000_000):
    raw,local,mirror=map(Path,(raw,local,mirror))
    assert raw.is_file() and expected_inside < 2**31
    assert local.resolve()!=mirror.resolve()
    if local.exists() or mirror.exists():
        raise FileExistsError('Cache already exists. Preserve it; inspect manifest before rebuilding. Use a new version directory if needed.')
    local.parent.mkdir(parents=True,exist_ok=True)
    mirror.parent.mkdir(parents=True,exist_ok=True)
    work=local.with_name(local.name+'.building'); dest=mirror.with_name(mirror.name+'.building')
    if work.exists() or dest.exists(): raise FileExistsError('Partial .building directory exists; inspect/remove only that partial directory before retrying.')
    if shutil.disk_usage(local.parent).free < 12*2**30 and expected_inside>10_000_000: raise RuntimeError('Need at least 12 GiB local free space')
    work.mkdir(); start=time.perf_counter(); stat=raw.stat()
    # Six compact columns, preallocated from the audited retained count.
    cols={k:np.empty(expected_inside,dtype=np.int32) for k in ('uid','raw_item','category','timestamp','raw_row')}
    cols['behavior']=np.empty(expected_inside,dtype=np.uint8)
    n=kept=0; raw_counts=np.zeros(5,dtype=np.int64); excluded=np.zeros(5,dtype=np.int64)
    for df in pd.read_csv(raw,header=None,names=TB_COLS,dtype={'user':'int64','item':'int64','category':'int64','timestamp':'int64','behavior':'string'},chunksize=chunk,on_bad_lines='error'):
        assert isinstance(df.index,pd.RangeIndex) and df.index.start==n and not df.isna().any().any()
        b=df.behavior.map(TB_BEH); assert not b.isna().any()
        b=b.to_numpy(dtype=np.uint8); ts=df.timestamp.to_numpy()
        mask=(ts>=TB_LO)&(ts<TB_HI); m=int(mask.sum()); sl=slice(kept,kept+m)
        raw_counts+=np.bincount(b,minlength=5); excluded+=np.bincount(b[~mask],minlength=5)
        assert kept+m<=expected_inside
        for target,source in [('uid','user'),('raw_item','item'),('category','category'),('timestamp','timestamp')]:
            v=df[source].to_numpy()[mask]; assert np.all((v>=0)&(v<=np.iinfo(np.int32).max)); cols[target][sl]=v
        cols['raw_row'][sl]=np.arange(n,n+len(df),dtype=np.int32)[mask]
        cols['behavior'][sl]=b[mask]; n+=len(df); kept+=m
        if n%10_000_000==0: print(f'Read {n:,} | retained {kept:,}',flush=True)
    assert n==expected_raw and kept==expected_inside
    assert (stat.st_size,stat.st_mtime_ns)==(raw.stat().st_size,raw.stat().st_mtime_ns)
    print('Sorting for exact duplicate detection...',flush=True)
    # All five source fields define an exact duplicate; retain earliest raw row.
    order=np.lexsort((cols['raw_row'],cols['category'],cols['behavior'],cols['raw_item'],cols['timestamp'],cols['uid']))
    for k in cols: cols[k]=cols[k][order]
    del order
    same=np.ones(kept-1,dtype=bool)
    for k in ('uid','raw_item','category','behavior','timestamp'): same &= cols[k][1:]==cols[k][:-1]
    keep=np.r_[True,~same]; duplicates=int(same.sum()); del same
    duplicate_behavior=np.bincount(cols['behavior'][~keep],minlength=5)
    for k in cols: cols[k]=cols[k][keep]
    del keep
    print(f'Exact duplicates removed: {duplicates:,}; sorting by user/time/raw row...',flush=True)
    order=np.lexsort((cols['raw_row'],cols['timestamp'],cols['uid']))
    for k in cols: cols[k]=cols[k][order]
    del order
    N=len(cols['uid']); assert N==kept-duplicates and N>0
    u,t=cols['uid'],cols['timestamp']; ix=np.arange(N,dtype=np.int32)
    user_new=np.r_[True,u[1:]!=u[:-1]]; group_new=np.r_[True,(u[1:]!=u[:-1])|(t[1:]!=t[:-1])]
    us=np.flatnonzero(user_new); gs=np.flatnonzero(group_new)
    # Last distinct time group = test for >=2 groups; previous = val for >=3.
    user_group=np.searchsorted(gs,us); group_counts=np.diff(np.r_[user_group,len(gs)])
    last=user_group+group_counts-1; group_role=np.zeros(len(gs),dtype=np.uint8)
    group_role[last[group_counts>=2]]=2; group_role[(last-1)[group_counts>=3]]=1
    role=np.repeat(group_role,np.diff(np.r_[gs,N])); del group_role
    user_start=np.maximum.accumulate(np.where(user_new,ix,0)); stop=np.maximum.accumulate(np.where(group_new,ix,0))
    del user_new,group_new,ix
    assert np.all(stop>=user_start)
    print('Building training-only item vocabulary...',flush=True)
    vocab=np.unique(cols['raw_item'][role==0]); assert len(vocab)>0
    item=np.empty(N,dtype=np.int32)
    # relation_id remains stable for OOV repeated items, reserving 0 for pad.
    all_vocab=np.unique(cols['raw_item']); relation=np.empty(N,dtype=np.int32)
    for lo in range(0,N,chunk):
        hi=min(N,lo+chunk); rawi=cols['raw_item'][lo:hi]; j=np.searchsorted(vocab,rawi); safe=np.minimum(j,len(vocab)-1)
        item[lo:hi]=np.where((j<len(vocab))&(vocab[safe]==rawi),j+2,1)
        relation[lo:hi]=np.searchsorted(all_vocab,rawi)+1
    del all_vocab
    for k,a in cols.items(): tb_save(work,k,a)
    for k,a in [('item',item),('relation_id',relation),('event_role',role),('history_stop',stop),('user_start',user_start),('item_vocabulary',vocab)]: tb_save(work,k,a)
    eligible=stop>user_start; counts={}
    for s,r in [('train',0),('val',1),('test',2)]:
        p=np.flatnonzero((role==r)&eligible).astype(np.int32)
        tb_save(work,s+'_positions',p)
        buy=p[cols['behavior'][p]==4]; tb_save(work,s+'_purchase_positions',buy)
        # Strict timestamp boundary, user consistency, correct roles and known train items.
        for lo in range(0,len(p),chunk):
            q=p[lo:lo+chunk]; prev=stop[q]-1
            assert np.all(u[prev]==u[q]) and np.all(t[prev]<t[q])
            assert np.all(role[prev]<=max(0,r-1))
            if r==0: assert np.all(item[q]>=2)
        lens=np.minimum(stop[p]-user_start[p],50)
        counts[s]={'raw_events':int((role==r).sum()),'targets':len(p),'known':int((item[p]>=2).sum()),'unknown':int((item[p]==1).sum()),'purchase_targets':len(buy),'mean_retained_history':float(lens.mean()) if len(p) else None,'median_retained_history':float(np.median(lens)) if len(p) else None,'behaviors':{k:int(v) for k,v in zip(TB_BEH,np.bincount(cols['behavior'][p],minlength=5)[1:])}}
        print(s,counts[s],flush=True); del p,buy,lens
    train_max=int(t[role==0].max()); test_min=int(t[role==2].min()) if np.any(role==2) else None
    manifest={'version':'taobao_v1','raw_path':str(raw),'raw_size_bytes':stat.st_size,'raw_rows':n,'window':[TB_LO,TB_HI],'timezone':'Asia/Shanghai','window_retained':kept,'excluded':n-kept,'excluded_behavior':dict(zip(TB_BEH,map(int,excluded[1:]))),'raw_behavior':dict(zip(TB_BEH,map(int,raw_counts[1:]))),'exact_duplicates_removed':duplicates,'duplicate_behavior':dict(zip(TB_BEH,map(int,duplicate_behavior[1:]))),'events':N,'users':len(us),'distinct_user_timestamp_groups':len(gs),'items':len(np.unique(cols['raw_item'])),'categories':len(np.unique(cols['category'])),'train_catalog_items':len(vocab),'pad_id':0,'unknown_id':1,'first_item_id':2,'behavior_ids':TB_BEH,'sequence_length':50,'timestamp_unit':'seconds','raw_row_base':0,'split':'per-user distinct timestamp groups; last test, penultimate validation, rest train; single-group users train only; strict earlier timestamps; test histories may include validation events','global_time_split':False,'train_max_timestamp':train_max,'test_min_timestamp':test_min,'counts':counts,'arrays':{}}
    print('Hashing arrays and mirroring cache...',flush=True)
    for f in sorted(work.glob('*.npy')):
        a=np.load(f,mmap_mode='r'); manifest['arrays'][f.stem]={'shape':list(a.shape),'dtype':str(a.dtype),'sha256':tb_sha(f)}; del a
    manifest['protocol_sha256']=hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    manifest['elapsed_pre_mirror_seconds']=time.perf_counter()-start
    (work/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False))
    shutil.copytree(work,dest)
    for k,v in manifest['arrays'].items(): assert tb_sha(dest/(k+'.npy'))==v['sha256'],k
    assert (work/'manifest.json').read_bytes()==(dest/'manifest.json').read_bytes()
    os.replace(dest,mirror); os.replace(work,local)
    print('B09B COMPLETE | local:',local,'| Drive:',mirror,flush=True)
    print('Protocol SHA256:',manifest['protocol_sha256'],'| elapsed seconds:',round(time.perf_counter()-start,2))
    print('Clean events:',N,'| users:',len(us),'| training catalog:',len(vocab),'| global time overlap:',test_min is not None and train_max>=test_min)
    return manifest

if __name__=='__main__':
    audit=json.loads((TB_ROOT/'audits/taobao_raw_audit.json').read_text())
    assert audit['interactions']==100150807 and audit['timestamp_diagnostics']['china_utc_plus_8_inside']==100095231
    TB_PROTOCOL=tb_build(TB_RAW,TB_LOCAL,TB_DRIVE,audit['interactions'],audit['timestamp_diagnostics']['china_utc_plus_8_inside'])
    TB_ARRAYS={k:np.load(TB_LOCAL/(k+'.npy'),mmap_mode='r') for k in TB_PROTOCOL['arrays']}
