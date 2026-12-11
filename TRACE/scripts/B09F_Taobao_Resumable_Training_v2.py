# B09F — staged training from scratch, one reproducible full-population pass.
# First invocation: 2048 steps (~1.05M distinct targets). Not a final benchmark.
# Continue by setting TB_F_STOP_STEP to a larger cumulative step count.
import copy, gc, hashlib, json, math, os, shutil, time
from pathlib import Path
import numpy as np
import torch

TB_F_CONFIG = dict(mode='sparse',batch_size=512,lr=3e-4,weight_decay=.01,
                   behavior_weight=.1,num_negatives=4096,grad_clip=1.,precision='bf16',
                   seed=42,negative_seed=313,order_seed=42,order_epoch=0,
                   validation_seed=20261207,validation_size=16384,rank_batch=128,
                   rank_chunk=131072,checkpoint_interval=1024)


def b09f_order(n, seed=42, epoch=0):
    order=np.arange(n,dtype=np.int32)
    np.random.default_rng(np.random.SeedSequence([seed,epoch])).shuffle(order)
    return order


def b09f_atomic_json(path,obj):
    path=Path(path); tmp=path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)); os.replace(tmp,path)


def b09f_sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(16*1024*1024),b''): h.update(block)
    return h.hexdigest()


# v2: direct Drive API uploads; mounted filesystem is not a cloud receipt.
# Keep original metadata/config unchanged to permit exact checkpoint restoration.
import re

class B09FCloud:
    fields = 'id,name,size,md5Checksum,appProperties,trashed'
    def __init__(self):
        from google.colab import auth
        import google.auth
        from googleapiclient.discovery import build
        auth.authenticate_user()
        credentials, _ = google.auth.default()
        self.api = build('drive', 'v3', credentials=credentials, cache_discovery=False)
        parent = 'root'
        for name in ('TRACE_BITRec','checkpoints','taobao_trace_b09f_pass1_v1'):
            found = self.list(parent, "name = '%s' and mimeType = 'application/vnd.google-apps.folder'" % name)
            if len(found)!=1: raise RuntimeError(f'Expected exactly one cloud folder {name}: {found}')
            parent = found[0]['id']
        self.folder = parent

    def list(self,parent,extra=''):
        q=f"'{parent}' in parents and trashed = false" + ((' and '+extra) if extra else '')
        result=[]; token=None
        while True:
            r=self.api.files().list(q=q,fields='nextPageToken,files('+self.fields+')',pageToken=token,pageSize=100).execute(num_retries=4)
            result.extend(r.get('files',[])); token=r.get('nextPageToken')
            if not token: return result

    def quota(self,need):
        q=self.api.about().get(fields='storageQuota').execute(num_retries=4)['storageQuota']
        if 'limit' not in q: raise RuntimeError('Drive API did not provide a quota limit; cannot verify free storage.')
        free=int(q['limit'])-int(q['usage'])
        print(f'Cloud quota free: {free/1e9:.2f} GB | required: {need/1e9:.2f} GB',flush=True)
        if free<need: raise RuntimeError('Insufficient cloud storage; training stopped. Keep existing checkpoints.')

    def versions(self):
        out=[]
        for f in self.list(self.folder):
            m=re.fullmatch(r'checkpoint_v2_(\d{6})\.pt',f['name'])
            if m:
                props=f.get('appProperties',{})
                if props.get('trace_step')!=m.group(1) or not f.get('md5Checksum') or not f.get('size') or not props.get('sha256'):
                    raise RuntimeError(f'Unverified versioned checkpoint: {f}')
                out.append((int(m.group(1)),f))
        return sorted(out,key=lambda x:x[0],reverse=True)

    @staticmethod
    def md5(path):
        h=hashlib.md5()
        with open(path,'rb') as f:
            for block in iter(lambda:f.read(16*1024*1024),b''): h.update(block)
        return h.hexdigest()

    def download(self,f,local):
        from googleapiclient.http import MediaIoBaseDownload
        local=Path(local)
        if local.is_file() and local.stat().st_size==int(f['size']) and self.md5(local)==f['md5Checksum']:
            return local
        tmp=local.with_suffix('.download.tmp')
        if shutil.disk_usage(local.parent).free<int(f['size'])+1024**3: raise RuntimeError('Insufficient local disk space for recovery')
        with open(tmp,'wb') as stream:
            dl=MediaIoBaseDownload(stream,self.api.files().get_media(fileId=f['id']),chunksize=64*1024*1024)
            done=False
            while not done:
                _,done=dl.next_chunk(num_retries=4)
        if tmp.stat().st_size!=int(f['size']) or self.md5(tmp)!=f['md5Checksum']: raise IOError('Cloud download checksum mismatch')
        os.replace(tmp,local); return local

    def restore(self,local):
        versions=self.versions()
        if versions: expected,f=versions[0]
        else:
            legacy=self.list(self.folder,"name = 'last.pt'")
            if len(legacy)!=1: raise RuntimeError('Expected exactly one legacy last.pt; refusing to start from scratch')
            expected=None; f=legacy[0]
        if not f.get('md5Checksum') or not f.get('size'): raise RuntimeError('Cloud checkpoint metadata incomplete')
        self.download(f,local)
        ck=torch.load(local,map_location='cpu',weights_only=True,mmap=True)
        step=int(ck['step']); del ck
        floor=int(globals().get('TB_F_MIN_RESUME_STEP',14336))
        if step<floor or (expected is not None and step!=expected): raise RuntimeError(f'Unexpected rollback: found {step}, minimum {floor}, filename step {expected}')
        if expected is not None and b09f_sha(local)!=f['appProperties']['sha256']: raise IOError('SHA256 mismatch')
        print(f'Cloud recovery verified | step {step:,} | file {f["name"]}',flush=True)
        return local

    def save(self,state,local):
        from googleapiclient.http import MediaFileUpload
        step=int(state['step']); name=f'checkpoint_v2_{step:06d}.pt'
        tmp=local.with_suffix('.pt.tmp')
        self.quota(8_500_000_000)
        if shutil.disk_usage(local.parent).free<8_500_000_000: raise RuntimeError('Insufficient local checkpoint storage')
        torch.save(state,tmp); os.replace(tmp,local)
        size=local.stat().st_size; digest=b09f_sha(local); md5=self.md5(local)
        self.quota(size+2_000_000_000)
        matches=self.list(self.folder,f"name = '{name}'")
        if matches:
            if len(matches)!=1 or matches[0].get('md5Checksum')!=md5: raise RuntimeError('Checkpoint name already exists with different content; refusing overwrite')
            f=matches[0]
        else:
            media=MediaFileUpload(str(local),mimetype='application/octet-stream',chunksize=64*1024*1024,resumable=True)
            request=self.api.files().create(body={'name':name,'parents':[self.folder],'appProperties':{'trace_step':f'{step:06d}','sha256':digest}},media_body=media,fields=self.fields)
            f=None
            while f is None:
                status,f=request.next_chunk(num_retries=5)
                if status and int(status.progress()*100)%25==0: print(f'Cloud upload {status.progress():.0%}',flush=True)
        f=self.api.files().get(fileId=f['id'],fields=self.fields).execute(num_retries=4)
        if f.get('trashed') or int(f.get('size',0))!=size or f.get('md5Checksum')!=md5 or f.get('appProperties',{}).get('sha256')!=digest:
            raise IOError('Cloud checkpoint receipt mismatch; older checkpoints retained')
        versions=self.versions()
        if not any(x['id']==f['id'] for _,x in versions): raise IOError('New checkpoint not visible in cloud folder listing')
        print(f'Cloud checkpoint verified | step {step:,} | {size/2**30:.3f} GiB | SHA256 {digest}',flush=True)
        # Permanently prune ONLY older v2 files, after server verification. Never delete legacy last.pt.
        for _,old in versions[2:]:
            self.api.files().delete(fileId=old['id']).execute(num_retries=3)
            print('Pruned old v2 checkpoint:',old['name'],flush=True)
        return digest


@torch.inference_mode()
def b09f_exact_ranks(q,w,target,known,chunk):
    # Both passes use identical FP32 GEMM shapes, including the final chunk.
    n=w.shape[0]; q=q.float(); b=len(target)
    assert w.dtype==torch.float32 and torch.isfinite(q).all()
    assert torch.equal(known,(target>=2)&(target<n))
    ts=torch.zeros(b,device=q.device,dtype=torch.float32)
    for lo in range(2,n,chunk):
        hi=min(n,lo+chunk); scores=q@w[lo:hi].T
        inside=known&(target>=lo)&(target<hi)
        selected=scores.gather(1,(target-lo).clamp(0,hi-lo-1)[:,None]).squeeze(1)
        ts=torch.where(inside,selected,ts)
    assert torch.isfinite(ts).all()
    ranks=torch.ones(b,device=q.device,dtype=torch.long)
    for lo in range(2,n,chunk):
        hi=min(n,lo+chunk); scores=q@w[lo:hi].T
        ids=torch.arange(lo,hi,device=q.device)
        ranks+=((scores>ts[:,None])|((scores==ts[:,None])&(ids[None,:]<target[:,None]))).sum(1)
    ranks=torch.where(known,ranks,0)
    assert ((ranks[known]>=1)&(ranks[known]<=n-2)).all()
    return ranks


def b09f_metrics(ranks,known):
    r=np.asarray(ranks,dtype=np.int64); known=np.asarray(known,dtype=bool)
    hit=r>0; recip=np.zeros(len(r)); discount=np.zeros(len(r))
    recip[hit]=1/r[hit]; discount[hit]=1/np.log2(r[hit]+1)
    return dict(n=len(r),known=int(known.sum()),unknown=int((~known).sum()),
                hr10=float(np.mean(hit&(r<=10))),hr50=float(np.mean(hit&(r<=50))),
                ndcg10=float(np.mean(discount*(r<=10))),ndcg50=float(np.mean(discount*(r<=50))),
                mrr=float(recip.mean()))


@torch.inference_mode()
def b09f_validate(model,positions,device,cfg):
    model.eval(); ranks=[]; known=[]; behavior=[]; predicted=[]
    prior=torch.get_float32_matmul_precision(); start=time.monotonic()
    try:
        torch.set_float32_matmul_precision('highest')
        for lo in range(0,len(positions),cfg['rank_batch']):
            batch=tb_collate(positions[lo:lo+cfg['rank_batch']]); y=batch['targets']
            x={k:v.to(device) for k,v in batch['inputs'].items()}
            out=model(x)
            r=b09f_exact_ranks(out['item_query'],model.backbone.item.weight,y['item'].to(device),y['known_item'].to(device),cfg['rank_chunk'])
            ranks.append(r.cpu().numpy()); known.append(y['known_item'].numpy())
            behavior.append(y['behavior'].numpy()); predicted.append(out['behavior_logits'].argmax(1).cpu().numpy())
    finally:
        torch.set_float32_matmul_precision(prior)
        model.train()
    r,k,b,p=map(np.concatenate,(ranks,known,behavior,predicted)); result=b09f_metrics(r,k)
    result['behavior_accuracy']=float(np.mean(b==p)); result['seconds']=time.monotonic()-start
    result['purchase_subset']=b09f_metrics(r[b==3],k[b==3]) if np.any(b==3) else None
    return result


def b09f_run():
    for name in ('tb_model','TB_CFG','TB_DATASETS','B09E_AUDIT','tb_train_step','tb_make_optimizers','tb_fingerprint','tb_collate'):
        assert name in globals(),f'Missing {name}: restore B09C, B09D and B09E first'
    assert TB_PROTOCOL_SHA==TB_EXPECTED_SHA==B09E_AUDIT['protocol_sha256']
    assert B09D_AUDIT['original_source_sha256']==TB_SOURCE_SHA==B09E_AUDIT['original_source_sha256']
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert all(p.device.type=='cpu' for p in tb_model.parameters())
    assert tb_fingerprint(tb_model)==B09E_AUDIT['initial_model_sha256']
    cfg=dict(TB_F_CONFIG); bs=cfg['batch_size']; pop=TB_DATASETS['train'].positions; n=len(pop)
    assert n==97119135 and TB_N_ITEMS==4127402
    steps=math.ceil(n/bs); stop=int(globals().get('TB_F_STOP_STEP',2048))
    assert 1<=stop<=steps,f'Stop step must be between 1 and {steps}'
    device=torch.device('cuda',torch.cuda.current_device()); gpu=torch.cuda.get_device_name(device)
    run=TB_ROOT/'checkpoints/taobao_trace_b09f_pass1_v1'; run.mkdir(parents=True,exist_ok=True)
    local=Path('/content/TRACE_BITRec/checkpoints/taobao_trace_b09f_pass1_v1/last.pt'); remote=run/'last.pt'
    local.parent.mkdir(parents=True,exist_ok=True)
    # Pin the exact shuffle order and validation subset across runtime restarts.
    metadata=dict(protocol_sha256=TB_PROTOCOL_SHA,original_source_sha256=TB_SOURCE_SHA,
                  initial_model_sha256=B09E_AUDIT['initial_model_sha256'],model_config=TB_CFG,
                  train_config=cfg,n_train=n,total_steps=steps,numpy_version=np.__version__,
                  torch_version=str(torch.__version__),training_objective='B09E sampled item softmax + 0.1 behavior CE',
                  global_time_split=False,initialization='scratch',selection='none; first-pass pilot',
                  validation='fixed uniform 16384-target subset, full-catalog exact ranks; not final validation')
    meta_path=run/'run_config.json'
    if meta_path.exists(): assert json.loads(meta_path.read_text())==metadata,'Run configuration/version mismatch; do not overwrite'
    else: b09f_atomic_json(meta_path,metadata)
    order=b09f_order(n,cfg['order_seed'],cfg['order_epoch'])
    order_sha=hashlib.sha256(memoryview(order).cast('B')).hexdigest()
    valpop=TB_DATASETS['val'].positions
    valix=np.sort(np.random.default_rng(cfg['validation_seed']).choice(len(valpop),cfg['validation_size'],replace=False))
    valpos=valpop[valix]; val_sha=hashlib.sha256(memoryview(np.ascontiguousarray(valpos)).cast('B')).hexdigest()
    # Preserve the exact code on Drive for future restoration.
    scripts=run/'scripts'; scripts.mkdir(exist_ok=True)
    for name in ('B09C_Taobao_Loader.py','B09D_TRACE_Taobao_Architecture.py','B09E_Taobao_GPU_Profiling.py','B09F_Taobao_Resumable_Training.py','B09F_Taobao_Resumable_Training_v2.py'):
        src=Path('/content')/name
        if src.is_file():
            dst=scripts/name
            if dst.exists(): assert b09f_sha(src)==b09f_sha(dst),f'Script differs: {name}'
            else: shutil.copyfile(src,dst)
    print('B09F v2 — TAOBAO RESUMABLE FIRST PASS |',gpu,flush=True)
    print(f'Full pass: {steps:,} steps | Requested cumulative stop: {stop:,} | fixed validation sample: {len(valpos):,}',flush=True)
    print('No test inference; no checkpoint selection in this pilot.',flush=True)
    print('v2: Direct Drive API, server checksum receipts, two versioned checkpoints + preserved legacy.',flush=True)
    cloud=B09FCloud()
    cloud.quota(8_500_000_000)
    restored=cloud.restore(local)
    model=opts=ck=None
    start=time.monotonic(); completed=0; sums=np.zeros(4,dtype=np.float64); count=0
    try:
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
        torch.manual_seed(cfg['seed']); torch.cuda.manual_seed_all(cfg['seed'])
        model=copy.deepcopy(tb_model).to(device).train(); opts=tb_make_optimizers(model,cfg['mode'],cfg)
        ng=torch.Generator(device=device).manual_seed(cfg['negative_seed'])
        # Local can be newer after a failed Drive write; prefer durable Drive unless
        # local step is demonstrably newer (both candidates must match metadata).
        chosen=restored
        tmp=torch.load(chosen,map_location='cpu',weights_only=True,mmap=True)
        assert tmp['metadata']==metadata and tmp['order_sha256']==order_sha and tmp['val_sha256']==val_sha
        del tmp
        if chosen is not None:
            ck=torch.load(chosen,map_location='cpu',weights_only=True,mmap=True)
            completed=int(ck['step']); assert 0<=completed<=steps and completed<=stop
            model.load_state_dict(ck['model'],strict=True)
            for opt,state in zip(opts,ck['optimizers'],strict=True): opt.load_state_dict(state)
            torch.set_rng_state(ck['cpu_rng']); torch.cuda.set_rng_state(ck['cuda_rng'],device)
            ng.set_state(ck['negative_rng']); sums=np.asarray(ck['loss_sums'],dtype=np.float64); count=int(ck['loss_count'])
            del ck; ck=None; gc.collect()
            assert count==min(completed*bs,n)
            print(f'Resumed step {completed:,} | {count:,} distinct targets already processed | {chosen}',flush=True)
        def save():
            for opt in opts: opt.zero_grad(set_to_none=True)
            state=dict(metadata=metadata,order_sha256=order_sha,val_sha256=val_sha,step=completed,
                       model=model.state_dict(),optimizers=[opt.state_dict() for opt in opts],
                       cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(device),negative_rng=ng.get_state(),
                       loss_sums=sums.tolist(),loss_count=count,gpu=gpu)
            return cloud.save(state,local)
        t=time.monotonic(); seg=0; segloss=np.zeros(4); segcount=0; digest=None
        for s in range(completed,stop):
            ix=order[s*bs:min((s+1)*bs,n)]; batch=tb_collate(pop[ix]); m=len(ix)
            assert batch['targets']['known_item'].all()
            if s==0:
                with torch.sparse.check_sparse_tensor_invariants():
                    values=tb_train_step(model,opts,batch,ng,device,cfg,TB_N_ITEMS)
                audit=tb_gradient_audit(model,'sparse'); assert not audit['missing_gradients']
                print('Initial production gradient audit:',audit,flush=True)
            else: values=tb_train_step(model,opts,batch,ng,device,cfg,TB_N_ITEMS)
            vals=np.array([float(v.item()) for v in values]); assert np.isfinite(vals).all(),vals
            sums+=vals*m; count+=m; segloss+=vals*m; segcount+=m; completed=s+1; seg+=1
            if completed%100==0 or completed==stop:
                elapsed=time.monotonic()-t
                print(f'Step {completed:,}/{steps:,} | {count:,} targets | loss {segloss[0]/segcount:.5f} | {segcount/elapsed:,.1f} targets/s',flush=True)
                t=time.monotonic(); segloss[:]=0; segcount=seg=0
            if completed%2048==0 or completed==stop:
                digest=save(); t=time.monotonic(); segloss[:]=0; segcount=seg=0
        # If no new updates, ensure a newer local checkpoint is mirrored before validation.
        if digest is None:
            digest=b09f_sha(chosen)
        for opt in opts: opt.zero_grad(set_to_none=True)
        # Release Adam moment tensors before exact validation to keep memory headroom.
        train_peak=torch.cuda.max_memory_reserved(device)/2**30
        del opts; opts=None; gc.collect(); torch.cuda.empty_cache()
        result=b09f_validate(model,valpos,device,cfg)
        report=dict(metadata=metadata,order_sha256=order_sha,val_sha256=val_sha,checkpoint_sha256=digest,
                    cumulative_steps=completed,distinct_training_targets=count,training_fraction=count/n,
                    full_pass_complete=(completed==steps),mean_train_loss=(sums/count).tolist(),
                    sample_validation=result,gpu=gpu,peak_training_reserved_gib=train_peak,
                    elapsed_seconds=time.monotonic()-start,test_inference=False,checkpoint_selection=False)
        b09f_atomic_json(run/f'pilot_step_{completed:06d}.json',report)
        print('Fixed-sample validation:',json.dumps(result,indent=2),flush=True)
        print(f'B09F STAGE COMPLETE | {count:,}/{n:,} targets ({count/n:.3%}) | {run}',flush=True)
        print('This is a partial first-pass result unless full_pass_complete=True. No test inference.',flush=True)
        return report
    finally:
        del model,opts,ck; gc.collect(); torch.cuda.empty_cache()


if __name__=='__main__': B09F_AUDIT=b09f_run()
