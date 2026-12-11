# B09E — full-catalog GPU training feasibility; disposable scratch trials only.
import copy, gc, hashlib, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F

TB_PROFILE_CFG = dict(lr=3e-4, weight_decay=.01, behavior_weight=.1,
                      num_negatives=4096, grad_clip=1., warmup_steps=3,
                      timed_steps=8, max_reserved_fraction=.85, seed=42,
                      batch_sizes=[256,512,1024], precision='bf16')


def tb_sampled_item_loss(model, q, target, negatives, catalog_size):
    # Same importance-corrected sampled partition as RetailRocket B06.
    # Accidental positives contribute zero negative mass; duplicate draws count.
    pos=model.score_targets(q,target).float()
    neg=model.score_candidates(q,negatives).float()
    neg=(neg+math.log(catalog_size/negatives.numel())).masked_fill(target[:,None]==negatives[None,:],float('-inf'))
    return (torch.logsumexp(torch.cat([pos[:,None],neg],1),1)-pos).mean()


def tb_make_optimizers(model, mode, cfg):
    w=model.backbone.item.weight
    model.backbone.item.sparse=(mode=='sparse')
    if mode=='dense':
        return [torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'],fused=True)]
    if mode!='sparse': raise ValueError(mode)
    other=[p for p in model.parameters() if p is not w]
    return [torch.optim.SparseAdam([w],lr=cfg['lr']),
            torch.optim.AdamW(other,lr=cfg['lr'],weight_decay=cfg['weight_decay'],fused=True)]


def tb_clip_gradients(model, max_norm):
    # Sparse gradients must be coalesced before taking the norm. Do not
    # densify. Reserved tokens 0/1 are never optimized in sparse mode.
    w=model.backbone.item.weight
    if w.grad is not None and w.grad.is_sparse:
        g=w.grad.coalesce(); keep=g.indices()[0]>=2
        w.grad=torch.sparse_coo_tensor(g.indices()[:,keep],g.values()[keep],g.shape,device=g.device).coalesce()
    values=[]
    for p in model.parameters():
        if p.grad is None: continue
        values.append(p.grad.values() if p.grad.is_sparse else p.grad)
    norm=torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(v.detach(),2) for v in values]),2)
    if not torch.isfinite(norm).item(): raise FloatingPointError('Nonfinite global gradient norm')
    factor=(max_norm/(norm+1e-6)).clamp(max=1.)
    with torch.no_grad():
        for v in values: v.mul_(factor)
    return norm.detach()


def tb_train_step(model, optimizers, batch, generator, device, cfg, n_items):
    x={k:v.to(device,non_blocking=True) for k,v in batch['inputs'].items()}
    y={k:v.to(device,non_blocking=True) for k,v in batch['targets'].items()}
    for opt in optimizers: opt.zero_grad(set_to_none=True)
    neg=torch.randint(2,n_items+2,(cfg['num_negatives'],),device=device,generator=generator)
    with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=(device.type=='cuda' and cfg['precision']=='bf16')):
        out=model(x)
        il=tb_sampled_item_loss(model,out['item_query'],y['item'],neg,n_items)
        bl=F.cross_entropy(out['behavior_logits'].float(),y['behavior'])
        loss=il+cfg['behavior_weight']*bl
    loss.backward()
    norm=tb_clip_gradients(model,cfg['grad_clip'])
    for opt in optimizers: opt.step()
    return [v.detach() for v in (loss,il,bl,norm)]


def tb_gradient_audit(model, mode):
    groups={'item':'backbone.item.','relational':'backbone.blocks.','fusion':'backbone.fusion.',
            'experts':'experts.','gates':'gates.','item_head':'item_head.','behavior_head':'behavior_head.'}
    totals={k:0. for k in groups}; missing=[]
    for name,p in model.named_parameters():
        if p.grad is None: missing.append(name); continue
        v=p.grad.coalesce().values() if p.grad.is_sparse else p.grad
        assert torch.isfinite(v).all().item(),name
        for k,pre in groups.items():
            if name.startswith(pre): totals[k]+=float(v.norm().item())**2
    totals={k:math.sqrt(v) for k,v in totals.items()}
    assert all(v>0 and math.isfinite(v) for v in totals.values()),totals
    w=model.backbone.item.weight
    assert w.grad.is_sparse==(mode=='sparse')
    assert not torch.count_nonzero(w[:2]).item()
    return dict(group_postclip_norms=totals,missing_gradients=missing,
                sparse_gradient=bool(w.grad.is_sparse),
                sparse_rows=int(w.grad.coalesce()._nnz()) if w.grad.is_sparse else None)


def tb_fingerprint(model):
    h=hashlib.sha256()
    for name,v in model.state_dict().items():
        h.update(name.encode()); a=v.detach().cpu().contiguous().numpy()
        h.update(memoryview(a).cast('B'))
    return h.hexdigest()


def tb_profile_trial(mode,bs,device,cfg):
    model=opts=batch=None
    try:
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
        model=copy.deepcopy(tb_model).to(device).train()
        opts=tb_make_optimizers(model,mode,cfg)
        generator=torch.Generator(device=device).manual_seed(cfg['seed']+271)
        rng=np.random.default_rng(cfg['seed']+391)
        pop=TB_DATASETS['train'].positions
        steps=cfg['warmup_steps']+cfg['timed_steps']
        ix=rng.choice(len(pop),size=(steps,bs),replace=False)
        head_before=model.item_head[-1].weight.detach().clone()
        elapsed=[]; losses=[]; audit=None
        for step,indices in enumerate(ix):
            torch.cuda.synchronize(device); t=time.perf_counter()
            batch=tb_collate(pop[indices]); assert batch['targets']['known_item'].all()
            if step==0:
                row=int(batch['targets']['item'][0]); item_before=model.backbone.item.weight[row].detach().clone()
            metrics=tb_train_step(model,opts,batch,generator,device,cfg,TB_N_ITEMS)
            torch.cuda.synchronize(device); dt=time.perf_counter()-t
            vals=[float(v.item()) for v in metrics]; assert all(math.isfinite(v) for v in vals),vals
            if step==0:
                audit=tb_gradient_audit(model,mode)
                assert not torch.equal(head_before,model.item_head[-1].weight)
                assert not torch.equal(item_before,model.backbone.item.weight[row]),'Target row did not update'
            if step>=cfg['warmup_steps']: elapsed.append(dt); losses.append(vals)
        reserved=torch.cuda.max_memory_reserved(device); allocated=torch.cuda.max_memory_allocated(device)
        total=torch.cuda.get_device_properties(device).total_memory
        eps=bs*len(elapsed)/sum(elapsed)
        return dict(mode=mode,batch_size=bs,status='PASS',examples_per_second=eps,mean_step_seconds=float(np.mean(elapsed)),
                    reserved_gib=reserved/2**30,allocated_gib=allocated/2**30,reserved_fraction=reserved/total,
                    projected_full_epoch_hours=len(pop)/eps/3600,mean_losses=np.mean(losses,axis=0).tolist(),gradient_audit=audit)
    except torch.cuda.OutOfMemoryError as e:
        return dict(mode=mode,batch_size=bs,status='OOM',error=str(e)[:500])
    finally:
        del model,opts,batch
        gc.collect(); torch.cuda.empty_cache()


@torch.inference_mode()
def tb_profile_catalog(device):
    # Training prefixes only. Estimate cost of exact FP32 ranking by two
    # catalog passes: first gather each target score from its own matmul,
    # then count scores above it (ties favor smaller item ID).
    model=copy.deepcopy(tb_model).to(device).eval()
    try:
        bs=128; chunk=131072; repeats=3
        rng=np.random.default_rng(2026); pop=TB_DATASETS['train'].positions
        batch=tb_collate(pop[rng.choice(len(pop),bs,replace=False)])
        x={k:v.to(device) for k,v in batch['inputs'].items()}; target=batch['targets']['item'].to(device)
        w=model.backbone.item.weight; n=w.shape[0]
        def rank():
            q=model(x)['item_query'].float(); ts=torch.zeros(bs,device=device)
            for lo in range(2,n,chunk):
                hi=min(n,lo+chunk); scores=q@w[lo:hi].T
                inside=(target>=lo)&(target<hi)
                ts=torch.where(inside,scores.gather(1,(target-lo).clamp(0,hi-lo-1)[:,None]).squeeze(1),ts)
            r=torch.ones(bs,dtype=torch.long,device=device)
            for lo in range(2,n,chunk):
                hi=min(n,lo+chunk); scores=q@w[lo:hi].T
                ids=torch.arange(lo,hi,device=device)
                r+=((scores>ts[:,None])|((scores==ts[:,None])&(ids[None,:]<target[:,None]))).sum(1)
            assert ((r>=1)&(r<=n-2)).all().item()
        # Force FP32 math, no TF32 approximation.
        prior=torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision('highest'); rank(); torch.cuda.synchronize(device)
            t=time.perf_counter()
            for _ in range(repeats): rank()
            torch.cuda.synchronize(device); eps=bs*repeats/(time.perf_counter()-t)
        finally: torch.set_float32_matmul_precision(prior)
        return dict(status='PASS',batch_size=bs,catalog_chunk=chunk,examples_per_second=eps,
                    projected_val_hours=len(TB_DATASETS['val'])/eps/3600,projected_test_hours=len(TB_DATASETS['test'])/eps/3600,
                    training_prefixes_only=True,ranking_passes=2)
    except torch.cuda.OutOfMemoryError as e:
        return dict(status='OOM',error=str(e)[:500])
    finally:
        del model
        gc.collect(); torch.cuda.empty_cache()


def b09e_run():
    assert B09D_AUDIT['protocol_sha256']==TB_PROTOCOL_SHA==TB_EXPECTED_SHA
    assert all(p.device.type=='cpu' for p in tb_model.parameters())
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'Enable a BF16-capable GPU'
    device=torch.device('cuda',torch.cuda.current_device()); cfg=TB_PROFILE_CFG
    print('B09E — TAOBAO GPU FEASIBILITY |',torch.cuda.get_device_name(device),flush=True)
    print('GPU GiB:',round(torch.cuda.get_device_properties(device).total_memory/2**30,2),'| free GiB:',round(torch.cuda.mem_get_info(device)[0]/2**30,2),flush=True)
    print('Dense: fused AdamW all weights; sparse: SparseAdam item table (no weight decay), fused AdamW backbone/heads.',flush=True)
    before=tb_fingerprint(tb_model); mode_before=tb_model.training
    results=[]
    # One dense reference, then sparse batch sweep. No held-out metric used.
    with torch.random.fork_rng(devices=[device.index]):
        for mode,bs in [('dense',512)]+[('sparse',b) for b in cfg['batch_sizes']]:
            torch.manual_seed(cfg['seed']); print(f'Profiling {mode} | batch {bs}...',flush=True)
            r=tb_profile_trial(mode,bs,device,cfg); results.append(r)
            if r['status']=='PASS':
                print(f"PASS | {r['examples_per_second']:,.1f} targets/s | peak reserved {r['reserved_gib']:.2f} GiB | projected full epoch {r['projected_full_epoch_hours']:.2f} h",flush=True)
                print('Gradient audit:',r['gradient_audit'],flush=True)
            else: print('OOM:',r['error'],flush=True)
        print('Profiling full-catalog FP32 ranks on TRAIN prefixes only...',flush=True)
        catalog=tb_profile_catalog(device); print('Catalog profile:',catalog,flush=True)
    assert before==tb_fingerprint(tb_model) and tb_model.training==mode_before
    safe=[r for r in results if r['status']=='PASS' and r['reserved_fraction']<=cfg['max_reserved_fraction']]
    best=max(safe,key=lambda r:r['examples_per_second']) if safe else None
    audit=dict(protocol_sha256=TB_PROTOCOL_SHA,original_source_sha256=TB_SOURCE_SHA,initial_model_sha256=before,
               initial_model_unchanged=True,config=cfg,gpu=torch.cuda.get_device_name(device),trials=results,
               catalog_profile=catalog,fastest_safe_trial=best,production_training=False,heldout_inference=False,
               estimates='short-run extrapolations, exclude checkpoints and full-epoch shuffling; not a training commitment')
    p=TB_ROOT/'audits/taobao_gpu_profile_audit.json'; p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(audit,indent=2)); os.replace(tmp,p)
    print('B09E COMPLETE | audit:',p,flush=True)
    print('Fastest safe trial:',None if best is None else (best['mode'],best['batch_size'],best['projected_full_epoch_hours']),flush=True)
    print('Original scratch model unchanged; no validation/test inference or production training.',flush=True)
    return audit

if __name__=='__main__': B09E_AUDIT=b09e_run()
