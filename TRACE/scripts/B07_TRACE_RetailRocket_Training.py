# B07 — TRACE RetailRocket production training, exact validation and checkpointing
# Run after B06. No test inference or test-driven decisions.
import copy
import gc
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

RR_B07_CFG = dict(RR_TRAIN_CFG)
RR_B07_CFG.update(batch_size=int(RR_TRAIN_BATCH_SIZE), max_epochs=30,
                  min_epochs=8, patience=5, min_delta=0.0,
                  warmup_epochs=1, min_lr_ratio=0.1,
                  eval_batch_size=512, rank_compare_chunk=16384,
                  selection_metric='ndcg@10', eval_precision='fp32',
                  tie_break='ascending_item_id', unknown_policy='count_as_miss',
                  run_id='retailrocket_trace_b07_v1')
RR_RUN_DIR = Path('/content/drive/MyDrive/TRACE_BITRec/checkpoints') / RR_B07_CFG['run_id']
RR_LAST_CHECKPOINT = RR_RUN_DIR / 'last.pt'
RR_B07_AUDIT_PATH = Path('/content/drive/MyDrive/TRACE_BITRec/audits/retailrocket_training_audit.json')


def rr_atomic_torch_save(obj, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as f:
        torch.save(obj, f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def rr_atomic_json(obj, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=2, allow_nan=False); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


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


def rr_rank_unit_test():
    scores = torch.tensor([[3.,3.,1.,0.], [4.,2.,1.,5.], [1.,1.,1.,1.], [0.,1.,2.,3.]])
    target = torch.tensor([3, 2, 5, 1]); known = torch.tensor([True,True,True,False])
    ranks = rr_exact_ranks_from_scores(scores,target,known,chunk=2)
    assert ranks.tolist() == [2,2,4,0], ranks
    t = RRRankTotals(); t.add(ranks.numpy()); v=t.result()
    assert v['n']==4 and v['unknown']==1 and abs(v['hr@10']-.75)<1e-12
    assert abs(v['mrr']-(.5+.5+.25)/4)<1e-12
    assert abs(v['ndcg@10']-(2/math.log2(3)+1/math.log2(5))/4)<1e-12
    t = RRRankTotals(); t.add(np.array([1,10,11,50,51,0])); v=t.result()
    assert abs(v['hr@10']-2/6)<1e-12 and abs(v['hr@50']-4/6)<1e-12
    assert abs(v['mrr']-(1+1/10+1/11+1/50+1/51)/6)<1e-12


@torch.inference_mode()
def rr_evaluate_exact(model, positions, device, batch_size=512, compare_chunk=16384,
                      progress_every=50):
    """Full catalog FP32 scoring, bounded by one batch, no test call in B07.
    Single positive per example. Purchase subset is computed in the same pass.
    """
    model.eval()
    old_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    totals = RRRankTotals(); purchases = RRRankTotals(); correct = 0
    start = time.perf_counter(); torch.cuda.synchronize(device)
    try:
        w = model.backbone.item.weight[2:].detach()
        assert w.shape == (N_ITEMS, RR_CFG['item_dim']) and w.dtype == torch.float32
        for i in range(0, len(positions), batch_size):
            x, y = rr_move_batch(rr_collate(positions[i:i+batch_size]),device)
            # No BF16 or TF32 here; FP32 rank comparisons and deterministic ID ties.
            with torch.autocast(device_type='cuda', enabled=False):
                out=model(x)
                q=out['item_query'].float()
                scores=q @ w.T  # identical tied-embedding dot product to B05
                assert torch.isfinite(scores).all().item(), 'Nonfinite validation score'
                rank=rr_exact_ranks_from_scores(scores,y['item'],y['known_item'],chunk=compare_chunk)
                correct += int((out['behavior_logits'].argmax(-1)==y['behavior']).sum().item())
            r=rank.cpu().numpy(); b=y['behavior'].cpu().numpy()
            totals.add(r); purchases.add(r[b==2])
            del scores, out, q, rank, x, y
            if progress_every and ((i//batch_size+1)%progress_every==0):
                print(f'  validation {totals.n:,}/{len(positions):,}', flush=True)
        torch.cuda.synchronize(device)
        assert totals.n==len(positions)
        return dict(all=totals.result(), purchase=purchases.result() if purchases.n else None,
                    behavior_accuracy=correct/totals.n, seconds=time.perf_counter()-start)
    finally:
        torch.set_float32_matmul_precision(old_precision)


def rr_b07_lr(step, steps_per_epoch, cfg):
    warm=cfg['warmup_epochs']*steps_per_epoch
    total=cfg['max_epochs']*steps_per_epoch
    if step < warm: return cfg['lr']*(step+1)/max(1,warm)
    p=min(1.,(step-warm)/max(1,total-warm-1))
    return cfg['lr']*(cfg['min_lr_ratio']+(1-cfg['min_lr_ratio'])*.5*(1+math.cos(math.pi*p)))


def rr_b07_train_epoch(model, optimizer, device, epoch, cfg):
    model.train()
    # Epoch-derived RNG streams make epoch-boundary resume independent of previous
    # notebook operations. GPU kernels need not be bitwise deterministic.
    seed=int(cfg['seed'])+1009*epoch
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    ng=torch.Generator(device=device).manual_seed(seed+37)
    positions=RR_DATASETS['train'].positions
    order=np.random.default_rng(seed+71).permutation(len(positions))
    bs=cfg['batch_size']; steps=math.ceil(len(positions)/bs)
    sums=np.zeros(4,dtype=np.float64); n=0
    torch.cuda.synchronize(device); start=time.perf_counter()
    for s, off in enumerate(range(0,len(order),bs)):
        p=positions[order[off:off+bs]]
        batch=rr_collate(p)
        assert batch['targets']['known_item'].all()
        lr=rr_b07_lr((epoch-1)*steps+s,steps,cfg)
        for g in optimizer.param_groups: g['lr']=lr
        values=rr_train_step(model,optimizer,batch,ng,device,cfg)
        vals=torch.stack([v.float() for v in values]).cpu().numpy().astype(np.float64)
        assert np.isfinite(vals).all(), f'Nonfinite loss/gradient: {vals}'
        sums+=vals*len(p); n+=len(p)
        if (s+1)%100==0 or s+1==steps:
            print(f'  train {s+1:4d}/{steps} | loss {sums[0]/n:.4f} | lr {lr:.2e}',flush=True)
    torch.cuda.synchronize(device)
    assert n==len(positions)
    elapsed=time.perf_counter()-start
    return dict(n=n,steps=steps,loss=float(sums[0]/n),item_loss=float(sums[1]/n),
                behavior_loss=float(sums[2]/n),preclip_grad_norm=float(sums[3]/n),
                final_lr=lr,seconds=elapsed,examples_per_second=n/elapsed)


def rr_b07_cpu_state(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def rr_run_b07():
    cfg=RR_B07_CFG
    assert B06_AUDIT['protocol_sha256']==B05_AUDIT['protocol_sha256']==PROTOCOL_SHA
    assert B06_AUDIT['initial_model_sha256']==rr_model_fingerprint(rr_model), 'B05 weights have changed'
    assert cfg['batch_size']==1024 and cfg['precision']=='bf16'
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert len(RR_DATASETS['train'])==741357 and len(RR_DATASETS['val'])==200191
    rr_rank_unit_test()
    print('='*75); print('B07 — TRACE RETAILROCKET TRAINING'); print('='*75)
    print('Rank/metric unit test: PASSED')
    print('GPU:',torch.cuda.get_device_name(), '| batch:',cfg['batch_size'], '| negatives:',cfg['num_negatives'])
    print('Full validation population:',len(RR_DATASETS['val']), '| catalog:',N_ITEMS)
    print('Checkpoint selection: all-target validation NDCG@10 | test inference: NONE')
    print('Checkpoint directory:',RR_RUN_DIR)
    RR_RUN_DIR.mkdir(parents=True,exist_ok=True)
    device=torch.device('cuda',torch.cuda.current_device())
    gc.collect(); torch.cuda.empty_cache()
    model=copy.deepcopy(rr_model).to(device)
    optimizer=rr_make_optimizer(model,cfg)
    meta=dict(protocol_sha256=PROTOCOL_SHA,original_source_sha256=B05_AUDIT['original_source_sha256'],
              initial_model_sha256=B06_AUDIT['initial_model_sha256'],model_config=RR_CFG,train_config=cfg,
              parameter_count=sum(p.numel() for p in model.parameters()))
    manifest_path=RR_RUN_DIR/'run_config.json'
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text())==meta, 'Existing run configuration differs. Use a new run_id.'
    else: rr_atomic_json(meta,manifest_path)
    history=[]; best_score=-1.; best_epoch=0; best_name=None; stale=0; start_epoch=1; stopped=False
    if RR_LAST_CHECKPOINT.exists():
        ck=torch.load(RR_LAST_CHECKPOINT,map_location='cpu',weights_only=True)
        assert ck['meta']==meta, 'Checkpoint configuration mismatch'
        model.load_state_dict(ck['model'],strict=True); optimizer.load_state_dict(ck['optimizer'])
        history=ck['history']; best_score=ck['best_score']; best_epoch=ck['best_epoch']; best_name=ck['best_name']
        stale=ck['stale']; start_epoch=ck['epoch']+1; stopped=ck['stopped']
        assert (RR_RUN_DIR/best_name).is_file(), 'Best checkpoint referenced by last.pt is missing'
        del ck
        print(f'Resuming from epoch {start_epoch}; best epoch {best_epoch}; early-stopped={stopped}',flush=True)
    else: print('Starting from untouched B05 scratch initialization.',flush=True)
    for epoch in range(start_epoch,cfg['max_epochs']+1):
        if stopped: break
        print(f'\nEPOCH {epoch:02d}/{cfg["max_epochs"]}',flush=True)
        torch.cuda.reset_peak_memory_stats(device)
        tr=rr_b07_train_epoch(model,optimizer,device,epoch,cfg)
        train_peak_alloc=torch.cuda.max_memory_allocated(device)/2**30
        train_peak_reserved=torch.cuda.max_memory_reserved(device)/2**30
        optimizer.zero_grad(set_to_none=True)
        va=rr_evaluate_exact(model,RR_DATASETS['val'].positions,device,
                             cfg['eval_batch_size'],cfg['rank_compare_chunk'])
        assert va['all']['n']==200191 and va['all']['unknown']==3742
        assert va['purchase']['n']==2611
        score=va['all'][cfg['selection_metric']]
        improved=score>best_score+cfg['min_delta']
        old_best=best_name
        if improved:
            best_score=float(score); best_epoch=epoch; stale=0
            best_name=f'best_epoch_{epoch:03d}.pt'
            rr_atomic_torch_save(dict(meta=meta,epoch=epoch,model=rr_b07_cpu_state(model),validation=va),RR_RUN_DIR/best_name)
        else: stale+=1
        stopped=epoch>=cfg['min_epochs'] and stale>=cfg['patience']
        row=dict(epoch=epoch,train=tr,validation=va,best_epoch=best_epoch,improved=improved,
                 train_peak_allocated_gib=train_peak_alloc,train_peak_reserved_gib=train_peak_reserved,
                 epoch_peak_allocated_gib=torch.cuda.max_memory_allocated(device)/2**30,
                 epoch_peak_reserved_gib=torch.cuda.max_memory_reserved(device)/2**30)
        history.append(row)
        # Best is written before last; old best is retained until last commits.
        # If interrupted mid-epoch, resume from the previous complete epoch.
        rr_atomic_torch_save(dict(meta=meta,epoch=epoch,model=model.state_dict(),optimizer=optimizer.state_dict(),
                                 history=history,best_score=best_score,best_epoch=best_epoch,
                                 best_name=best_name,stale=stale,stopped=stopped),RR_LAST_CHECKPOINT)
        rr_atomic_json(history,RR_RUN_DIR/'history.json')
        if improved and old_best and old_best!=best_name:
            try: (RR_RUN_DIR/old_best).unlink(missing_ok=True)
            except OSError as e: print('Old best cleanup warning:',e)
        print(f'Epoch {epoch} | train loss {tr["loss"]:.5f} | item {tr["item_loss"]:.5f} | behavior {tr["behavior_loss"]:.5f}')
        print('  VAL ALL:', {k:round(v,6) for k,v in va['all'].items() if k not in ('n','known','unknown')})
        print('  VAL PURCHASE:',{k:round(v,6) for k,v in va['purchase'].items() if k not in ('n','known','unknown')})
        print(f'  train {tr["seconds"]:.1f}s | validation {va["seconds"]:.1f}s | train peak reserved {train_peak_reserved:.2f} GiB | best epoch {best_epoch} | stale {stale}/{cfg["patience"]}',flush=True)
        if stopped: print('Early stopping triggered.',flush=True); break
    assert history and best_name
    best_path=RR_RUN_DIR/best_name
    best=torch.load(best_path,map_location='cpu',weights_only=True)
    assert best['meta']==meta and best['epoch']==best_epoch
    model.load_state_dict(best['model'],strict=True); model.eval(); del best,optimizer
    assert rr_model_fingerprint(rr_model)==meta['initial_model_sha256'], 'Original B05 model changed'
    audit=dict(**meta,epochs_completed=len(history),best_epoch=best_epoch,best_validation_ndcg10=best_score,
               best_checkpoint=str(best_path),last_checkpoint=str(RR_LAST_CHECKPOINT),early_stopped=stopped,
               history=history,validation_policy='all targets; full training catalog; repeat items retained; OOV misses',
               test_model_inference=False,original_b05_model_unchanged=True,
               train_seconds=sum(r['train']['seconds'] for r in history),
               validation_seconds=sum(r['validation']['seconds'] for r in history))
    rr_atomic_json(audit,RR_B07_AUDIT_PATH)
    print('\n'+'='*75); print('B07 COMPLETE — NO TEST INFERENCE'); print('='*75)
    print('Epochs completed:',len(history),'| best epoch:',best_epoch)
    print('Best validation metrics:',history[best_epoch-1]['validation']['all'])
    print('Best purchase validation metrics:',history[best_epoch-1]['validation']['purchase'])
    print('Best checkpoint:',best_path); print('Resumable checkpoint:',RR_LAST_CHECKPOINT)
    print('Audit saved:',RR_B07_AUDIT_PATH)
    return model,audit,best_path


rr_trained_model, B07_AUDIT, RR_BEST_CHECKPOINT = rr_run_b07()
