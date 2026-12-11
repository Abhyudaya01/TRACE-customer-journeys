# B08 — Frozen checkpoint evaluation and same-protocol baseline audit.
# Requires completed B04–B07 in current runtime. No training or test tuning.
import copy, hashlib, json, time, os
from pathlib import Path
import numpy as np
import torch

B08_DIR = Path('/content/drive/MyDrive/TRACE_BITRec/audits/retailrocket_b08_v1')
B08_DIR.mkdir(parents=True, exist_ok=True)
B08_KEYS = ('hr@10','hr@50','ndcg@10','ndcg@50','mrr')


def b08_audit_histories():
    a = RR_ARRAYS
    assert np.all((a['item'] >= 1) & (a['item'] <= N_ITEMS+1))
    # Verify full training-only vocabulary, not just targets.
    assert np.array_equal(np.unique(a['raw_item'][a['event_role']==0]), a['item_vocabulary'])
    known = a['item'] >= 2
    assert np.array_equal(a['item_vocabulary'][a['item'][known]-2], a['raw_item'][known])
    assert not np.isin(a['raw_item'][~known], a['item_vocabulary']).any()
    for role, split in enumerate(('train','val','test')):
        p = np.asarray(RR_DATASETS[split].positions, dtype=np.int64)
        expected = np.flatnonzero((a['event_role']==role)&(a['history_stop']>a['user_start']))
        assert np.array_equal(p, expected)
        for off in range(0,len(p),16384):
            q=p[off:off+16384]; stop=a['history_stop'][q].astype(np.int64)
            n=np.minimum(stop-a['user_start'][q], SEQ_LEN)
            assert np.all((stop<=q)&(n>0))
            idx=stop[:,None]-n[:,None]+np.arange(SEQ_LEN)[None,:]
            valid=np.arange(SEQ_LEN)[None,:]<n[:,None]
            ix=idx[valid]
            assert np.all(a['uid'][ix]==np.repeat(a['uid'][q],n))
            assert np.all(a['timestamp'][ix]<np.repeat(a['timestamp'][q],n))
            assert np.all(a['event_role'][ix] <= (1 if role==2 else 0))
        print(f'  {split}: {len(p):,} targets | full retained-history audit PASSED')
    for split in ('val','test'):
        p=RR_DATASETS[split].positions
        assert np.array_equal(p[a['behavior'][p]==3],RR_DATASETS[split+'_purchase'].positions)


def b08_popularity():
    # Counts of ALL training events, including singleton users; no held-out labels.
    a=RR_ARRAYS
    counts=np.bincount(a['item'][a['event_role']==0],minlength=N_ITEMS+2)
    ids=np.arange(2,N_ITEMS+2,dtype=np.int64)
    order=ids[np.lexsort((ids,-counts[ids]))]
    ranks=np.zeros(N_ITEMS+2,dtype=np.int64)
    ranks[order]=np.arange(1,N_ITEMS+1)
    return ranks


def b08_recency_ranks(items, valid, target, pop):
    # Full catalog permutation: distinct known history IDs, most recent first;
    # remaining IDs sorted by training popularity and ascending item ID.
    # OOV/padding are never candidates. Ranks are 0 for OOV targets.
    t=np.asarray(target,dtype=np.int64)
    h=np.where(valid,items,0)
    used=np.zeros_like(h,dtype=bool)
    n=np.zeros(len(t),dtype=np.int64)
    rank=np.zeros_like(n); removed_above=np.zeros_like(n)
    for j in range(h.shape[1]-1,-1,-1):
        v=h[:,j]
        fresh=(v>=2)&~((h[:,j+1:]==v[:,None])&used[:,j+1:]).any(axis=1)
        used[:,j]=fresh
        n+=fresh
        hit=fresh&(v==t)
        rank[hit]=n[hit]
        removed_above+=fresh&(pop[v]<pop[t])
    return np.where(t>=2,np.where(rank>0,rank,n+pop[t]-removed_above),0)


def b08_baseline_test():
    pop=np.array([0,0,1,2,3,4,5])
    h=np.array([[3,2,3,0],[3,2,3,0],[3,2,3,0],[1,0,0,0]])
    t=np.array([3,2,4,1])
    assert b08_recency_ranks(h,h!=0,t,pop).tolist()==[1,2,3,0]
    # Independent brute-force permutation checks.
    rng=np.random.default_rng(42)
    for _ in range(50):
        h=rng.integers(0,7,(20,5)); t=rng.integers(1,7,20)
        got=b08_recency_ranks(h,h!=0,t,pop)
        expected=[]
        for row,k in zip(h,t):
            seen=list(dict.fromkeys(int(i) for i in row[::-1] if i>=2))
            order=seen+[i for i in range(2,7) if i not in seen]
            expected.append(order.index(k)+1 if k>=2 else 0)
        assert np.array_equal(got,expected)


def b08_metrics(r):
    if len(r)==0: return None
    acc=RRRankTotals(); acc.add(r); return acc.result()


@torch.inference_mode()
def b08_eval(model, split, device, pop, bs=512):
    a=RR_ARRAYS; positions=RR_DATASETS[split].positions
    result={k:[] for k in ('position','rank_trace','rank_popularity','rank_recency','repeat','history_length','behavior','known','behavior_pred')}
    model.eval(); old=torch.get_float32_matmul_precision(); torch.set_float32_matmul_precision('highest')
    torch.cuda.synchronize(device); start=time.perf_counter()
    try:
        w=model.backbone.item.weight[2:].detach()
        assert w.shape==(N_ITEMS,RR_CFG['item_dim']) and w.dtype==torch.float32
        for off in range(0,len(positions),bs):
            p=positions[off:off+bs]; batch=rr_collate(p)
            cpu=batch['inputs']; labels=batch['targets']
            t=labels['item'].numpy(); v=cpu['valid'].numpy(); h=cpu['item'].numpy()
            repeat=((cpu['item_relation_id'].numpy()==a['relation_id'][p,None])&v).any(1)
            x,y=rr_move_batch(batch,device)
            with torch.autocast(device_type='cuda',enabled=False):
                out=model(x); scores=out['item_query'].float()@w.T
                assert torch.isfinite(scores).all().item()
                rank=rr_exact_ranks_from_scores(scores,y['item'],y['known_item'],chunk=16384)
                # Independent stable full sort on first 16 rows.
                if off==0:
                    m=min(16,len(p)); order=torch.argsort(scores[:m],dim=1,descending=True,stable=True)
                    ref=((order+2)==y['item'][:m,None]).to(torch.int64)
                    ref=(ref*torch.arange(1,N_ITEMS+1,device=device)[None,:]).sum(1)
                    assert torch.equal(rank[:m],ref), 'Independent rank audit failed'
                pred=out['behavior_logits'].argmax(-1).cpu().numpy()
            values=(p,rank.cpu().numpy(),pop[t],b08_recency_ranks(h,v,t,pop),repeat,v.sum(1),labels['behavior'].numpy(),labels['known_item'].numpy(),pred)
            for k,z in zip(result,values): result[k].append(np.array(z,copy=True))
            del scores,out,rank,x,y
            if (off//bs+1)%100==0: print(f'  {split}: {min(off+bs,len(positions)):,}/{len(positions):,}',flush=True)
        torch.cuda.synchronize(device)
        return {k:np.concatenate(z) for k,z in result.items()},time.perf_counter()-start
    finally: torch.set_float32_matmul_precision(old)


def b08_report(z):
    n=len(z['position']); k=z['known']; rep=z['repeat']; b=z['behavior']; h=z['history_length']
    masks={'all':np.ones(n,dtype=bool),'known_only':k,'repeat_in_last25':rep,
           'novel_in_last25':~rep,'known_repeat':k&rep,'known_novel':k&~rep,
           'view':b==0,'cart':b==1,'purchase':b==2,
           'purchase_repeat':(b==2)&rep,'purchase_novel':(b==2)&~rep,
           'history_1':h==1,'history_2_4':(h>=2)&(h<=4),'history_5_9':(h>=5)&(h<=9),'history_10_25':h>=10}
    report={}
    for group,mask in masks.items():
        report[group]={name:b08_metrics(z['rank_'+name][mask]) for name in ('trace','popularity','recency')}
    report['diagnostics']={'repeat_fraction':float(rep.mean()),'purchase_repeat_fraction':float(rep[b==2].mean()) if (b==2).any() else None,
                           'behavior_accuracy':float((z['behavior_pred']==b).mean())}
    return report


def b08_print(report):
    print(f'{"Group":23s} {"Model":12s} {"N":>9s} '+ ' '.join(f'{k:>9s}' for k in B08_KEYS))
    for group in ('all','purchase','repeat_in_last25','novel_in_last25','known_novel','purchase_repeat','purchase_novel','history_1','history_2_4','history_5_9','history_10_25'):
        for name,m in report[group].items():
            if m is not None: print(f'{group:23s} {name:12s} {m["n"]:9,d} '+ ' '.join(f'{m[k]:9.6f}' for k in B08_KEYS))
    print('Diagnostics:', report['diagnostics'])


def b08_run():
    print('='*75+'\nB08 — FROZEN RETAILROCKET TEST EVALUATION\n'+'='*75)
    assert B07_AUDIT['protocol_sha256']==PROTOCOL_SHA
    assert B07_AUDIT['best_epoch']==27 and B07_AUDIT['epochs_completed']==30
    assert PROTOCOL['exact_bitrec_protocol_verified'] is False
    b08_baseline_test(); rr_rank_unit_test(); b08_audit_histories()
    pop=b08_popularity()
    device=torch.device('cuda',torch.cuda.current_device())
    path=Path(B07_AUDIT['best_checkpoint']); assert path.name=='best_epoch_027.pt'
    ck=torch.load(path,map_location='cpu',weights_only=True)
    manifest=json.loads((path.parent/'run_config.json').read_text())
    assert ck['meta']==manifest and ck['epoch']==27 and manifest['protocol_sha256']==PROTOCOL_SHA
    assert manifest['model_config']==RR_CFG
    model=copy.deepcopy(rr_model).to(device); model.load_state_dict(ck['model'],strict=True); model.eval()
    initial_hash=rr_model_fingerprint(model)
    print('\nReproducing selected validation checkpoint BEFORE test inference')
    zv,vs=b08_eval(model,'val',device,pop); rv=b08_report(zv)
    for group in ('all','purchase'):
        got=rv[group]['trace']; expected=ck['validation'][group]
        assert all(got[k]==expected[k] for k in ('n','known','unknown'))
        assert all(abs(got[k]-expected[k])<1e-5 for k in B08_KEYS), (group,got,expected)
    print('Validation reproduction: PASSED'); b08_print(rv)
    del ck
    print('\nFrozen checkpoint test inference (no training or selection)')
    torch.cuda.reset_peak_memory_stats(device)
    zt,ts=b08_eval(model,'test',device,pop); rt=b08_report(zt)
    assert rt['all']['trace']['n']==406452 and rt['all']['trace']['unknown']==9431
    assert rt['purchase']['trace']['n']==6602
    assert initial_hash==rr_model_fingerprint(model)
    b08_print(rt)
    for split,z in [('val',zv),('test',zt)]:
        path_out=B08_DIR/f'{split}_ranks.npz'; tmp=path_out.with_suffix('.tmp')
        with open(tmp,'wb') as f: np.savez_compressed(f,**z)
        os.replace(tmp,path_out)
    audit=dict(protocol_sha256=PROTOCOL_SHA,checkpoint=str(path),checkpoint_sha256=b04_sha(path),epoch=27,
               parameter_count=sum(p.numel() for p in model.parameters()),validation=rv,test=rt,
               validation_seconds=vs,test_seconds=ts,peak_reserved_gib=torch.cuda.max_memory_reserved(device)/2**30,
               exact_bitrec_protocol_verified=False,training_performed=False,model_weights_unchanged=True,
               baselines={'popularity':'all train events, count descending then ID ascending','recency':'distinct known history IDs newest first, remaining catalog by train popularity'},
               notes='All targets included, OOV misses, same-time events excluded, repeats retained. Novel means absent from last 25 events, not necessarily entire history.')
    rr_atomic_json(audit,B08_DIR/'evaluation.json')
    print('\nB08 COMPLETE | audit:',B08_DIR/'evaluation.json')
    print('Test time:',round(ts,2),'s | no model training | frozen epoch 27')
    return audit

B08_AUDIT=b08_run()
