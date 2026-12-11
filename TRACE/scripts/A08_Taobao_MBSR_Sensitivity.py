"""Frozen Taobao UserBehavior sensitivity; run in existing B09C/D/F notebook.
No training or test access. Same 16,384 validation positions and exact FP32
catalog ranking as the final B09F pilot. Reuses one checkpoint on GPU.
"""
import ast, contextlib, csv, gc, hashlib, json, os, time, types
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

A08_SHA = 'b9dcb0b64ff99872b40372342b45c4abcdc11ada136b2fd0852d9a003851e764'
A08_VARIANTS = ['TRACE','w/o Temporal Distance','w/o Recency Decay','w/o Conditioned Decay',
                'w/o Item Relations','w/o Heterogeneous Conditioning','w/o All Relational Biases',
                'w/o Engagement Branch','w/o Context Summary','w/o Adaptive Fusion','w/o Adaptive Expert Routing']
A08_KEYS = ['hr10','hr50','ndcg10','ndcg50','mrr']
A08_EXPECTED = dict(n=16384,known=16106,unknown=278,hr10=.0491943359375,
                    hr50=.130615234375,ndcg10=.024037456846732592,
                    ndcg50=.041741271947410584,mrr=.021717253357992128,
                    behavior_accuracy=.8746337890625)
A08_PURCHASE = dict(n=612,known=611,unknown=1,hr10=.07679738562091504,
                    hr50=.18137254901960784,ndcg10=.04012222790491109,
                    ndcg50=.062836172854926,mrr=.03538542153000345)


def a08_atomic(path,obj):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)); os.replace(tmp,path)


def a08_modified_forward(source,variant):
    """Patch only the original verified RelationalBlock.forward method."""
    cls=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='RelationalBlock')
    fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='forward')
    s=ast.unparse(fn)
    edits={
        'w/o Temporal Distance': ('self.time(buckets).permute(0, 3, 1, 2)', 'torch.zeros_like(self.time(buckets).permute(0, 3, 1, 2))'),
        'w/o Recency Decay': ('bias = bias - decay.reshape(-1, self.h, 1, 1) * torch.log1p(age)[:, None, None, :]', 'bias = bias'),
        'w/o Conditioned Decay': ('decay = F.softplus(self.decay + decay)', 'decay = F.softplus(self.decay)'),
        'w/o Item Relations': ('* repeated[:, None]', '* torch.zeros_like(repeated[:, None])'),
    }
    if variant not in edits: return None
    old,new=edits[variant]; assert s.count(old)==1,(variant,old)
    ns={'torch':torch,'F':F}; exec(compile(s.replace(old,new),'a08_relational_ablation','exec'),ns)
    return ns['forward']


@contextlib.contextmanager
def a08_ablate(model,variant,source):
    assert variant in A08_VARIANTS
    backbone=model.backbone; handles=[]; restores=[]
    def set_attr(obj,key,value):
        had=key in obj.__dict__; old=getattr(obj,key)
        restores.append(lambda: setattr(obj,key,old) if had else obj.__dict__.pop(key,None))
        setattr(obj,key,value)
    def set_cfg(key,value):
        old=backbone.cfg[key]; restores.append(lambda:backbone.cfg.__setitem__(key,old)); backbone.cfg[key]=value
    def zeros(module,args,out): return torch.zeros_like(out)
    try:
        f=a08_modified_forward(source,variant)
        if f is not None:
            for block in backbone.blocks: set_attr(block,'forward',types.MethodType(f,block))
        elif variant=='w/o Heterogeneous Conditioning':
            for block in backbone.blocks: set_attr(block,'heterogeneous',False)
        elif variant=='w/o All Relational Biases':
            for block in backbone.blocks: set_attr(block,'relational',False)
        elif variant=='w/o Engagement Branch': set_cfg('engagement',False)
        elif variant=='w/o Context Summary': set_cfg('summary',False)
        elif variant=='w/o Adaptive Fusion': handles.append(backbone.fusion.register_forward_hook(zeros))
        elif variant=='w/o Adaptive Expert Routing':
            for gate in model.gates: handles.append(gate.register_forward_hook(zeros))
        yield
    finally:
        for h in handles: h.remove()
        for restore in reversed(restores): restore()


def a08_check(result,expected,label):
    for k,v in expected.items():
        # Exact counts/hits and near-identical floating rank metrics; abort on drift.
        tol=0 if k in ('n','known','unknown') else 1e-7
        assert abs(result[k]-v)<=tol, f'{label}: {k} mismatch {result[k]} vs {v}'


def a08_csv(path,results):
    fields=['architecture','n','known','unknown',*A08_KEYS,'behavior_accuracy','seconds',
            'purchase_n','purchase_known','purchase_unknown',*['purchase_'+k for k in A08_KEYS],
            *['drop_pct_'+k for k in A08_KEYS]]
    tmp=path.with_suffix('.csv.tmp'); ref=results.get('TRACE')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for v in A08_VARIANTS:
            if v not in results: continue
            r=results[v]; p=r['purchase_subset']; row={'architecture':v,**{k:r[k] for k in ('n','known','unknown',*A08_KEYS,'behavior_accuracy','seconds')}}
            row.update({'purchase_'+k:p[k] for k in ('n','known','unknown',*A08_KEYS)})
            if ref: row.update({'drop_pct_'+k:100*(ref[k]-r[k])/ref[k] for k in A08_KEYS})
            w.writerow(row)
    os.replace(tmp,path)


def a08_run():
    for name in ('TB_ROOT','TB_CFG','TB_DATASETS','TB_PROTOCOL_SHA','TB_EXPECTED_SHA','TB_ORIGINAL_PATH',
                 'TB_SOURCE_SHA','TB_F_CONFIG','b09f_sha','b09f_validate','tb_collate'):
        assert name in globals(), f'Missing {name}; use same B09C/D/F runtime, do not rerun training'
    assert torch.cuda.is_available()
    assert TB_PROTOCOL_SHA==TB_EXPECTED_SHA
    root=Path(TB_ROOT); device=torch.device('cuda',torch.cuda.current_device())
    local=Path('/content/TRACE_BITRec/checkpoints/taobao_trace_b09f_pass1_v1/last.pt')
    path=Path(globals().get('A08_CHECKPOINT',local))
    assert path.is_file(), f'Local checkpoint missing: {path}; restore final verified file first'
    print('Verifying final checkpoint SHA256...',flush=True)
    assert b09f_sha(path)==A08_SHA, 'Wrong checkpoint or corrupt file'
    source_bytes=Path(TB_ORIGINAL_PATH).read_bytes(); assert hashlib.sha256(source_bytes).hexdigest()==TB_SOURCE_SHA
    source=source_bytes.decode('utf-8')
    ck=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    assert ck['step']==189686 and ck['loss_count']==97119135
    assert ck['metadata']['protocol_sha256']==TB_PROTOCOL_SHA and ck['metadata']['original_source_sha256']==TB_SOURCE_SHA
    assert ck['metadata']['model_config']==TB_CFG and ck['metadata']['train_config']==TB_F_CONFIG
    cfg=dict(TB_F_CONFIG); assert cfg['validation_size']==16384 and cfg['validation_seed']==20261207
    valpop=TB_DATASETS['val'].positions; assert len(valpop)==992730
    ix=np.sort(np.random.default_rng(cfg['validation_seed']).choice(len(valpop),cfg['validation_size'],replace=False))
    pos=np.ascontiguousarray(valpop[ix]); pos_sha=hashlib.sha256(memoryview(pos).cast('B')).hexdigest()
    assert pos_sha==ck['val_sha256'], 'Validation sample mismatch'
    # Reuse the final evaluation model if present; otherwise instantiate a single model.
    model=globals().get('TAOBAO_FINAL')
    if model is None:
        assert 'TBTRACERec' in globals()
        model=TBTRACERec(TB_CFG)
    model.load_state_dict(ck['model'],strict=True)
    del ck; gc.collect(); torch.cuda.empty_cache()
    model=model.to(device).eval().requires_grad_(False)
    globals()['TAOBAO_FINAL']=model
    assert model.backbone.item.weight.shape==(4127404,128)
    assert model.backbone.item.weight.dtype==torch.float32
    assert sum(p.numel() for p in model.parameters())==533312607
    assert model.backbone.cfg['engagement'] and model.backbone.cfg['summary']
    assert all(b.relational and b.heterogeneous for b in model.backbone.blocks)
    versions={k:p._version for k,p in model.named_parameters()}
    # Test reversible changes using a small batch; no ranking required for this smoke.
    x={k:v.to(device) for k,v in tb_collate(pos[:32])['inputs'].items()}
    with torch.inference_mode():
        baseline=model(x)['item_query'].clone()
        for v in A08_VARIANTS:
            with a08_ablate(model,v,source):
                q=model(x)['item_query']; assert torch.isfinite(q).all(),v
                print('SMOKE',v,'query MAE',float((q-baseline).abs().mean()),flush=True)
            torch.testing.assert_close(model(x)['item_query'],baseline,rtol=0,atol=0)
    del x,baseline,q
    out=root/'audits/taobao_component_sensitivity'/('final189686_'+pos_sha[:12]); out.mkdir(parents=True,exist_ok=True)
    meta=dict(checkpoint_sha256=A08_SHA,protocol_sha256=TB_PROTOCOL_SHA,source_sha256=TB_SOURCE_SHA,
              script_sha256=b09f_sha(Path(A08_SCRIPT_PATH)) if 'A08_SCRIPT_PATH' in globals() else None,
              validation_sha256=pos_sha,n=len(pos),validation_population=len(valpop),variants=A08_VARIANTS,
              rank_batch=cfg['rank_batch'],rank_chunk=cfg['rank_chunk'],gpu=torch.cuda.get_device_name(device),
              torch_version=str(torch.__version__),training=False,test_inference=False,
              ranking='full training catalog FP32, ascending item-ID ties, OOV misses, repeats retained',
              caveat='Frozen inference sensitivity, not independently retrained; context removal also removes conditioning input; engagement removal masks fusion branch, not all engagement inputs.')
    mp=out/'metadata.json'; rp=out/'results.json'
    if mp.exists(): assert json.loads(mp.read_text())==meta,'Run metadata mismatch; preserve old results'
    else: a08_atomic(mp,meta)
    results=json.loads(rp.read_text()) if rp.exists() else {}
    assert set(results)<=set(A08_VARIANTS)
    if 'TRACE' in results:
        a08_check(results['TRACE'],A08_EXPECTED,'saved reference'); a08_check(results['TRACE']['purchase_subset'],A08_PURCHASE,'saved purchases')
    print('OUTPUT:',out,flush=True)
    try:
        for v in A08_VARIANTS:
            if v in results: print('RESUMED',v,flush=True); continue
            print('EVALUATING',v,flush=True)
            with a08_ablate(model,v,source): r=b09f_validate(model,pos,device,cfg)
            model.eval() # original evaluator returns model in training mode
            assert r['n']==16384 and r['known']==16106 and r['purchase_subset']['n']==612
            assert versions=={k:p._version for k,p in model.named_parameters()},'Weights changed'
            if v=='TRACE':
                a08_check(r,A08_EXPECTED,'full TRACE'); a08_check(r['purchase_subset'],A08_PURCHASE,'TRACE purchase subset')
                print('REFERENCE REPRODUCED',flush=True)
            results[v]=r; a08_atomic(rp,results); a08_csv(out/'metrics.csv',results)
            print(json.dumps({'architecture':v,**r},indent=2),flush=True)
    finally: model.eval()
    a08_csv(out/'metrics.csv',results)
    print('\nFINAL TABLE | all targets | validation only',flush=True)
    print(f'{"Architecture":38s} '+ ' '.join(f'{k:>10s}' for k in A08_KEYS),flush=True)
    for v in A08_VARIANTS: print(f'{v:38s} '+ ' '.join(f'{results[v][k]:10.6f}' for k in A08_KEYS),flush=True)
    print('\nPURCHASE ONLY',flush=True)
    for v in A08_VARIANTS: print(f'{v:38s} '+ ' '.join(f'{results[v]["purchase_subset"][k]:10.6f}' for k in A08_KEYS),flush=True)
    print('A08 COMPLETE |',out,flush=True)
    return results

if __name__=='__main__': A08_RESULTS=a08_run()
