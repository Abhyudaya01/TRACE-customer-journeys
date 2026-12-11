"""A06 v3 — DCRMTA repository-faithful retrospective replay with frozen TRACE.
Original source pinned and hash-verified; no DCRMTA/CAMTA model inference.
Optional training-only ROI is reported separately. Not a published Table III reproduction.
"""
from pathlib import Path
import zipfile, pickle, hashlib, json, csv, time
import numpy as np

FRACTIONS=(1.,.8,.6,.5,.4,.25,.2,.125,.0625)
EXPECTED={'train':(164647,16400,643987),'test':(31913,3490,143496)}

def load(root,split):
    paths={}; values={}
    with zipfile.ZipFile(root) as z:
        for key in ('C','T','Y','cost'):
            suffix=f'data/{split}/{key}_{split}.pkl'
            candidates=[n for n in z.namelist() if n.replace('\\','/').endswith(suffix)]
            if len(candidates)!=1: raise ValueError((suffix,candidates))
            b=z.read(candidates[0]); paths[key]=hashlib.sha256(b).hexdigest(); values[key]=pickle.loads(b)
    C,T,Y,cost=(values[k] for k in ('C','T','Y','cost'))
    y=np.asarray(Y).reshape(-1)
    n=len(C); assert len(T)==len(cost)==len(y)==n and np.isin(y,[0,1]).all()
    lengths=np.array([len(c) for c in C],dtype=np.int64)
    assert np.all(lengths>0) and all(len(t)==len(c)==len(p) for c,t,p in zip(C,T,cost))
    assert (n,int(y.sum()),int(lengths.sum()))==EXPECTED[split], 'Released population mismatch'
    c0=np.concatenate(C).astype(float); assert np.isfinite(c0).all() and np.isin(c0,np.arange(10)).all()
    c=c0.astype(np.int64); t=np.concatenate(T).astype(float); p=np.concatenate(cost).astype(float)
    assert np.isfinite(t).all() and np.isfinite(p).all() and (p>0).all()
    ids=np.repeat(np.arange(n),lengths); multi=np.array([len(set(s))>1 for s in C])
    audit={'journeys':n,'positive':int(y.sum()),'touchpoints':len(c),'spend_raw':float(p.sum()),'positive_multi_campaign':int(np.sum(multi & (y==1))),'sha256':paths}
    return dict(c=c,t=t,p=p,y=y.astype(int),ids=ids,lengths=lengths,audit=audit)

def allocate(train):
    c,p,y,ids,L=(train[k] for k in ('c','p','y','ids','lengths'))
    if train['audit']['positive_multi_campaign']!=0: raise ValueError('Normalized-credit equivalence not established; actual model attribution required')
    costs=np.bincount(c,weights=p,minlength=10)
    credit=np.bincount(c,weights=y[ids]/L[ids],minlength=10)
    assert np.isclose(credit.sum(),y.sum()) and (costs>0).all()
    roi=credit/costs; return roi/roi.sum(), costs,credit

def replay(test,share,f):
    c,t,p,y,ids,L=(test[k] for k in ('c','t','p','y','ids','lengths'))
    n=len(y); budget=float(p.sum()*f); remaining=share*budget
    blocked=np.zeros(n,bool); accepted=np.zeros(n,np.int64); spend=0.
    # Stable order matches original flattened row order for timestamp ties.
    for i in np.argsort(t,kind='stable'):
        j=ids[i]; k=c[i]; cost=p[i]
        if blocked[j]: continue
        if remaining[k]>cost:
            remaining[k]-=cost; spend+=cost; accepted[j]+=1
        else: blocked[j]=True
    complete=accepted==L; touched=accepted>0
    cn=int(y[complete].sum()); frac=float(np.sum(y*accepted/L))
    assert cn<=frac+1e-8 and frac<=y.sum()+1e-8 and spend<=budget+1e-8
    return {'budget_fraction':f,'budget_raw':budget,'spend_raw':spend,'budget_utilization':spend/budget,'CPA_scaled1000':1000*spend/cn if cn else None,'CR_all':cn/n,'CN_completed':cn,'touched_journeys':int(touched.sum()),'completed_journeys':int(complete.sum()),'CR_touched':cn/int(touched.sum()) if touched.any() else None,'CR_completed':cn/int(complete.sum()) if complete.any() else None,'fractional_CN_diagnostic':frac,'fractional_CR_diagnostic':frac/n,'fractional_CPA_scaled1000_diagnostic':1000*spend/frac if frac else None}


MANIFEST = {('train', 'users'): ('U_train_new.pkl', 'e22acf6544ecc65ec439e2c7b254c9a017f6c0b9a41409878c01952c93e7f380'), ('train', 'campaigns'): ('C_train.pkl', '7856541e9d2f3f215babf9ce9a9c17e9c4da8b1745ad47fae85c8aced6e0cf71'), ('train', 'timestamps'): ('T_train.pkl', '26a46e68a5d9eb1ab1240170f51d428e62e021e863b0251d8d955526ce22e245'), ('train', 'labels'): ('Y_train.pkl', '3737b7c3c0ead1108791e31e936e5e8dc17de5aaaae37bbfafbc732fa522cb76'), ('train', 'costs'): ('cost_train.pkl', '3ee36e26abee5feec3eab97ee1ac24518bc211d6173dd96087b7150183062276'), ('train', 'categories'): ('cat1_9_train_new.pkl', '0138de1973b8af8176a4c4d6a29063d45ab9afd85599edda467ed6c4b1f271cb'), ('test', 'users'): ('U_test_new.pkl', 'c79b46e3c42aae7309d178456b9f75b43c285c14fc18e3abb693bffb98414cfc'), ('test', 'campaigns'): ('C_test.pkl', 'eb955402ab75476b7f5a641bbc5ef9bd16b6a2b085ada727c13614fde8d9ea6b'), ('test', 'timestamps'): ('T_test.pkl', '59721988ed024bb684d9755e4eb77b95fc660329013d3a035e5c8714a27fa35f'), ('test', 'labels'): ('Y_test.pkl', 'f0abd902719e83a5fdeff342c3f1a7456edaedaf345e834d2dc7766c69fa6287'), ('test', 'costs'): ('cost_test.pkl', 'c1b0c45b88675fdf6f5dbbebcf6327f52a4c862c4fcacafae957dadb7525da8c'), ('test', 'categories'): ('cat1_9_test_new.pkl', '9dc59c3592dc0e13252330359efc2415767d08956b12ec427b4b399634c2851c')}

import importlib.util
from datetime import datetime, timezone
import torch
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss

TRACE_SHA = 'eb41e9179755132a037e801b34166046c5907dc614cc862c0e72fde2f7135d25'
SOURCE_SHA = '61799899164e581f816956da2f1cead589643561dd6f60a638f5da9756f37a71'

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def load_verified(archive):
    # Only use the original trusted release. Verify bytes before unpickling.
    data = {'train': {}, 'test': {}}
    with zipfile.ZipFile(archive) as z:
        for (split, feature), (filename, expected) in MANIFEST.items():
            suffix = f'data/{split}/{filename}'
            matches = [n for n in z.namelist() if n.replace('\\','/').endswith(suffix)]
            if len(matches) != 1: raise ValueError((suffix, matches))
            raw = z.read(matches[0])
            if hashlib.sha256(raw).hexdigest() != expected: raise ValueError(f'Hash mismatch {suffix}')
            data[split][feature] = pickle.loads(raw)
    print('All 12 original dataset file hashes verified.', flush=True)
    return data

def import_original(path):
    if sha(path) != SOURCE_SHA: raise ValueError('Original architecture source hash mismatch')
    spec = importlib.util.spec_from_file_location('trace_recovered', path)
    pub = importlib.util.module_from_spec(spec); spec.loader.exec_module(pub)
    return pub

@torch.inference_mode()
def predict(model, store, ids, device, batch=32, progress=False):
    # Same contiguous order and batch size as original test implementation.
    out=[]; start=time.monotonic()
    for i in range(0,len(ids),batch):
        b=store.batch(ids[i:i+batch],device,temporal=False)
        out.append(model(b)[0].float().cpu().numpy())
        if progress and (i//batch+1)%100==0:
            print(f'Inference {min(i+batch,len(ids)):,}/{len(ids):,} | {time.monotonic()-start:.1f}s',flush=True)
    x=np.concatenate(out).astype(np.float64)
    assert np.isfinite(x).all()
    return expit(x)

@torch.inference_mode()
def empty_probability(model, store, device):
    # A CLS-only intervention; no touchpoints, zero journey length summary.
    # The original TRACE supports CLS even with every historical token masked.
    b=store.batch(np.array([0]),device,temporal=False)
    for k in ('campaign','cats','age','gap','click','cost','valid','stats'):
        b[k]=torch.zeros_like(b[k])
    p=float(torch.sigmoid(model(b)[0].double()).item())
    # Empty representation must be invariant to original padded width and user.
    i=int(np.argmax(store.length))
    b=store.batch(np.array([i]),device,temporal=False)
    for k in ('campaign','cats','age','gap','click','cost','valid','stats'):
        b[k]=torch.zeros_like(b[k])
    q=float(torch.sigmoid(model(b)[0].double()).item())
    assert np.isfinite(p) and abs(p-q)<1e-5, (p,q)
    return p

def metrics(y,p):
    return {'auc':float(roc_auc_score(y,p)), 'average_precision':float(average_precision_score(y,p)), 'log_loss':float(log_loss(y,p,labels=[0,1]))}

def prepare(root, device='cpu', batch=32):
    root=Path(root); md=root/'processed_trace'; archive=root/'CausalMTA-main.zip'
    if sha(md/'TRACE_final.pt') != TRACE_SHA: raise ValueError('TRACE checkpoint hash mismatch')
    pub=import_original(md/'trace_publication_models.py')
    data=load_verified(archive)
    ck=torch.load(md/'TRACE_final.pt',map_location='cpu',weights_only=True)
    cfg=json.loads((md/'config.json').read_text())
    assert ck['config']==cfg and ck['epoch']==cfg['epochs']==30
    assert cfg['seed']==2601 and cfg['temporal'] is False and cfg['use_click'] is False and cfg['use_cost'] is False
    assert cfg['architecture']==pub.TRACE_CFG
    model=pub.TRACE(cfg['architecture']); model.load_state_dict(ck['model'],strict=True)
    model=model.to(device).eval(); del ck
    train_store=pub.JourneyStore(data['train'],fit_ids=np.arange(len(data['train']['labels'])))
    assert all(np.array_equal(v,w) for v,w in zip(train_store.vocab,cfg['category_vocab']))
    test_store=pub.JourneyStore(data['test'],vocab=train_store.vocab)
    assert len(train_store.y)==164647 and int(train_store.y.sum())==16400
    assert len(test_store.y)==31913 and int(test_store.y.sum())==3490
    del data
    # Original test scores used only to restore checkpoint; no policy selection.
    saved=pd.read_csv(md/'official_test_predictions.csv').sort_values('journey_id')
    assert np.array_equal(saved.journey_id,np.arange(len(test_store.y)))
    assert np.array_equal(saved.y,test_store.y) and np.array_equal(saved.user_id,test_store.u)
    ref=json.loads((md/'test_metrics.json').read_text())
    expected=metrics(test_store.y,saved.probability.to_numpy())
    assert all(abs(expected[k]-ref[k])<1e-7 for k in expected)
    print('Strict checkpoint restore complete. Reproducing reference metrics.',flush=True)
    p=predict(model,test_store,np.arange(len(test_store.y)),device,batch,True)
    actual=metrics(test_store.y,p)
    diff={k:actual[k]-expected[k] for k in actual}
    err=np.abs(p-saved.probability.to_numpy())
    print('Saved metrics:',expected,'Restored metrics:',actual,'Delta:',diff,flush=True)
    print('Probability mean/max absolute error:',float(err.mean()),float(err.max()),flush=True)
    # Numerical reproduction gate, tolerates small CPU/GPU FP32 differences.
    if max(abs(v) for v in diff.values())>0.0005 or err.mean()>0.0005 or err.max()>0.01:
        raise RuntimeError('Reference reproduction failed; do not run replay.')
    print('REFERENCE PASSED',flush=True)
    return dict(root=root,archive=archive,model=model,train_store=train_store,test_store=test_store,device=device,batch=batch,reference={'expected':expected,'actual':actual,'delta':diff,'probability_mae':float(err.mean()),'probability_max_error':float(err.max())})

def normalize(x):
    x=np.asarray(x,dtype=np.float64)
    assert np.isfinite(x).all() and (x>=0).all() and x.sum()>0
    return x/x.sum()

# A06 v3: original DCRMTA attribution algorithm with TRACE predictor adapter.
import ast, urllib.request, math, os
from collections import defaultdict
import copy

DCRMTA_COMMIT='3de5597c5a7155c307f8d28e6f58f8542f5d5afe'
DCRMTA_BLOB='9e901047a58c7f841ee7ec4bdbfa29f1bf9b4876'
DCRMTA_URL=f'https://raw.githubusercontent.com/jmtitan/DCRMTA/{DCRMTA_COMMIT}/attribution/SVattr.py'
PAPER_FRACTIONS=(.5,.25,.125,.0625)

def repo_source(root):
    """Fetch only the pinned public source; execute only selected functions."""
    root=Path(root); path=root/'DCRMTA_SVattr_pinned.py'
    if not path.exists():
        with urllib.request.urlopen(DCRMTA_URL,timeout=60) as f: raw=f.read()
    else: raw=path.read_bytes()
    blob=hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()
    if blob!=DCRMTA_BLOB: raise RuntimeError(f'DCRMTA source hash mismatch: {blob}')
    path.write_bytes(raw)
    names={'subseq','factorial','calculate_shapley','SVattr','getROI','getBudgetAttr','Backeval','attr_criterion'}
    tree=ast.parse(raw.decode('utf-8-sig'))
    selected=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert {n.name for n in selected}==names
    ns={'defaultdict':defaultdict,'copy':copy,'np':np,'tzip':zip}
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(path),'exec'),ns)
    print('Pinned DCRMTA source verified:',blob,flush=True)
    return ns

@torch.inference_mode()
def subset_predict(model,store,journey,subsets,device,batch=64):
    """Ordered nonempty touchpoint sequences, with original fitted feature encoding.
    Recompute rank/length features. Temporal, click, cost features stay disabled.
    """
    out=np.empty(len(subsets),dtype=np.float64)
    lengths=np.array([len(s) for s in subsets],dtype=np.int64)
    assert len(lengths)>0 and lengths.min()>0 and lengths.max()<=store.length[journey]
    order=np.argsort(lengths,kind='stable')
    for start in range(0,len(order),batch):
        rows=order[start:start+batch]; L=int(lengths[rows].max()); B=len(rows)
        # cap attention memory for long journeys, without changing the math
        for substart in range(0,B,max(1,min(batch,1024//L))):
            r=rows[substart:substart+max(1,min(batch,1024//L))]; lens=lengths[r]; W=int(lens.max())
            valid=np.arange(W)[None,:]<lens[:,None]
            idx=np.zeros((len(r),W),dtype=np.int64)
            for j,k in enumerate(r): idx[j,:lens[j]]=np.asarray(subsets[k])+store.start[journey]
            c=np.where(valid,store.c[idx],0); cats=np.where(valid[:,:,None],store.cat[idx],0)
            zeros=np.zeros(c.shape,dtype=np.float32); stats=np.zeros((len(r),15),dtype=np.float32)
            stats[:,0]=np.log1p(lens)
            arrays=dict(campaign=c,cats=cats,age=zeros,gap=zeros,click=zeros,cost=zeros,valid=valid,stats=stats)
            b={k:torch.as_tensor(np.ascontiguousarray(v),device=device) for k,v in arrays.items()}
            out[r]=expit(model(b)[0].float().cpu().numpy().astype(np.float64))
    assert np.isfinite(out).all()
    return out

def journey_shapley(model,store,j,device,repo,batch=64):
    """Same subset enumeration, append order, weights and clipping as pinned source.
    Cache identical ordered subsets to avoid redundant inference.
    """
    n=int(store.length[j]); unique={}; subsets=[]; terms=[]
    def index(s):
        s=tuple(s)
        if s not in unique: unique[s]=len(subsets); subsets.append(s)
        return unique[s]
    if n==1:
        index((0,)); p=subset_predict(model,store,j,subsets,device,batch)[0]
        return np.array([p]),np.array([1. if p>0 else 0.]),len(subsets)
    for i in range(n):
        base=[x for x in range(n) if x!=i]
        ss=repo['subseq'](base)
        a=[]; b=[]; w=[]
        for s in ss:
            a.append(index(s)); b.append(index(s+[i]))
            w.append(math.factorial(len(s))*math.factorial(n-len(s)-1)/math.factorial(n))
        terms.append((a,b,w))
    p=subset_predict(model,store,j,subsets,device,batch)
    # Python summation order matches original source; no empty coalition.
    sv=np.array([max(0.,sum(wi*(p[bi]-p[ai]) for ai,bi,wi in zip(a,b,w))) for a,b,w in terms])
    attr=np.asarray(repo['SVattr'](dict(enumerate(sv))),dtype=float)
    return sv,attr,len(subsets)

def verify_adapter(model,store,device,repo,batch):
    class Adapter:
        def __init__(self,j): self.j=j
        def predictor(self,C,U,F): return subset_predict(model,store,self.j,C,device,batch)
    chosen=[]
    for n in (1,2,3,6,11,12):
        ids=np.flatnonzero(store.length==n)
        if len(ids): chosen.append(int(ids[0]))
    assert chosen
    for j in chosen:
        n=int(store.length[j]); inds=list(range(n)); adapter=Adapter(j)
        actual=subset_predict(model,store,j,[inds],device,batch)[0]
        expected=predict(model,store,np.array([j]),device,1)[0]
        assert abs(actual-expected)<1e-5,(j,actual,expected)
        ref=repo['calculate_shapley'](int(store.u[j]),inds,inds,adapter)
        sv,attr,_=journey_shapley(model,store,j,device,repo,batch)
        refsv=np.array(list(ref.values())); refattr=np.asarray(repo['SVattr'](ref))
        # Rebatching FP32 may change signs of tiny scores; abort on materially different weights.
        assert np.max(np.abs(refsv-sv))<1e-5,(j,refsv,sv)
        if np.sum(refsv)>1e-5 and sv.sum()>1e-5:
            assert np.max(np.abs(refattr-attr))<.01,(j,refattr,attr)
        print(f'Adapter parity: journey={j} length={n} max SV error={np.max(np.abs(refsv-sv)):.3g}',flush=True)
    # Actual upstream replay check on a tiny sample, including a partial journey.
    toy=dict(c=np.array([0,1,0,1]),t=np.array([1.,2.,3.,4.]),p=np.array([1.,1.,1.,1.]),y=np.array([1,0]),ids=np.array([0,1,0,1]),lengths=np.array([2,2]))
    share=np.array([.5,.5]); B=3.; seq=[[toy['t'][i],toy['c'][i],toy['p'][i],toy['y'][toy['ids'][i]]/2,toy['ids'][i]] for i in range(4)]
    expected=repo['attr_criterion'](list(share*B),seq,2)
    got=replay(toy,share,.75)
    assert np.allclose(expected,[got['fractional_CPA_scaled1000_diagnostic'],got['fractional_CR_diagnostic'],got['fractional_CN_diagnostic']])
    print('SOURCE PARITY PASSED',flush=True)

def atomic_npz(path,**kw):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f: np.savez_compressed(f,**kw)
    os.replace(tmp,path)

def credits_for_split(session,store,flat,split,repo,output,batch=64,save_every=25):
    # Negative journeys have y=0 in getROI; their model scores cannot affect any
    # reported ROI, budget allocation or replay result. Skip only those journeys.
    pos=np.flatnonzero(flat['y']==1); assert np.array_equal(store.y,flat['y'])
    assert np.array_equal(store.c-1,flat['c']) and np.array_equal(store.length,flat['lengths'])
    L=len(flat['c']); checkpoint=output/f'{split}_progress.npz'
    raw=np.zeros(L); attr=np.zeros(L); done=np.zeros(len(pos),bool); calls=np.zeros(len(pos),np.int64)
    if checkpoint.exists():
        with np.load(checkpoint,allow_pickle=False) as d:
            assert np.array_equal(pos,d['pos']) and str(d['checkpoint_sha'])==TRACE_SHA and str(d['source_blob'])==DCRMTA_BLOB
            raw,attr,done,calls=(d[k].copy() for k in ('raw','attr','done','calls'))
        assert len(raw)==len(attr)==L and len(done)==len(calls)==len(pos)
    print(f'{split}: {done.sum():,}/{len(pos):,} positive journeys restored from progress',flush=True)
    start=time.monotonic(); new=0
    def save(): atomic_npz(checkpoint,pos=pos,raw=raw,attr=attr,done=done,calls=calls,checkpoint_sha=TRACE_SHA,source_blob=DCRMTA_BLOB)
    for ii in np.flatnonzero(~done):
        j=int(pos[ii]); a,b,n=journey_shapley(session['model'],store,j,session['device'],repo,batch)
        s,e=store.start[j],store.stop[j]; raw[s:e]=a; attr[s:e]=b; calls[ii]=n; done[ii]=True; new+=1
        if new%save_every==0:
            save(); print(f'{split}: {done.sum():,}/{len(pos):,} positives | {calls.sum():,} unique subsequences | {time.monotonic()-start:.1f}s this session',flush=True)
    save(); assert done.all()
    mass=np.bincount(flat['ids'],weights=attr,minlength=len(flat['y']))
    assert np.all(np.isclose(mass[pos],0)|np.isclose(mass[pos],1))
    cost=np.bincount(flat['c'],weights=flat['p'],minlength=10)
    credit=np.bincount(flat['c'],weights=attr*flat['y'][flat['ids']],minlength=10)
    assert (cost>0).all() and credit.sum()>0
    # Verify exact original aggregation with k=10 (this release has 10 campaigns;
    # the repository default k=12 would divide by zero on unused campaigns).
    slices=[slice(int(a),int(b)) for a,b in zip(store.start,store.stop)]
    roi=np.asarray(repo['getROI']([attr[s].tolist() for s in slices],[flat['c'][s].tolist() for s in slices],flat['y'].tolist(),[flat['p'][s].tolist() for s in slices],k=10))
    assert np.allclose(roi,credit/cost,rtol=1e-10,atol=1e-10)
    share=np.asarray(repo['getBudgetAttr'](roi.tolist(),1.0)); assert np.isclose(share.sum(),1.)
    pd.DataFrame(dict(journey_id=pos,length=store.length[pos],normalized_credit_mass=mass[pos],raw_sv_sum=np.bincount(flat['ids'],weights=raw,minlength=len(flat['y']))[pos],unique_subsequences=calls)).to_csv(output/f'{split}_journey_attribution.csv',index=False)
    audit=dict(positive_journeys=len(pos),zero_credit=int(np.isclose(mass[pos],0).sum()),positive_credit=int(np.isclose(mass[pos],1).sum()),unique_subsequences=int(calls.sum()),negative_journeys_skipped=int((flat['y']==0).sum()))
    print(split,'ATTRIBUTION COMPLETE:',audit,flush=True)
    return share,cost,credit,audit

def run_v3(session,include_train=False,batch=64,save_every=25):
    """Default reproduces repository retrospective test-ROI policy first.
    Optional train-only attribution is a separate prospective-style protocol.
    """
    root=Path(session['root']); repo=repo_source(root)
    train=load(session['archive'],'train'); test=load(session['archive'],'test')
    test_store=session.get('test_store')
    if test_store is None:
        pub=import_original(root/'processed_trace'/'trace_publication_models.py')
        test_store=pub.JourneyStore(load_verified(session['archive'])['test'],vocab=session['train_store'].vocab)
    output=root/'replay_v3_results'/f'{TRACE_SHA[:12]}_{DCRMTA_COMMIT[:8]}'; output.mkdir(parents=True,exist_ok=True)
    verify_adapter(session['model'],test_store,session['device'],repo,batch)
    test_share,cost,credit,attr_audit=credits_for_split(session,test_store,test,'test',repo,output,batch,save_every)
    base_test,_,_=allocate(test); base_train,_,_=allocate(train)
    policies={'Uniform (test replay)':np.full(10,.1),'Historical spend (test ROI)':normalize(cost),'Linear (test ROI)':base_test,'TRACE Shapley (test ROI)':test_share,'Linear (train ROI)':base_train}
    if include_train:
        tr_share,tr_cost,tr_credit,tr_audit=credits_for_split(session,session['train_store'],train,'train',repo,output,batch,save_every)
        policies['TRACE Shapley (train ROI)']=tr_share
        pd.DataFrame(dict(campaign=np.arange(10),train_cost=tr_cost,train_shapley_credit=tr_credit,train_shapley_share=tr_share)).to_csv(output/'train_channel_attribution.csv',index=False)
    else: tr_audit=None
    channel=pd.DataFrame(dict(campaign=np.arange(10),test_cost=cost,test_shapley_credit=credit,**policies)); channel.to_csv(output/'channel_allocation.csv',index=False)
    print(channel.to_string(index=False),flush=True)
    rows=[]
    for name,share in policies.items():
        for f in FRACTIONS:
            r=replay(test,share,f)
            rows.append(dict(policy=name,budget_fraction=f,CPA=r['fractional_CPA_scaled1000_diagnostic'],CR=r['fractional_CR_diagnostic'],CN=r['fractional_CN_diagnostic'],**{k:v for k,v in r.items() if k!='budget_fraction'}))
    df=pd.DataFrame(rows); df.to_csv(output/'replay.csv',index=False)
    paper=df[df.budget_fraction.isin(PAPER_FRACTIONS)][['policy','budget_fraction','CPA','CR','CN','budget_utilization']]; paper.to_csv(output/'paper_budget_table.csv',index=False)
    audit=dict(reference=session['reference'],checkpoint_sha256=TRACE_SHA,source_commit=DCRMTA_COMMIT,source_git_blob=DCRMTA_BLOB,test=test['audit'],train=train['audit'],test_attribution=attr_audit,train_attribution=tr_audit,allocation_l1_test_vs_linear=float(np.abs(test_share-base_test).sum()),repository_campaign_count_override=10,negative_attribution_skipped_because_y_zero=True,subsequence_threshold=5,appends_removed_touchpoint=True,empty_coalition_excluded=True,retrospective_test_labels_used_for_roi=True,exact_published_table_reproduced=False,causal_effects_identified=False,comparison_note='Published DCRMTA CN=4838 at 1/2 exceeds released test positives=3490. No direct published performance ranking.',numerical_note='Cached ordered subsequences and batched FP32 prediction; chronological replay uses equivalent boolean blacklist and fractional count sum.')
    (output/'audit.json').write_text(json.dumps(audit,indent=2)); print(json.dumps(audit,indent=2),flush=True)
    print(paper.to_string(index=False),flush=True); print('COMPLETE',output,flush=True)
    return df
