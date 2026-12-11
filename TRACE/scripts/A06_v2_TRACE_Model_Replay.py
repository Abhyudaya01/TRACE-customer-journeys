"""Released CausalMTA/Criteo-Processed replay with frozen TRACE inference.
Only use trusted original author-released pickle files. Allocations are fit on
released training labels, never test labels. On single-campaign positives,
all unit-normalized attribution methods with nonzero credit give identical campaign credit.
This is NOT a reproduction of published DCRMTA Table III.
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
    return dict(root=root,archive=archive,model=model,train_store=train_store,device=device,batch=batch,reference={'expected':expected,'actual':actual,'delta':diff,'probability_mae':float(err.mean()),'probability_max_error':float(err.max())})

def normalize(x):
    x=np.asarray(x,dtype=np.float64)
    assert np.isfinite(x).all() and (x>=0).all() and x.sum()>0
    return x/x.sum()

def run(session):
    root=session['root']; archive=session['archive']; model=session['model']; store=session['train_store']; device=session['device']; batch=session['batch']
    train=load(archive,'train'); test=load(archive,'test')
    assert train['audit']['positive_multi_campaign']==test['audit']['positive_multi_campaign']==0
    assert np.array_equal(store.y,train['y']) and np.array_equal(store.length,train['lengths']) and np.array_equal(store.c-1,train['c'])
    pos=np.flatnonzero(train['y']==1)
    campaign=store.c[store.start[pos]]-1
    p0=empty_probability(model,store,device)
    print('Empty TRACE probability:',p0,'| Training positives:',len(pos),flush=True)
    pfull=predict(model,store,pos,device,batch,True)
    delta=pfull-p0
    # Exact single-campaign group marginal; NOT touchpoint-level Shapley.
    # Fixed threshold guards against numerical sign flips only.
    active=(delta>1e-8).astype(float); magnitude=np.where(delta>1e-8,delta,0.)
    orig,cost,credit=allocate(train)
    positive_credit=np.bincount(campaign,weights=active,minlength=10)
    magnitude_credit=np.bincount(campaign,weights=magnitude,minlength=10)
    policies={'Uniform budget':np.full(10,.1),'Historical spend share':normalize(cost),'Normalized attribution (First/Last/Linear)':orig}
    for name,weights in [('TRACE positive marginal',positive_credit),('TRACE magnitude-weighted',magnitude_credit)]:
        if weights.sum()>0: policies[name]=normalize(weights/cost)
        else: print('SKIPPED:',name,'no positive attribution mass',flush=True)
    output=root/'replay_v2_results'/datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f');output.mkdir(parents=True)
    pd.DataFrame({'journey_id':pos,'campaign':campaign,'p_full':pfull,'p_empty':p0,'marginal':delta,'positive_credit':active,'magnitude_credit':magnitude}).to_csv(output/'training_attribution.csv',index=False)
    channel=pd.DataFrame({'campaign':np.arange(10),'train_cost':cost,'normalized_credit':credit,'positive_credit':positive_credit,'magnitude_credit':magnitude_credit,**policies})
    channel.to_csv(output/'channel_allocation.csv',index=False)
    print(channel.to_string(index=False),flush=True)
    audit={'reference':session['reference'],'train':train['audit'],'test':test['audit'],'checkpoint_sha256':TRACE_SHA,'temporal':False,'empty_probability':p0,'positive_training_journeys':len(pos),'zero_credit_journeys':int((active==0).sum()),'nonzero_credit_journeys':int(active.sum()),'allocation_l1_vs_normalized':{k:float(np.abs(v-orig).sum()) for k,v in policies.items()},'protocol':'single-campaign group deletion, training-only observed positives, fixed policies; strict chronological replay with blacklist; CPA x1000; CR all test journeys; no optimization on test','empty_is_out_of_distribution':True,'causal_effects_identified':False,'exact_published_reproduction':False,'causalmta_checkpoint_inference':False}
    (output/'audit.json').write_text(json.dumps(audit,indent=2))
    print(json.dumps(audit,indent=2),flush=True)
    rows=[]
    for name,share in policies.items():
        for f in FRACTIONS:
            rows.append({'policy':name,**replay(test,share,f)})
        pd.DataFrame(rows).to_csv(output/'replay.csv',index=False)
        print('Replay complete:',name,flush=True)
    df=pd.DataFrame(rows)
    print(df[['policy','budget_fraction','CPA_scaled1000','CR_all','CN_completed','budget_utilization']].to_string(index=False))
    print('COMPLETE',output,flush=True)
    return df
