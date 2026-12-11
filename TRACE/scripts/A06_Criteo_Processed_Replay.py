"""Released CausalMTA/Criteo-Processed replay audit; no neural inference.
Only use trusted original author-released pickle files. Allocations are fit on
released training labels, never test labels. On single-campaign positives,
all normalized attribution methods necessarily give identical campaign credit.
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

def run(archive,output):
    train=load(archive,'train'); test=load(archive,'test'); share,costs,credit=allocate(train)
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    audit={'train':train['audit'],'test':test['audit'],'protocol':'training-only normalized observed-conversion ROI; chronological replay; strict budget > cost; blacklist after first missed touchpoint; CPA x1000; CR denominator all test journeys','exact_published_reproduction':False,'model_inference':False,'normalized_attribution_equivalence':True,'published_CN_4838_exceeds_released_test_positives':True}
    print(json.dumps(audit,indent=2)); print('Campaign allocation:',share)
    rows=[replay(test,share,f) for f in FRACTIONS]
    for r in rows: print(r)
    (output/'audit.json').write_text(json.dumps(audit,indent=2));
    with (output/'replay.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    with (output/'channel_allocation.csv').open('w',newline='') as fp:
        w=csv.writer(fp);w.writerow(['campaign','train_raw_cost','train_conversion_credit','budget_share']);w.writerows(zip(range(10),costs,credit,share))
    print('COMPLETE',output)
    return rows

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('--output',default='A06_replay_results');a=p.parse_args();run(a.archive,a.output)
