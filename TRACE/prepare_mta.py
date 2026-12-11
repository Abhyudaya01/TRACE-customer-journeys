"""Rebuild the original notebook 06 Criteo MTA packed cohort (no training).
Stable sort, structural vocabulary and original split seed. No raw data is shipped.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

def sha(ids):
    return hashlib.sha256(np.asarray(ids,dtype=np.int64).tobytes()).hexdigest()

def prepare(raw, root):
    folder=Path(root)/"criteo"
    folder.mkdir(parents=True,exist_ok=True)
    if any(folder.glob("benchmark_*.npy")):
        raise FileExistsError("Packed arrays already exist; preserve them or use a new root.")
    cats=[f"cat{i}" for i in range(1,10)]
    cols=["uid","conversion_id","conversion","timestamp","campaign","click"]+cats
    f=pd.read_csv(raw,sep="\t",usecols=cols,dtype=np.int64)
    assert len(f)==16468027
    f.sort_values(["uid","conversion_id","timestamp"],kind="stable",inplace=True)
    f.reset_index(drop=True,inplace=True)
    u,c,t,y=[f[x].to_numpy() for x in ["uid","conversion_id","timestamp","conversion"]]
    start=np.flatnonzero(np.r_[True,(u[1:]!=u[:-1])|(c[1:]!=c[:-1])])
    stop=np.r_[start[1:],len(f)]
    length=stop-start
    assert len(start)==6514319 and y[start].sum()==438730
    assert np.array_equal(y[start],y[stop-1])
    eligible=(length>=3)&(length<=20)&((t[stop-1]-t[start])<=14*86400)
    assert eligible.sum()==866914 and y[start[eligible]].sum()==55930
    selected=f.loc[np.repeat(eligible,length),["timestamp","campaign","click"]+cats].reset_index(drop=True)
    assert len(selected)==3713264
    uid=u[start[eligible]].copy()
    labels=y[start[eligible]].astype(np.uint8)
    lens=length[eligible].astype(np.int32)
    ends=np.cumsum(lens,dtype=np.int64)
    starts=ends-lens
    vocab,ix=np.unique(selected["campaign"].to_numpy(),return_inverse=True)
    click=selected["click"].to_numpy(dtype=np.uint8)
    cv=selected[cats].to_numpy(dtype=np.int64)
    arrays=dict(event_ts=selected["timestamp"].to_numpy(dtype=np.int32),event_campaign=(ix+1).astype(np.int16),
        event_click=click,event_cats=np.where(cv<0,0,cv%8192+1).astype(np.uint16),journey_start=starts,
        journey_stop=ends,journey_length=lens,journey_uid=uid,journey_y=labels,campaign_vocab=vocab,
        all_clicked=np.add.reduceat(click.astype(np.int32),starts)==lens)
    del f,u,c,t,y,cv,selected
    users,inv=np.unique(uid,return_inverse=True)
    order=np.random.default_rng(2601).permutation(len(users))
    nt,nv=int(.2*len(order)),int(.1*len(order))
    a=np.zeros(len(users),np.uint8); a[order[:nt]]=2; a[order[nt:nt+nv]]=1
    assign=a[inv]
    split={s:np.flatnonzero(assign==i).astype(np.int32) for i,s in enumerate(["train","val","test"])}
    assert tuple(map(len,split.values()))==(606844,86685,173385)
    assert labels[split["val"]].sum()==5534
    for n,expected in [(65536,"081c7fdbd5c7b257f5f97ee1f96b7bedb9adfe9d530e8de54f5b848133c56afe"),(524288,"03f9bdea271fa391644ed540e8b6df6cb204f02029178c2d1f275c1efd947752")]:
        ids,_=train_test_split(split["train"],train_size=n,random_state=4601,stratify=labels[split["train"]])
        assert sha(np.sort(ids))==expected,"A07 train indices differ"
    assert sha(split["val"])=="2c6cda94aa592a059610863f2d279792cb0f85403c05c07ae9644d7d5415e31e"
    for k,v in arrays.items(): np.save(folder/f"benchmark_{k}.npy",v,allow_pickle=False)
    np.savez(folder/"user_disjoint_splits.npz",**split)
    (folder/"prep_manifest.json").write_text(json.dumps({s:{"n":len(ix),"positives":int(labels[ix].sum()),"ids_sha256":sha(ix)} for s,ix in split.items()},indent=2))
    print("Criteo MTA cohort and A07 train/validation fingerprints verified:",folder)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",required=True,type=Path);p.add_argument("--root",required=True,type=Path)
    a=p.parse_args();prepare(a.raw,a.root)
