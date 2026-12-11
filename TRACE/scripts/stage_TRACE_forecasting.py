"""Stage original TRACE forecasting inference files; never trains or rewrites arrays.
Run on the Windows PC with the original local TRACE directory.
"""
import argparse, hashlib, json, shutil
from pathlib import Path
import numpy as np

CHECKPOINTS={
 'conv_specialist_lr1e5_231910_best.pt':'f81664e5cc0d3094adaf49f67da98f785b8505151b3fd43c267370e9b24716b6',
 'full_recovered_223712_best.pt':'744052ed9d2ce96e84a202f36ca259327222ddf3de5cb94690425e7b062099f5',
 'trace_gbdt_20261127_163254_best.txt':'cb755a91e941382965f53d167097dbc329f39f474c76d2f27f1a8c4bf0132c4d'}
FIELDS={'key':np.int64,'ts':np.int32,'campaign':np.int16,'click':np.uint8,'cost':np.float32,'cats':np.uint16}
BOUNDS={'train':[1,43],'val':[44,52],'test':[53,61]}
WINDOW=43200
N_EVENTS=16468027
POS_NAMES=('start','stop','next_stop','cutoff','y','nc')

def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(16*1024**2),b''): h.update(b)
 return h.hexdigest()

def check(ok,msg):
 if not ok: raise ValueError(msg)

def summarize_positions(p):
 a=np.load(p,mmap_mode='r',allow_pickle=False)
 check(a.ndim==1 and a.dtype.names==POS_NAMES, f'Wrong position schema: {p}')
 windows=set(); pos=active=0
 for i in range(0,len(a),500000):
  c=a[i:i+500000]; w=c['cutoff']
  check(bool((w%WINDOW==0).all()),f'Non-12-hour cutoffs: {p}')
  windows.update(map(int,np.unique(w//WINDOW)))
  check(bool(np.isin(c['y'],[0,1]).all()),f'Invalid conversion labels: {p}')
  check(bool(((c['start']>=0)&(c['start']<N_EVENTS)&(c['start']<=c['stop'])&(c['stop']<=c['next_stop'])&(c['next_stop']<=N_EVENTS)&(c['nc']>=0)).all()),f'Invalid event offsets: {p}')
  check(bool(np.array_equal(c['next_stop']>c['stop'],c['nc']>0)),f'Activity mismatch: {p}')
  pos+=int(c['y'].sum()); active+=int((c['nc']>0).sum())
 return {'n_positions':len(a),'n_positive':pos,'n_active':active,'label_windows':sorted(windows)}

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
 root=a.root.resolve();out=a.out.resolve(); cache=root/'data/trace_v2_cache'; models=root/'trace_unified'
 files={f'checkpoints/{n}':models/n for n in CHECKPOINTS}
 files.update({f'trace_v2_cache/event_{k}.npy':cache/f'event_{k}.npy' for k in FIELDS})
 files['trace_v2_cache/unified_positions_test.npy']=cache/'unified_positions_test.npy'
 missing=[str(x) for x in list(files.values())+[cache/f'unified_positions_{s}.npy' for s in BOUNDS] if not x.is_file()]
 if missing: raise FileNotFoundError('\n'.join(missing))
 print('Verifying original checkpoint hashes...',flush=True)
 for n,h in CHECKPOINTS.items():
  check(digest(models/n)==h,f'Original SHA256 mismatch: {n}');print('HASH_OK',n,flush=True)
 for k,t in FIELDS.items():
  ar=np.load(cache/f'event_{k}.npy',mmap_mode='r',allow_pickle=False)
  check(ar.shape==((N_EVENTS,9) if k=='cats' else (N_EVENTS,)) and ar.dtype==np.dtype(t),f'Wrong shape/dtype: event_{k}')
  if k=='campaign':check(int(ar.min())==1 and int(ar.max())==675,'Campaign IDs mismatch')
  del ar
 stats={}
 for s,(lo,hi) in BOUNDS.items():
  st=summarize_positions(cache/f'unified_positions_{s}.npy')
  check(st['label_windows']==list(range(lo,hi+1)),f'{s} split windows differ from expected: {st}')
  stats[s]=st;print(s,st,flush=True)
 check((stats['test']['n_positions'],stats['test']['n_positive'],stats['test']['n_active'])==(20121228,37740,963604),'Original test population mismatch')
 manifest={}
 for rel,src in files.items():
  dst=out/rel;dst.parent.mkdir(parents=True,exist_ok=True)
  h=digest(src)
  if dst.exists():check(digest(dst)==h,f'Existing destination differs; will not overwrite: {dst}')
  else:
   tmp=dst.with_name(dst.name+'.partial');shutil.copy2(src,tmp)
   check(digest(tmp)==h,f'Copy hash mismatch: {dst}');tmp.replace(dst)
  manifest[rel]={'sha256':h,'size_bytes':src.stat().st_size}; print('STAGED',rel,flush=True)
 protocol={'schema':'trace-cached-inference-v1','provenance':'Reconstructed from local original position caches; not original meta.json. Array hashes record staged copies, not independent historical digests.','window_hours':12,'timestamp_unit':'seconds','n_impressions':N_EVENTS,'n_campaigns':675,'splits':{'boundaries':{s+'_label_windows':v for s,v in BOUNDS.items()},'time_split':stats},'files':manifest}
 target=out/'cache_protocol.json';tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(protocol,indent=2),encoding='utf-8');tmp.replace(target)
 print('READY TO UPLOAD:',out,flush=True)

if __name__=='__main__':main()
