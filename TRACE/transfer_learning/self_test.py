import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pandas as pd, torch
from finetune_trace import Transfer, Attribution, CFG, seed, fingerprint, train_one, evaluate
from trace_core import Backbone

torch.set_num_threads(2);seed(42)
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp);ck=p/'source.pt';torch.save({'config':CFG,'model':{'backbone.'+k:v for k,v in Backbone(CFG).state_dict().items()}},ck)
    rows=[]
    for i in range(100):
        for day,channel in [(1,'A'),(3,'B'),(8,'A'),(12,'B'),(24,'B')]:rows.append((i,f'2018-07-{day:02d} 00:00:00','impression',0,channel))
        if i%2==0:rows.append((i,'2018-07-22 00:00:00','conversion',1,'A'))
    path=p/'events.csv';pd.DataFrame(rows,columns=['cookie','time','interaction','conversion','channel']).to_csv(path,index=False)
    for task in ('forecast','mta'):
        d=Attribution(path,task,2000,1000,1000,42,seq=8,landmark='2018-07-15');m=Transfer(d.n_tokens,d.n_classes,task,ck);x,y,c=d.batch('train',d.splits['train'][:8],torch.device('cpu'));before=fingerprint(m.core);z,w=m(x);(z.sum()+(w.sum() if w is not None else 0)).backward();assert all(q.grad is None for q in m.core.parameters());assert fingerprint(m.core)==before;print(task,'PASS',z.shape)
    m=Transfer(20,3,'mbsr',ck);x={k:v.clone() for k,v in x.items()};x['token']=torch.randint(2,20,x['token'].shape)*x['valid'];x['behavior']=torch.ones_like(x['token'])*x['valid'];z,w=m(x);(z.sum()+w.sum()).backward();assert z.shape==(8,64) and w.shape==(8,3);assert all(q.grad is None for q in m.core.parameters());print('mbsr PASS',z.shape)
print('Synthetic checkpoint loading, batches, forward/backward and frozen-core integrity passed. No real-data scores.')
