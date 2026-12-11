# B09A v2: source-preserving Taobao audit; timestamp anomalies are counted, not removed.
from collections import Counter
from pathlib import Path
from datetime import datetime, timezone, timedelta
import json
import os
import time
import numpy as np
import pandas as pd

TAOBAO_AUDIT_PATH = Path('/content/drive/MyDrive/TRACE_BITRec/audits/taobao_raw_audit.json')
TAOBAO_SOURCE = Path('/content/drive/MyDrive/TRACE_BITRec/data/taobao/UserBehavior.csv')
COLS = ['user','item','category','behavior','timestamp']
BEHAVIORS = ('pv','fav','cart','buy')
CST = timezone(timedelta(hours=8))
WINDOWS = {
    'china_utc_plus_8': (int(datetime(2017,11,25,tzinfo=CST).timestamp()), int(datetime(2017,12,4,tzinfo=CST).timestamp())),
    'utc': (int(datetime(2017,11,25,tzinfo=timezone.utc).timestamp()), int(datetime(2017,12,4,tzinfo=timezone.utc).timestamp())),
}

def b09a_utc(ts):
    try:
        return datetime.fromtimestamp(int(ts), tz=timezone.utc).isoformat()
    except (OverflowError, OSError, ValueError):
        return None

def b09a_audit(path, output, chunksize=2_000_000):
    path, output = Path(path), Path(output)
    if not path.is_file():
        raise FileNotFoundError(path)
    before = path.stat()
    started = time.perf_counter()
    users, behavior_counts = Counter(), Counter()
    items, categories = set(), set()
    timestamp_counts = Counter()
    diagnostic_behavior = {}
    examples = {}
    n = 0
    tmin = tmax = None
    print('='*75+'\nB09A v2 — TAOBAO RAW DATASET AUDIT\n'+'='*75)
    print('Source:', path)
    print(f'Size: {before.st_size/2**30:.3f} GiB | chunk size: {chunksize:,}')
    print('All rows retained in audit; timestamp checks are diagnostic only.')
    for key,(lo,hi) in WINDOWS.items():
        print(f'Nominal window {key}: [{lo}, {hi})')
    reader = pd.read_csv(path, header=None, names=COLS,
                         dtype={'user':'int64','item':'int64','category':'int64',
                                'behavior':'string','timestamp':'int64'},
                         chunksize=chunksize, on_bad_lines='error')
    for i, df in enumerate(reader, 1):
        if not isinstance(df.index, pd.RangeIndex) or df.index.start != n:
            raise ValueError(f'Unexpected CSV index in chunk {i}; check field count')
        if df.isna().any().any():
            raise ValueError(f'Missing values in chunk {i}')
        b = df.behavior.value_counts().to_dict()
        if set(b) - set(BEHAVIORS):
            raise ValueError(f'Unexpected behavior codes in chunk {i}: {set(b)-set(BEHAVIORS)}')
        for col in ('user','item','category'):
            if (df[col] < 0).any():
                raise ValueError(f'Negative {col} in chunk {i}')
        ts = df.timestamp.to_numpy(dtype=np.int64, copy=False)
        masks = {'negative_timestamp': ts < 0, 'zero_timestamp': ts == 0,
                 'possible_millisecond_or_larger': ts >= 100_000_000_000}
        for key,(lo,hi) in WINDOWS.items():
            masks[f'{key}_before'] = ts < lo
            masks[f'{key}_inside'] = (ts >= lo) & (ts < hi)
            masks[f'{key}_after'] = ts >= hi
        for key,mask in masks.items():
            count = int(np.count_nonzero(mask))
            timestamp_counts[key] += count
            bc = diagnostic_behavior.setdefault(key, Counter())
            if count:
                bc.update({str(k):int(v) for k,v in df.loc[mask,'behavior'].value_counts().items()})
            if key.endswith('_inside'):
                continue
            sample = examples.setdefault(key, [])
            if count and len(sample)<8:
                for j in np.flatnonzero(mask)[:8-len(sample)]:
                    u,it,cat,beh,t = df.iloc[int(j)].tolist()
                    sample.append({'parsed_row_1based': n+int(j)+1,'user':int(u),'item':int(it),
                                   'category':int(cat),'behavior':str(beh),'timestamp':int(t),
                                   'utc_if_seconds':b09a_utc(t)})
        u,c = np.unique(df.user.to_numpy(), return_counts=True)
        users.update(dict(zip(u.tolist(),c.tolist())))
        items.update(np.unique(df.item.to_numpy()).tolist())
        categories.update(np.unique(df.category.to_numpy()).tolist())
        behavior_counts.update({str(k):int(v) for k,v in b.items()})
        lo,hi = int(ts.min()),int(ts.max())
        tmin = lo if tmin is None else min(tmin,lo)
        tmax = hi if tmax is None else max(tmax,hi)
        n += len(df)
        if i % 5 == 0 or masks['negative_timestamp'].any() and len(examples['negative_timestamp']) and timestamp_counts['negative_timestamp']==int(masks['negative_timestamp'].sum()):
            print(f'  {n:,} events | {len(users):,} users | {len(items):,} items | negative timestamps: {timestamp_counts["negative_timestamp"]:,}', flush=True)
    assert n>0 and sum(users.values())==n and sum(behavior_counts.values())==n
    assert set(behavior_counts)==set(BEHAVIORS), behavior_counts
    for key in WINDOWS:
        assert sum(timestamp_counts[f'{key}_{part}'] for part in ('before','inside','after'))==n
    assert all(sum(diagnostic_behavior[k].values())==v for k,v in timestamp_counts.items())
    after=path.stat()
    assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns), 'Source changed during scan'
    lengths=np.fromiter(users.values(),dtype=np.int64,count=len(users))
    assert lengths.sum()==n
    result={'audit_version':2,'source':str(path),'source_bytes':before.st_size,'source_mtime_ns':before.st_mtime_ns,
            'interactions':n,'users':len(users),'items':len(items),'categories':len(categories),
            'behavior_counts':dict(behavior_counts),'behavior_fractions':{k:v/n for k,v in behavior_counts.items()},
            'mean_sequence_length':float(lengths.mean()),'max_sequence_length':int(lengths.max()),
            'sequence_percentiles':{str(p):float(np.percentile(lengths,p)) for p in (25,50,75,90,95,99)},
            'users_at_least':{str(k):int((lengths>=k).sum()) for k in (1,2,3,5,10,25,50,100)},
            'timestamp_min':tmin,'timestamp_max':tmax,'timestamp_min_utc':b09a_utc(tmin),'timestamp_max_utc':b09a_utc(tmax),
            'timestamp_diagnostics':dict(timestamp_counts),'timestamp_diagnostic_behavior_counts':{k:dict(v) for k,v in diagnostic_behavior.items()},
            'timestamp_anomaly_examples':examples,'nominal_windows_seconds':WINDOWS,
            'nominal_window_is_diagnostic_not_filter':True,'diagnostic_counts_can_overlap':True,
            'raw_rows_only':True,'deduplicated':False,'filtered':False,'split_performed':False,
            'exact_duplicate_count_measured':False,'distinct_timestamp_group_counts_measured':False,
            'training_performed':False,'elapsed_seconds':time.perf_counter()-started}
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp=output.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False))
    os.replace(tmp,output)
    print('\nRAW DATASET STATISTICS')
    for k in ('interactions','users','items','categories','mean_sequence_length','max_sequence_length','timestamp_min','timestamp_max','timestamp_min_utc','timestamp_max_utc'):
        print(f'{k:25s}: {result[k]}')
    print('\nBEHAVIOR DISTRIBUTION')
    for k in BEHAVIORS:
        print(f'{k:6s} | {behavior_counts[k]:12,d} | {100*behavior_counts[k]/n:8.4f}%')
    print('\nTIMESTAMP DIAGNOSTICS (overlapping checks; no rows removed)')
    for k,v in timestamp_counts.items():
        print(f'{k:35s} | {v:12,d} | {100*v/n:9.5f}% | {dict(diagnostic_behavior[k])}')
    print('\nSAMPLE NEGATIVE TIMESTAMPS:', json.dumps(examples['negative_timestamp'],indent=2))
    for k in ('china_utc_plus_8_before','china_utc_plus_8_after','possible_millisecond_or_larger'):
        print(f'\nSAMPLE {k}:',json.dumps(examples[k][:3],indent=2))
    print('\nSEQUENCE LENGTH PERCENTILES:',result['sequence_percentiles'])
    print('USERS WITH AT LEAST N EVENTS:',result['users_at_least'])
    print('\nB09A v2 COMPLETE | audit:',output)
    print('No filtering, deduplication, splitting, training, or inference performed.')
    print(f"Elapsed seconds: {result['elapsed_seconds']:.2f}")
    return result

if __name__=='__main__':
    TAOBAO_AUDIT=b09a_audit(TAOBAO_SOURCE,TAOBAO_AUDIT_PATH)
