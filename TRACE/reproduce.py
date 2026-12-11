"""TRACE experiment dispatcher. Run from any working directory.
Use --list, --self-test, or one explicit experiment. Never writes report references.
"""
import argparse, ast, hashlib, json, platform, runpy, subprocess, sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
S=HERE/"scripts"
REFERENCES=json.loads((HERE/"reference_metrics.json").read_text())
CHOICES=("a07-large","a07-small","a02","a03-criteo","a03-taobao","a04-train","a04-sensitivity","a05","a08","taobao-val","taobao-test","a06-v2","a06-v3","a09-a11")
MTA=Path("/content/drive/MyDrive/TRACE_MTA_ABLATION")
LK=Path("/content/drive/MyDrive/TRACE_LK_ABLATION")
REC=Path("/content/drive/MyDrive/TRACE_BITRec")

def check_file(p):
    if not p.is_file(): raise FileNotFoundError(f"Required artifact missing: {p}")
    return p

def execute(name, settings=None, ns=None, main=True):
    ns={} if ns is None else ns
    ns.update(settings or {})
    path=check_file(S/name)
    ns.update(__name__="__main__" if main else "trace_reproduction",__file__=str(path))
    exec(compile(path.read_bytes(),str(path),"exec"),ns)
    return ns

def compare_rows(frame, experiment, keys, atol):
    rows=REFERENCES[experiment]
    frame=frame.set_index("architecture")
    if set(frame.index)!=set(rows) or not frame.index.is_unique: raise ValueError("Missing or duplicate architecture")
    errors=[]
    for name,expected in rows.items():
        for k,v in zip(keys,expected):
            actual=float(frame.loc[name,k])
            errors.append((name,k,actual,v,abs(actual-v)))
    for r in errors: print("%s | %s | actual %.8f | ref %.8f | abs delta %.8f"%r)
    import math
    if any(not math.isfinite(r[-1]) or r[-1]>atol for r in errors):
        raise SystemExit("Reference difference exceeds requested tolerance. Inspect hardware, data and seed; not a verified match.")
    print("All selected metrics within tolerance",atol)

def verify_taobao(root, checkpoint, mode, atol):
    import torch
    if not torch.cuda.is_available(): raise RuntimeError("Taobao exact evaluation requires GPU")
    check_file(checkpoint)
    digest="b9dcb0b64ff99872b40372342b45c4abcdc11ada136b2fd0852d9a003851e764"
    # Reconstruct exact original shared source from the audited A03 literal.
    tree=ast.parse((S/"A03_MTA_Component_Sensitivity.py").read_text())
    original=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="TAOBAO_ARCH" for t in n.targets))
    assert hashlib.sha256(original.encode()).hexdigest()=="16ab887671da1d0f34188a647d56f8a6ca1bbc49c201da4acc2832446e68f405"
    if root!=REC: raise ValueError("Original B09C/D use fixed Colab Drive paths; stage cache at "+str(REC))
    source=root/"reproduction_source"/"trace_original.py"; source.parent.mkdir(parents=True,exist_ok=True)
    if source.exists(): assert source.read_text()==original
    else: source.write_text(original)
    audit=root/"audits/trace_architecture_audit.json"; audit.parent.mkdir(parents=True,exist_ok=True)
    if not audit.exists(): audit.write_text(json.dumps({"architecture_source":str(source)}))
    ns=execute("B09C_Taobao_Loader.py")
    ns=execute("B09D_TRACE_Taobao_Architecture.py",ns=ns)
    ns.pop("tb_model",None)
    ns=execute("B09F_Taobao_Resumable_Training_v2.py",ns=ns,main=False)
    assert ns["b09f_sha"](checkpoint)==digest,"Not the original final checkpoint"
    if mode=="a08":
        execute("A08_Taobao_MBSR_Sensitivity.py",{"A08_CHECKPOINT":checkpoint},ns)
        return
    ck=torch.load(checkpoint,map_location="cpu",weights_only=True,mmap=True)
    assert ck["step"]==189686 and ck["loss_count"]==97119135
    assert ck["metadata"]["protocol_sha256"]==ns["TB_PROTOCOL_SHA"] and ck["metadata"]["model_config"]==ns["TB_CFG"]
    model=ns["TBTRACERec"](ns["TB_CFG"]);model.load_state_dict(ck["model"],strict=True);del ck
    model=model.cuda().eval().requires_grad_(False)
    split=mode.split("-")[1]
    actual=ns["b09f_validate"](model,ns["TB_DATASETS"][split].positions,torch.device("cuda"),ns["TB_F_CONFIG"])
    out=root/"reproduction_results";out.mkdir(exist_ok=True);(out/(mode+".json")).write_text(json.dumps(actual,indent=2))
    def compare(a,b):
        for k,v in b.items():
            if isinstance(v,dict): compare(a[k],v)
            elif k in ("n","known","unknown"): assert a[k]==v,(k,a[k],v)
            else: assert abs(a[k]-v)<=atol,(k,a[k],v)
    compare(actual,REFERENCES[mode]);print("Reference metrics within tolerance",atol,actual)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment",choices=CHOICES,nargs="?");p.add_argument("--list",action="store_true");p.add_argument("--self-test",action="store_true")
    p.add_argument("--root",type=Path);p.add_argument("--raw",type=Path);p.add_argument("--checkpoint",type=Path)
    p.add_argument("--device",default="cuda");p.add_argument("--atol",type=float,default=.002,help="Diagnostic tolerance; not statistical significance")
    p.add_argument("--prepare",action="store_true",help="Rebuild raw Criteo MTA cohort for A07")
    a,extra=p.parse_known_args()
    if a.list: print("\n".join(CHOICES));return
    if a.self_test:
        for line in (HERE/"source_manifest.txt").read_text().splitlines():
            digest,name=line.split();data=(S/name).read_bytes();actual=hashlib.sha1(("blob "+str(len(data))+"\0").encode()+data).hexdigest();assert actual==digest,name
            compile(data,name,"exec")
        print("All archived source fingerprints and Python syntax verified")
        subprocess.run([sys.executable,str(S/"A09_A11_TRACE_Forecasting.py"),"--self-test"],check=True)
        return
    if not a.experiment: p.error("Choose an experiment or --self-test")
    if extra and a.experiment!="a09-a11": p.error("Unknown arguments: "+str(extra))
    if a.atol<0: p.error("--atol must be nonnegative")
    e=a.experiment
    print("Python",sys.version,"platform",platform.platform())
    if e.startswith("a07"):
        root=a.root or MTA
        if a.prepare:
            if not a.raw: p.error("--prepare requires --raw")
            subprocess.run([sys.executable,str(HERE/"prepare_mta.py"),"--raw",str(a.raw),"--root",str(root)],check=True)
        large=e.endswith("large")
        settings={"A07_ROOT":str(root),"A07_TRAIN_N":524288 if large else 65536,"A07_VAL_N":86685 if large else 16384,"A07_EPOCHS":5 if large else 3,"A07_BATCH":256,"A07_SEED":4601,"A07_DEVICE":a.device}
        ns=execute("A07_Criteo_MTA_Retrained_Architecture.py",settings)
        compare_rows(ns["A07_RESULTS"],e,("auc","ap","logloss","hard_auc","hard_ap","hard_logloss"),a.atol)
    elif e=="a02": execute("A02_LK_Component_Sensitivity.py",{"LK_ROOT":str(a.root or LK),"LK_PROFILE_ONLY":False,"LK_SAMPLE_USERS":4096})
    elif e.startswith("a03"): execute("A03_MTA_Component_Sensitivity.py",{"A03_ROOT":str(a.root or MTA),"A03_DATASET":e.split("-")[1],"A03_PROFILE_ONLY":False})
    elif e.startswith("a04"): execute("A04_LK_MTA_Landmark.py",{"A04_ROOT":str(a.root or LK),"A04_MODE":e.split("-")[1],"A04_EPOCHS":6,"A04_BATCH":256})
    elif e=="a05": execute("A05_RetailRocket_MBSR_Sensitivity.py",{"A05_ROOT":str(a.root or REC),"A05_SAMPLE":0,"A05_PROFILE_ONLY":False,"A05_DEVICE":a.device,"A05_BATCH":128})
    elif e in ("a08","taobao-val","taobao-test"):
        if not a.checkpoint: p.error("--checkpoint is required")
        verify_taobao(a.root or REC,a.checkpoint,e,a.atol)
    elif e.startswith("a06"):
        v2=runpy.run_path(str(S/"A06_v2_TRACE_Model_Replay.py"))
        session=v2["prepare"](str(a.root or MTA),device=a.device,batch=32)
        if e=="a06-v2": v2["run"](session)
        else: runpy.run_path(str(S/"A06_v3_DCRMTA_Protocol_TRACE.py"))["run_v3"](session,include_train=False,batch=64,save_every=25)
    elif e=="a09-a11": subprocess.run([sys.executable,str(S/"A09_A11_TRACE_Forecasting.py"),*extra],check=True)

if __name__=="__main__": main()
