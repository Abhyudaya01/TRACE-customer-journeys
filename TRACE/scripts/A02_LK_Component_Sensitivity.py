# TRACE — Lu & Kannan frozen component sensitivity (not retrained ablation)
# Reuses original notebook 14 preprocessing, features, input adapter and notebook 03 model.
import os, time, json, math, hashlib, copy
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score, average_precision_score
from IPython.display import display

EXPECTED_PROTOCOL = {'dataset': 'attribution_data.csv', 'dataset_sha256': 'b17dde7505e6fb41b9fd21bdbb587adc425e53f8d9e1df0a6ccea78092df5ee4', 'seed': 42, 'window_hours': 12, 'horizon_windows': 1, 'calendar_origin': '2018-07-01T12:00:00+00:00', 'n_windows': 61, 'n_forecast_windows': 60, 'n_users': 240108, 'n_channels': 5, 'target_names': ['Facebook', 'Instagram', 'Online Display', 'Online Video', 'Paid Search', 'Conversion'], 'n_development_users': 120054, 'n_test_users': 120054, 'n_cv_folds': 5, 'development_user_index_sha256': '6e896c9dd81cd640c91d06dde17b875a712d39c1930d548b25d390c08a329735', 'test_user_index_sha256': '1e74c23c11533fda94b430b26e5bcd5040d632ae8cf489a3429ac1188424f64a', 'customer_index_mapping_sha256': '3417b275a5619dba85c8d68a559303a0782142a1e50ce6f5d3da2da396d49255', 'folds': [{'fold': 1, 'train_sha256': '8f135a1f318cc2ee433f73403904e59308d84f18df722e830435f75beeda3ed3', 'val_sha256': 'bd1f935197ce521ca0d15b97d73c803dba2418563624f8ce1410779480efb98c'}, {'fold': 2, 'train_sha256': 'fea431a96f286b26796af676cbcb435bc5d62bcc39372961f00fbddd5ce2bf2e', 'val_sha256': '978f57aa00968808d2442985729e1305969f6b2e3473db96580f6829003467aa'}, {'fold': 3, 'train_sha256': '818d2075ed6fc7ce5fc2685aa5ffb3a2a93e7449228985ed1664876ac1741e82', 'val_sha256': '3ba0081f8c140ba1ff4cdabb3b3b65cdb00fc19f6e02e259d30d639db16a8884'}, {'fold': 4, 'train_sha256': 'a16be647bff0ad4a397fd41268c1963b0e83b467efd630e43c932ec5acceba42', 'val_sha256': '2e694764acb51559e7af84b10fc954ad2ea6bda26a65cc9c96e378300af144ac'}, {'fold': 5, 'train_sha256': 'b41686a9e940aaef810de57e1123b7650823fbbe5c897c6d5804bbe6e54ab540', 'val_sha256': 'b80ad8f23ae31319ba54126d2557e8645557ac4d45a48d2de3cda737d0f5200c'}], 'primary_metric': 'ROC-AUC', 'full_calendar_panel': True, 'causal_eligibility_mask_available': True, 'raw_duplicates_removed': False}
ORIGINAL_ARCH = 'class RelationalBlock(nn.Module):\n    def __init__(self,d,h,p,relational=True,heterogeneous=True):\n        super().__init__(); assert d%h==0\n        self.h=h; self.dh=d//h; self.p=p; self.relational=relational; self.heterogeneous=heterogeneous\n        self.n1=nn.LayerNorm(d); self.n2=nn.LayerNorm(d)\n        self.qkv=nn.Linear(d,3*d); self.out=nn.Linear(d,d)\n        self.time=nn.Embedding(32,h); nn.init.zeros_(self.time.weight)\n        self.decay=nn.Parameter(torch.full((h,),-2.)); self.repeat=nn.Parameter(torch.zeros(h))\n        self.condition=nn.Linear(d,2*h); nn.init.zeros_(self.condition.weight); nn.init.zeros_(self.condition.bias)\n        self.up=nn.Linear(d,6*d); self.down=nn.Linear(3*d,d); self.drop=nn.Dropout(p)\n    def forward(self,x,valid,age,buckets,repeated,context):\n        B,L,D=x.shape\n        q,k,v=self.qkv(self.n1(x)).reshape(B,L,3,self.h,self.dh).permute(2,0,3,1,4).unbind(0)\n        if self.relational:\n            decay,repeat=self.condition(context).float().chunk(2,-1) if self.heterogeneous else (0.,0.)\n            decay=F.softplus(self.decay+decay); repeat=self.repeat+repeat\n            bias=self.time(buckets).permute(0,3,1,2)+repeat.reshape(-1,self.h,1,1)*repeated[:,None]\n            bias=bias-decay.reshape(-1,self.h,1,1)*torch.log1p(age)[:,None,None,:]\n            mask=bias.to(q.dtype).masked_fill(~valid[:,None,None,:],float("-inf"))\n        else: mask=valid[:,None,None,:]\n        z=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=self.p if self.training else 0.)\n        x=x+self.drop(self.out(z.transpose(1,2).reshape(B,L,D)))\n        a,b=self.up(self.n2(x)).chunk(2,-1)\n        return x+self.drop(self.down(a*F.silu(b)))\n\nclass Backbone(nn.Module):\n    def __init__(self,cfg):\n        super().__init__(); d=cfg[\'d\']; self.cfg=dict(cfg)\n        self.camp=nn.Embedding(676,64,padding_idx=0)\n        self.cat=nn.Embedding(9*(HASH_BINS+1),16); self.register_buffer(\'offsets\',torch.arange(9)*(HASH_BINS+1))\n        self.adapter=nn.Sequential(nn.Linear(64+9*16+4,d),nn.LayerNorm(d),nn.GELU(),nn.Linear(d,d))\n        self.rank=nn.Embedding(129,d); self.cls=nn.Parameter(torch.randn(1,1,d)*.02)\n        self.context=nn.Sequential(nn.Linear(STAT_DIM,d),nn.LayerNorm(d),nn.GELU(),nn.Linear(d,d))\n        self.blocks=nn.ModuleList([RelationalBlock(d,cfg[\'h\'],cfg[\'dropout\'],cfg[\'relational\'],cfg[\'heterogeneous\']) for _ in range(cfg[\'layers\'])])\n        self.engage=nn.Sequential(nn.Linear(2*d+1,d),nn.LayerNorm(d),nn.GELU())\n        self.sequence=nn.Sequential(nn.Linear(2*d,d),nn.LayerNorm(d),nn.GELU())\n        self.fusion=nn.Linear(3*d,3); self.norm=nn.LayerNorm(d); self.drop=nn.Dropout(cfg[\'dropout\'])\n    def forward(self,b):\n        c=b[\'campaign\']; age=b[\'age\']; valid=b[\'valid\']; B,L=c.shape\n        cat=self.cat(b[\'cats\']+self.offsets).flatten(-2)\n        num=torch.stack([b[\'click\'],torch.log1p(b[\'cost\']*1e6),torch.log1p(age),torch.log1p(b[\'gap\'])],-1)\n        rank=(valid.sum(1,keepdim=True)-torch.arange(L,device=c.device)[None,:]).clamp(0,128)\n        x=self.drop(self.adapter(torch.cat([self.camp(c),cat,num],-1))+self.rank(rank))\n        context=self.context(b[\'stats\']) if self.cfg[\'summary\'] else torch.zeros(B,x.shape[-1],device=x.device,dtype=x.dtype)\n        z=torch.cat([self.cls.expand(B,-1,-1).to(x.dtype),x],1)\n        cp=F.pad(c,(1,0)); ap=F.pad(age,(1,0)); vp=F.pad(valid,(1,0),value=True)\n        delta=ap[:,:,None]-ap[:,None,:]\n        buckets=torch.log2(1+delta.abs()*60).floor().long().clamp(0,15)+16*(delta<0).long()\n        repeated=(cp[:,:,None]==cp[:,None,:])&(cp[:,:,None]>0)\n        for block in self.blocks: z=block(z,vp,ap,buckets,repeated,context)\n        tokens=z[:,1:]; exposure=(tokens*valid[:,:,None]).sum(1)/valid.sum(1,keepdim=True).clamp_min(1)\n        clicked=valid&(b[\'click\']>0); engaged=(tokens*clicked[:,:,None]).sum(1)/clicked.sum(1,keepdim=True).clamp_min(1)\n        eng=self.engage(torch.cat([exposure,engaged,torch.log1p(clicked.sum(1,keepdim=True).float())],1))\n        seq=self.sequence(torch.cat([z[:,0],exposure],1))\n        weights=self.fusion(torch.cat([seq,eng,context],1)).float()\n        if not self.cfg[\'engagement\']: weights[:,1]=float(\'-inf\')\n        if not self.cfg[\'summary\']: weights[:,2]=float(\'-inf\')\n        weights=weights.softmax(-1).to(seq.dtype)\n        return self.norm((torch.stack([seq,eng,context],1)*weights[:,:,None]).sum(1))\n\nclass TRACE(nn.Module):\n    def __init__(self,cfg):\n        super().__init__(); self.cfg=dict(cfg); d=cfg[\'d\']; n=cfg[\'experts\']\n        self.backbone=Backbone(cfg)\n        self.experts=nn.ModuleList([nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Dropout(cfg[\'dropout\']),nn.Linear(2*d,d)) for _ in range(n)])\n        self.gates=nn.ModuleList([nn.Linear(d,n) for _ in range(2)])\n        self.conv=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,1)); self.activity=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,1)); self.campaign=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,675))\n    def forward(self,b):\n        z=self.backbone(b); ex=torch.stack([e(z) for e in self.experts],1)\n        g=torch.stack([gate(z).float().softmax(-1) for gate in self.gates],1)\n        task=z[:,None]+torch.einsum(\'btn,bnd->btd\',g.to(ex.dtype),ex)\n        return self.conv(task[:,0]).squeeze(-1).float(),self.activity(task[:,1]).squeeze(-1).float(),self.campaign(task[:,1]).float(),g'
PANEL_SOURCE = '\n# ============================================================\n# CELL 2 — CUSTOMER PANELS AND EXPERIMENTAL SPLITS\n# TRACE vs LU & KANNAN — PUBLIC DATASET\n#\n# Reference: Web Appendix D, Tables W17-W19\n#\n# NO TRAINING\n# NO TEST PREDICTIONS\n# NO EXISTING FILE MODIFICATIONS\n# ============================================================\n\nimport numpy as np\nimport pandas as pd\nimport json\nimport hashlib\n\nfrom sklearn.model_selection import KFold\nfrom IPython.display import display\n\nSEED = 42\nWINDOW_HOURS = 12\n\nCHANNELS = [\n    "Facebook",\n    "Instagram",\n    "Online Display",\n    "Online Video",\n    "Paid Search"\n]\n\nTARGET_NAMES = CHANNELS + ["Conversion"]\n\nN_CHANNELS = len(CHANNELS)\nN_TARGETS = len(TARGET_NAMES)\nCONVERSION_IDX = N_CHANNELS\n\nprint("=" * 75)\nprint("LU & KANNAN — CUSTOMER PANEL CONSTRUCTION")\nprint("=" * 75)\n\nassert len(df) == 586_737\nassert df["cookie"].nunique() == 240_108\nassert df["conversion"].sum() == 17_639\nassert set(df["channel"]) == set(CHANNELS)\n\n# ============================================================\n# 1. PREPARE EVENT TABLE\n# ============================================================\n# Preserve all original rows.\n# Conversion value is not used as a model input.\n# ============================================================\n\nevents = df[\n    [\n        "cookie",\n        "time",\n        "channel",\n        "interaction",\n        "conversion"\n    ]\n].copy()\n\nevents["timestamp"] = pd.to_datetime(\n    events["time"],\n    utc=True,\n    errors="raise"\n)\n\nevents = events.sort_values(\n    ["cookie", "timestamp"],\n    kind="mergesort"\n).reset_index(drop=True)\n\nassert events["timestamp"].notna().all()\n\nassert events["conversion"].isin([0, 1]).all()\n\nassert np.array_equal(\n    events["interaction"].eq("conversion").to_numpy(),\n    events["conversion"].eq(1).to_numpy()\n)\n\nprint("\\nEVENT TABLE")\n\nprint("Raw events retained:", f"{len(events):,}")\n\nprint(\n    "Exact duplicates retained:",\n    f"{df.duplicated().sum():,}"\n)\n\n# ============================================================\n# 2. CREATE GLOBAL CUSTOMER AND CHANNEL INDICES\n# ============================================================\n\nCUSTOMER_IDS = np.sort(\n    events["cookie"].unique()\n)\n\nN_USERS = len(CUSTOMER_IDS)\n\nuser_to_idx = {\n    cookie: idx\n    for idx, cookie in enumerate(CUSTOMER_IDS)\n}\n\nchannel_to_idx = {\n    channel: idx\n    for idx, channel in enumerate(CHANNELS)\n}\n\nevents["uid"] = (\n    events["cookie"]\n    .map(user_to_idx)\n    .astype(np.int32)\n)\n\nevents["channel_idx"] = (\n    events["channel"]\n    .map(channel_to_idx)\n    .astype(np.int8)\n)\n\nassert N_USERS == 240_108\n\nprint("\\nCHANNEL MAPPING")\n\ndisplay(pd.DataFrame({\n    "channel": CHANNELS,\n    "target_index": np.arange(N_CHANNELS),\n    "embedding_index": np.arange(\n        1, N_CHANNELS + 1\n    )\n}))\n\nprint("Conversion target index:", CONVERSION_IDX)\n\n# ============================================================\n# 3. CONSTRUCT 12-HOUR CALENDAR WINDOWS\n# ============================================================\n# Reconstruction choice:\n# UTC calendar alignment anchored to the first\n# observed 12-hour window.\n# ============================================================\n\nWINDOW_DELTA = pd.Timedelta(\n    hours=WINDOW_HOURS\n)\n\nORIGIN = events["timestamp"].min().floor("12h")\n\nLAST_WINDOW = (\n    events["timestamp"].max().floor("12h")\n)\n\nN_WINDOWS = int(\n    (LAST_WINDOW - ORIGIN) / WINDOW_DELTA\n) + 1\n\nevents["window"] = (\n    (events["timestamp"] - ORIGIN)\n    // WINDOW_DELTA\n).astype(np.int16)\n\nassert events["window"].min() == 0\n\nassert events["window"].max() == N_WINDOWS - 1\n\nassert N_WINDOWS == 61\n\nWINDOW_STARTS = pd.date_range(\n    start=ORIGIN,\n    periods=N_WINDOWS,\n    freq="12h"\n)\n\nprint("\\nTIME WINDOW CONFIGURATION")\n\nprint("Origin:", ORIGIN)\nprint("Last window:", LAST_WINDOW)\nprint("Number of windows:", N_WINDOWS)\nprint("Hours per window:", WINDOW_HOURS)\nprint("Forecast horizon: 1 window")\n\n# ============================================================\n# 4. BUILD DENSE BINARY CUSTOMER PANEL\n# ============================================================\n#\n# PANEL shape:\n# [customer, calendar window, interaction type]\n#\n# Dimensions 0..4: channel activity\n# Dimension 5: conversion\n#\n# Each row is associated with a channel, including\n# conversion rows, consistent with Table W17.\n#\n# All-zero periods represent inactivity.\n# No customers are dropped.\n# ============================================================\n\nPANEL = np.zeros(\n    (N_USERS, N_WINDOWS, N_TARGETS),\n    dtype=np.uint8\n)\n\nu = events["uid"].to_numpy(\n    dtype=np.int64\n)\n\nw = events["window"].to_numpy(\n    dtype=np.int64\n)\n\nc = events["channel_idx"].to_numpy(\n    dtype=np.int64\n)\n\n# Channel activity indicators.\n\nPANEL[u, w, c] = 1\n\n# Conversion indicators.\n\nconverted = (\n    events["conversion"].to_numpy() == 1\n)\n\nPANEL[\n    u[converted],\n    w[converted],\n    CONVERSION_IDX\n] = 1\n\nassert PANEL.shape == (\n    240_108, 61, 6\n)\n\nassert np.all(PANEL <= 1)\n\n# Each converting customer has exactly one conversion.\n# Consequently, binary aggregation should preserve\n# the original total conversion count.\n\nassert int(\n    PANEL[:, :, CONVERSION_IDX].sum()\n) == 17_639\n\nassert np.all(\n    PANEL[:, :, CONVERSION_IDX].sum(axis=1) <= 1\n)\n\nACTIVE = PANEL[:, :, :N_CHANNELS].any(axis=-1)\n\nassert np.all(ACTIVE.any(axis=1))\n\nprint("\\nCUSTOMER PANEL")\n\nprint("Shape:", PANEL.shape)\nprint("Dtype:", PANEL.dtype)\n\nprint(\n    "Memory MiB:",\n    round(PANEL.nbytes / 2**20, 3)\n)\n\nprint(\n    "Total customer-periods:",\n    f"{N_USERS * N_WINDOWS:,}"\n)\n\nprint(\n    "Total active customer-periods:",\n    f"{ACTIVE.sum():,}"\n)\n\nprint(\n    "Total inactive customer-periods:",\n    f"{(~ACTIVE).sum():,}"\n)\n\nprint(\n    "Inactive period fraction:",\n    f"{(~ACTIVE).mean():.6%}"\n)\n\n# ============================================================\n# 5. INVESTIGATE TABLE W18 VISIT COUNTS\n# ============================================================\n# Compare possible counting conventions.\n#\n# This is an audit, not a filtering operation.\n# ============================================================\n\nraw_counts = events.groupby("uid").size()\n\ndeduplicated_counts = (\n    events\n    .drop_duplicates(\n        [\n            "cookie",\n            "time",\n            "channel",\n            "interaction",\n            "conversion"\n        ]\n    )\n    .groupby("uid")\n    .size()\n)\n\nactive_period_counts = ACTIVE.sum(axis=1)\n\nchannel_period_counts = (\n    PANEL[:, :, :N_CHANNELS]\n    .sum(axis=(1, 2))\n)\n\nimpression_counts = (\n    events.loc[\n        events["interaction"] == "impression"\n    ]\n    .groupby("uid")\n    .size()\n    .reindex(\n        np.arange(N_USERS),\n        fill_value=0\n    )\n)\n\njourney_audit = pd.DataFrame([\n    {\n        "definition": "Raw interaction rows",\n        "zero": int((raw_counts == 0).sum()),\n        "single": int((raw_counts == 1).sum()),\n        "multiple": int((raw_counts > 1).sum())\n    },\n    {\n        "definition": "Deduplicated interaction rows",\n        "zero": int((deduplicated_counts == 0).sum()),\n        "single": int((deduplicated_counts == 1).sum()),\n        "multiple": int((deduplicated_counts > 1).sum())\n    },\n    {\n        "definition": "Active 12-hour periods",\n        "zero": int((active_period_counts == 0).sum()),\n        "single": int((active_period_counts == 1).sum()),\n        "multiple": int((active_period_counts > 1).sum())\n    },\n    {\n        "definition": "Unique channel-period pairs",\n        "zero": int((channel_period_counts == 0).sum()),\n        "single": int((channel_period_counts == 1).sum()),\n        "multiple": int((channel_period_counts > 1).sum())\n    },\n    {\n        "definition": "Impression rows only",\n        "zero": int((impression_counts == 0).sum()),\n        "single": int((impression_counts == 1).sum()),\n        "multiple": int((impression_counts > 1).sum())\n    },\n    {\n        "definition": "Published Table W18",\n        "zero": 0,\n        "single": 152_663,\n        "multiple": 87_445\n    }\n])\n\njourney_audit["matches_W18"] = (\n    (journey_audit["zero"] == 0)\n    & (journey_audit["single"] == 152_663)\n    & (journey_audit["multiple"] == 87_445)\n)\n\nprint("\\nTABLE W18 VISIT COUNT INVESTIGATION")\n\ndisplay(journey_audit)\n\n# ============================================================\n# 6. CREATE NEXT-PERIOD FORECASTING ALIGNMENT\n# ============================================================\n#\n# X at period t predicts Y at period t+1.\n#\n# These arrays are aligned views.\n# A future model must use only the historical\n# prefix ending at the forecast origin.\n# ============================================================\n\nX_PANEL = PANEL[:, :-1, :]\nY_PANEL = PANEL[:, 1:, :]\n\nN_FORECAST_WINDOWS = N_WINDOWS - 1\n\nassert X_PANEL.shape == (\n    N_USERS, N_FORECAST_WINDOWS, N_TARGETS\n)\n\nassert Y_PANEL.shape == X_PANEL.shape\n\nassert np.array_equal(\n    X_PANEL[:, 1:, :],\n    Y_PANEL[:, :-1, :]\n)\n\nprint("\\nFORECAST ALIGNMENT")\n\nprint("Historical panel shape:", X_PANEL.shape)\nprint("Target panel shape:", Y_PANEL.shape)\n\nprint(\n    "First target period:",\n    WINDOW_STARTS[1]\n)\n\nprint(\n    "Last target period:",\n    WINDOW_STARTS[-1]\n)\n\nprint(\n    "Total forecasting positions:",\n    f"{N_USERS * N_FORECAST_WINDOWS:,}"\n)\n\n# ============================================================\n# 7. AUDIT CUSTOMER AVAILABILITY AT FORECAST TIME\n# ============================================================\n# The full calendar panel retrospectively includes\n# all customers observed during July.\n#\n# Construct an additional causal eligibility mask\n# identifying customers who have already appeared\n# by the prediction origin.\n#\n# Keep both protocols for later reporting.\n# ============================================================\n\nKNOWN_AT_ORIGIN = np.maximum.accumulate(\n    ACTIVE,\n    axis=1\n)[:, :-1]\n\nassert KNOWN_AT_ORIGIN.shape == (\n    N_USERS, N_FORECAST_WINDOWS\n)\n\nassert KNOWN_AT_ORIGIN.dtype == np.bool_\n\nprint("\\nFORECAST ELIGIBILITY")\n\nprint(\n    "Full calendar-panel positions:",\n    f"{KNOWN_AT_ORIGIN.size:,}"\n)\n\nprint(\n    "Previously observed customer positions:",\n    f"{KNOWN_AT_ORIGIN.sum():,}"\n)\n\nprint(\n    "Pre-first-interaction positions:",\n    f"{(~KNOWN_AT_ORIGIN).sum():,}"\n)\n\n# ============================================================\n# 8. CUSTOMER-DISJOINT 50/50 HOLDOUT\n# ============================================================\n# Random split by customer, not by interaction row.\n#\n# No stratification by future conversion outcome.\n# ============================================================\n\nrng = np.random.default_rng(SEED)\n\nall_users = rng.permutation(\n    N_USERS\n).astype(np.int32)\n\nn_dev = N_USERS // 2\n\nDEV_USERS = np.sort(\n    all_users[:n_dev]\n)\n\nTEST_USERS = np.sort(\n    all_users[n_dev:]\n)\n\nassert len(DEV_USERS) == 120_054\nassert len(TEST_USERS) == 120_054\n\nassert np.intersect1d(\n    DEV_USERS, TEST_USERS\n).size == 0\n\nassert np.array_equal(\n    np.sort(\n        np.concatenate([\n            DEV_USERS, TEST_USERS\n        ])\n    ),\n    np.arange(N_USERS)\n)\n\nprint("\\nCUSTOMER HOLDOUT")\n\nprint(\n    "Development customers:",\n    f"{len(DEV_USERS):,}"\n)\n\nprint(\n    "Held-out customers:",\n    f"{len(TEST_USERS):,}"\n)\n\nprint("Development/test overlap: 0")\n\n# ============================================================\n# 9. FIVE-FOLD CROSS-VALIDATION\n# ============================================================\n# Five folds exclusively within development users.\n#\n# Holdout customers never enter these folds.\n# ============================================================\n\nkf = KFold(\n    n_splits=5,\n    shuffle=True,\n    random_state=SEED\n)\n\nFOLDS = []\n\nfold_rows = []\n\nfor fold, (tr, va) in enumerate(\n    kf.split(DEV_USERS),\n    start=1\n):\n\n    train_users = DEV_USERS[tr]\n    val_users = DEV_USERS[va]\n\n    assert np.intersect1d(\n        train_users, val_users\n    ).size == 0\n\n    assert np.intersect1d(\n        train_users, TEST_USERS\n    ).size == 0\n\n    assert np.intersect1d(\n        val_users, TEST_USERS\n    ).size == 0\n\n    FOLDS.append({\n        "fold": fold,\n        "train_users": train_users,\n        "val_users": val_users\n    })\n\n    fold_rows.append({\n        "fold": fold,\n        "train_users": len(train_users),\n        "val_users": len(val_users),\n        "train_positions": (\n            len(train_users)\n            * N_FORECAST_WINDOWS\n        ),\n        "val_positions": (\n            len(val_users)\n            * N_FORECAST_WINDOWS\n        ),\n        "customer_overlap": 0,\n        "test_overlap": 0\n    })\n\nall_validation_users = np.concatenate([\n    f["val_users"]\n    for f in FOLDS\n])\n\nassert np.array_equal(\n    np.sort(all_validation_users),\n    DEV_USERS\n)\n\nprint("\\nFIVE-FOLD CROSS-VALIDATION")\n\ndisplay(pd.DataFrame(fold_rows))\n\n# ============================================================\n# 10. DEVELOPMENT-ONLY TARGET DISTRIBUTION\n# ============================================================\n# Do not compute test model scores or use test\n# target distributions to select hyperparameters.\n# ============================================================\n\ndev_counts = np.zeros(\n    N_TARGETS,\n    dtype=np.int64\n)\n\nfor start in range(\n    0, len(DEV_USERS), 10_000\n):\n\n    users = DEV_USERS[\n        start:start + 10_000\n    ]\n\n    dev_counts += Y_PANEL[users].sum(\n        axis=(0, 1),\n        dtype=np.int64\n    )\n\nn_dev_positions = (\n    len(DEV_USERS) * N_FORECAST_WINDOWS\n)\n\ntarget_statistics = pd.DataFrame({\n    "target": TARGET_NAMES,\n    "positive_positions": dev_counts,\n    "negative_positions": (\n        n_dev_positions - dev_counts\n    ),\n    "prevalence": (\n        dev_counts / n_dev_positions\n    )\n})\n\nassert np.all(dev_counts > 0)\n\nprint("\\nDEVELOPMENT TARGET DISTRIBUTION")\n\ndisplay(target_statistics)\n\n# These are diagnostic statistics only.\n# Actual class weights must be fitted separately\n# using each fold\'s training users.\n\n# ============================================================\n# 11. RECORD REPRODUCIBLE PROTOCOL\n# ============================================================\n\ndef array_sha256(arr):\n\n    return hashlib.sha256(\n        np.ascontiguousarray(arr).tobytes()\n    ).hexdigest()\n\nPUBLIC_PROTOCOL = {\n    "dataset": RAW_PATH.name,\n    "dataset_sha256": DATASET_SHA256,\n    "seed": SEED,\n    "window_hours": WINDOW_HOURS,\n    "horizon_windows": 1,\n    "calendar_origin": ORIGIN.isoformat(),\n    "n_windows": N_WINDOWS,\n    "n_forecast_windows": N_FORECAST_WINDOWS,\n    "n_users": N_USERS,\n    "n_channels": N_CHANNELS,\n    "target_names": TARGET_NAMES,\n    "n_development_users": len(DEV_USERS),\n    "n_test_users": len(TEST_USERS),\n    "n_cv_folds": len(FOLDS),\n    "development_user_index_sha256": (\n        array_sha256(DEV_USERS)\n    ),\n    "test_user_index_sha256": (\n        array_sha256(TEST_USERS)\n    ),\n    "customer_index_mapping_sha256": (\n        hashlib.sha256(\n            json.dumps(\n                CUSTOMER_IDS.tolist(),\n                ensure_ascii=False\n            ).encode("utf-8")\n        ).hexdigest()\n    ),\n    "folds": [\n        {\n            "fold": f["fold"],\n            "train_sha256": array_sha256(\n                f["train_users"]\n            ),\n            "val_sha256": array_sha256(\n                f["val_users"]\n            )\n        }\n        for f in FOLDS\n    ],\n    "primary_metric": "ROC-AUC",\n    "full_calendar_panel": True,\n    "causal_eligibility_mask_available": True,\n    "raw_duplicates_removed": False\n}\n\nprint("\\nEXPERIMENTAL PROTOCOL")\n\nprint(json.dumps(\n    PUBLIC_PROTOCOL,\n    indent=2\n))\n\n# ============================================================\n# 12. FINAL SUMMARY\n# ============================================================\n\nprint("\\n" + "=" * 75)\nprint("CELL 2 COMPLETE")\nprint("=" * 75)\n\nprint("Customer panel construction: PASSED")\nprint("Binary interaction encoding: PASSED")\nprint("Conversion count preservation: PASSED")\nprint("Next-period target alignment: PASSED")\nprint("50/50 customer holdout: PASSED")\nprint("Five-fold cross-validation: PASSED")\nprint("Customer-disjoint splits: PASSED")\nprint("Causal eligibility mask: CREATED")\nprint("Split fingerprints: RECORDED")\n\nprint("\\nTraining performed: NONE")\nprint("Test predictions generated: NONE")\nprint("Existing files modified: NONE")\n\nprint("\\nReady for TRACE architecture adaptation.")\n'

TRACE_SEQ_LEN=64
TRACE_STAT_DIM=13
def trace_public_history(
    panel,
    users,
    origins,
    seq_len=TRACE_SEQ_LEN
):

    users = np.asarray(
        users, dtype=np.int64
    )

    origins = np.asarray(
        origins, dtype=np.int64
    )

    assert users.ndim == 1
    assert origins.ndim == 1
    assert len(users) == len(origins)
    assert len(users) > 0
    assert seq_len > 0

    assert np.all(
        (users >= 0)
        & (users < panel.shape[0])
    )

    assert np.all(
        (origins >= 0)
        & (origins < panel.shape[1] - 1)
    )

    B = len(users)

    # --------------------------------------------------------
    # Read strictly historical periods.
    #
    # Clipping ensures the array lookup itself never
    # reads beyond an individual forecast origin.
    # --------------------------------------------------------

    T = int(origins.max()) + 1

    calendar = np.arange(
        T, dtype=np.int64
    )[None, :]

    observed = (
        calendar <= origins[:, None]
    )

    safe_calendar = np.minimum(
        calendar,
        origins[:, None]
    )

    past = panel[
        users[:, None],
        safe_calendar
    ].copy()

    past[~observed] = 0

    active = (
        past.any(axis=-1) & observed
    )

    counts = active.sum(
        axis=1,
        dtype=np.int64
    )

    retained = np.minimum(
        counts, seq_len
    )

    L = max(
        1, int(retained.max())
    )

    # --------------------------------------------------------
    # Allocate right-padded activity tokens.
    # --------------------------------------------------------

    channels = np.zeros(
        (B, L, N_CHANNELS),
        dtype=np.float32
    )

    conversion = np.zeros(
        (B, L),
        dtype=np.float32
    )

    token_windows = np.full(
        (B, L),
        -1,
        dtype=np.int64
    )

    valid = np.zeros(
        (B, L),
        dtype=np.bool_
    )

    # Chronological rank of each active period.

    ranks = np.cumsum(
        active,
        axis=1,
        dtype=np.int64
    ) - 1

    rows, windows = np.nonzero(active)

    history_offset = counts - retained

    token_index = (
        ranks[rows, windows]
        - history_offset[rows]
    )

    keep = token_index >= 0

    rows = rows[keep]
    windows = windows[keep]
    token_index = token_index[keep]

    channels[
        rows,
        token_index
    ] = past[
        rows,
        windows,
        :N_CHANNELS
    ]

    conversion[
        rows,
        token_index
    ] = past[
        rows,
        windows,
        CONVERSION_IDX
    ]

    token_windows[
        rows,
        token_index
    ] = windows

    valid[
        rows,
        token_index
    ] = True

    # --------------------------------------------------------
    # Relative temporal features.
    #
    # Age is measured from the beginning of the
    # active historical period to the forecast cutoff.
    # Most recent possible age = 12 hours.
    # --------------------------------------------------------

    cutoff_windows = origins + 1

    age = np.where(
        valid,
        (
            cutoff_windows[:, None]
            - token_windows
        ) * WINDOW_HOURS,
        0
    ).astype(np.float32)

    gap = np.zeros_like(age)

    if L > 1:

        gap[:, 1:] = (
            np.maximum(
                age[:, :-1] - age[:, 1:],
                0
            )
            * valid[:, 1:]
        )

    assert np.all(age[valid] > 0)

    # --------------------------------------------------------
    # Historical summary statistics.
    #
    # These use the complete observed prefix,
    # not just the retained activity tokens.
    # --------------------------------------------------------

    all_age = (
        cutoff_windows[:, None] - calendar
    ) * WINDOW_HOURS

    last_age = np.where(
        counts > 0,
        np.where(
            active, all_age, np.inf
        ).min(axis=1),
        0
    )

    first_age = np.where(
        counts > 0,
        np.where(
            active, all_age, 0
        ).max(axis=1),
        0
    )

    recent_counts = [
        (
            active & (all_age <= hours)
        ).sum(axis=1)
        for hours in (12, 48, 168)
    ]

    past_conversion = (
        past[:, :, CONVERSION_IDX]
        .astype(np.float32)
    )

    all_conversions = (
        past_conversion.sum(axis=1)
    )

    recent_conversions = (
        past_conversion
        * (all_age <= 48)
    ).sum(axis=1)

    cutoff_hours = (
        ORIGIN.hour
        + cutoff_windows * WINDOW_HOURS
    )

    phase = (
        2 * np.pi
        * (cutoff_hours % 24) / 24
    )

    stats = np.stack([
        np.log1p(counts),
        np.log1p(last_age),
        np.log1p(first_age),
        np.log1p(recent_counts[0]),
        np.log1p(recent_counts[1]),
        np.log1p(recent_counts[2]),
        np.log1p(all_conversions),
        np.log1p(recent_conversions),
        (counts == 0).astype(np.float32),
        np.sin(phase),
        np.cos(phase),
        all_conversions / np.maximum(counts, 1),
        np.log1p(
            cutoff_windows * WINDOW_HOURS / 24
        )
    ], axis=1).astype(np.float32)

    assert stats.shape == (
        B, TRACE_STAT_DIM
    )

    assert np.isfinite(stats).all()

    assert np.array_equal(
        valid.sum(axis=1),
        retained
    )

    return {
        "channels": channels,
        "conversion": conversion,
        "age": age,
        "gap": gap,
        "valid": valid,
        "stats": stats,
        "token_windows": token_windows
    }

def trace_public_batch(
    users,
    origins,
    targets=True
):

    users = np.asarray(
        users, dtype=np.int64
    )

    origins = np.asarray(
        origins, dtype=np.int64
    )

    assert np.all(
        (users >= 0) & (users < N_USERS)
    )

    assert IS_DEVELOPMENT_USER[
        users
    ].all(), "Held-out test customers are locked."

    x = trace_public_history(
        PANEL,
        users,
        origins
    )

    if not targets:
        return x

    y = PANEL[
        users,
        origins + 1
    ].astype(np.float32)

    activity = (
        y[:, :N_CHANNELS]
        .any(axis=1)
        .astype(np.float32)
    )

    target = {
        "y": y,
        "conversion": y[:, CONVERSION_IDX],
        "campaign": y[:, :N_CHANNELS],
        "activity": activity,
        "eligible": KNOWN_AT_ORIGIN[
            users, origins
        ]
    }

    return x, target

def original_trace_inputs(
    features,
    seq_len=64
):

    channels = features["channels"]

    B, _, C = channels.shape

    assert C == 5

    # --------------------------------------------------------
    # Expand historical multi-hot periods into
    # channel-period tokens.
    # --------------------------------------------------------

    row, token, channel = np.nonzero(
        channels > 0
    )

    counts = np.bincount(
        row,
        minlength=B
    ).astype(np.int64)

    retained = np.minimum(
        counts,
        seq_len
    )

    L = max(
        1,
        int(retained.max())
    )

    campaign = np.zeros(
        (B, L),
        dtype=np.int64
    )

    age = np.zeros(
        (B, L),
        dtype=np.float32
    )

    valid = np.zeros(
        (B, L),
        dtype=np.bool_
    )

    all_ages = features["age"][
        row, token
    ]

    offsets = (
        np.cumsum(counts) - counts
    )

    rank = (
        np.arange(len(row))
        - offsets[row]
    )

    retained_rank = (
        rank
        - (counts - retained)[row]
    )

    keep = retained_rank >= 0

    rr = row[keep]
    jj = retained_rank[keep]

    campaign[rr, jj] = (
        channel[keep] + 1
    )

    age[rr, jj] = all_ages[keep]

    valid[rr, jj] = True

    # --------------------------------------------------------
    # Relative temporal gaps.
    # --------------------------------------------------------

    gap = np.zeros_like(age)

    if L > 1:

        gap[:, 1:] = (
            np.maximum(
                age[:, :-1] - age[:, 1:],
                0
            )
            * valid[:, 1:]
        )

    # --------------------------------------------------------
    # Historical channel-period counts.
    #
    # Summary statistics include observations
    # outside the retained token sequence.
    # --------------------------------------------------------

    recent = [

        np.bincount(
            row,
            weights=(
                all_ages <= hours
            ).astype(np.float32),
            minlength=B
        )

        for hours in (12, 48, 168)
    ]

    zero = np.zeros(
        B,
        dtype=np.float32
    )

    s = features["stats"]

    # --------------------------------------------------------
    # Reconstruct original TRACE's 15-feature
    # historical statistics.
    # --------------------------------------------------------

    stats = np.stack([

        np.log1p(counts),

        s[:, 1],   # Last activity age

        s[:, 2],   # First activity age

        np.log1p(recent[0]),

        np.log1p(recent[1]),

        np.log1p(recent[2]),

        zero,      # Historical clicks

        zero,      # Recent clicks

        zero,      # Historical cost

        zero,      # Recent cost

        (counts == 0).astype(np.float32),

        s[:, 9],   # Calendar sine

        s[:, 10],  # Calendar cosine

        zero,      # Historical click rate

        s[:, 12]   # Elapsed observation days

    ], axis=1).astype(np.float32)

    # --------------------------------------------------------
    # Original TRACE batch schema.
    # --------------------------------------------------------

    result = {

        "campaign": campaign,

        "cats": np.zeros(
            (B, L, 9),
            dtype=np.int64
        ),

        "age": age,

        "gap": gap,

        "click": np.zeros_like(age),

        "cost": np.zeros_like(age),

        "valid": valid,

        "stats": stats
    }

    assert stats.shape == (B, 15)

    assert np.array_equal(
        valid.sum(1),
        retained
    )

    assert np.all(
        age[valid] > 0
    )

    assert np.all(
        campaign[~valid] == 0
    )

    assert np.isfinite(stats).all()

    return {

        key: torch.from_numpy(
            np.ascontiguousarray(value)
        ).to(DEVICE)

        for key, value in result.items()
    }

VARIANTS = ["Full TRACE", "w/o Temporal Distance", "w/o Recency Decay",
    "w/o Conditioned Decay", "w/o Channel Relations", "w/o Heterogeneous Conditioning",
    "w/o Engagement Branch", "w/o Context Summary", "Uniform Fusion", "Uniform Expert Routing"]

def sha_file(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()

def make_model(cfg, state, variant, device):
    source=ORIGINAL_ARCH
    cfg=dict(cfg)
    def replace(old,new):
        nonlocal source
        assert source.count(old)==1, old
        source=source.replace(old,new)
    if variant=="w/o Temporal Distance":
        replace("self.time(buckets).permute(0,3,1,2)","torch.zeros_like(self.time(buckets).permute(0,3,1,2))")
    elif variant=="w/o Recency Decay":
        replace("bias=bias-decay.reshape(-1,self.h,1,1)*torch.log1p(age)[:,None,None,:]","bias=bias")
    elif variant=="w/o Conditioned Decay":
        replace("decay=F.softplus(self.decay+decay); repeat=self.repeat+repeat","decay=F.softplus(self.decay); repeat=self.repeat+repeat")
    elif variant=="w/o Channel Relations":
        replace("*repeated[:,None]","*torch.zeros_like(repeated[:,None])")
    elif variant=="w/o Heterogeneous Conditioning": cfg['heterogeneous']=False
    elif variant=="w/o Engagement Branch": cfg['engagement']=False
    elif variant=="w/o Context Summary": cfg['summary']=False
    elif variant=="Uniform Fusion":
        replace("weights=self.fusion(torch.cat([seq,eng,context],1)).float()","weights=torch.zeros_like(self.fusion(torch.cat([seq,eng,context],1)).float())")
    elif variant=="Uniform Expert Routing":
        replace("gate(z).float().softmax(-1)","torch.zeros_like(gate(z).float()).softmax(-1)")
    elif variant!="Full TRACE": raise ValueError(variant)
    ns=dict(torch=torch,nn=nn,F=F,STAT_DIM=15,HASH_BINS=0)
    exec(compile(source,'original_TRACE_classes','exec'),ns)
    model=ns['TRACE'](cfg)
    # The target checkpoint already contains the adapted 5-channel head and embeddings.
    model.backbone.camp=nn.Embedding(6,64,padding_idx=0)
    model.backbone.cat=nn.Embedding.from_pretrained(torch.zeros(9,16),freeze=True)
    model.backbone.offsets=torch.arange(9)
    model.campaign=nn.Sequential(nn.LayerNorm(cfg['d']),nn.Linear(cfg['d'],5))
    model.load_state_dict(state,strict=True)
    return model.to(device).eval().requires_grad_(False)

@torch.inference_mode()
def predict_variant(model, users, origins, shift, batch):
    scores=np.empty((len(users),6),np.float32)
    started=time.perf_counter()
    for i in range(0,len(users),batch):
        j=min(i+batch,len(users))
        f=trace_public_batch(users[i:j],origins[i:j],targets=False)
        x=original_trace_inputs(f,seq_len=model.cfg['seq_len'])
        conv, activity, channel, gates=model(x)
        scores[i:j,:5]=(activity.sigmoid()[:,None]*(channel-shift).sigmoid()).cpu().numpy()
        scores[i:j,5]=conv.cpu().numpy()
    assert np.isfinite(scores).all()
    return scores,time.perf_counter()-started

def evaluate(scores,y,eligible):
    auc=[roc_auc_score(y[:,j],scores[:,j]) for j in range(6)]
    ap=[average_precision_score(y[:,j],scores[:,j]) for j in range(6)]
    return dict(macro_auc=float(np.mean(auc)),macro_ap=float(np.mean(ap)),
                conversion_auc=auc[5],conversion_ap=ap[5],
                observed_conversion_auc=roc_auc_score(y[eligible,5],scores[eligible,5]),
                channel_macro_auc=float(np.mean(auc[:5])),channel_macro_ap=float(np.mean(ap[:5])))

def lk_run():
    global DEVICE, RAW_PATH, DATASET_SHA256, df, IS_DEVELOPMENT_USER
    root=Path(globals().get('LK_ROOT','/content/drive/MyDrive/TRACE_LK_ABLATION'))
    RAW_PATH=root/'attribution_data.csv'
    ckpt_path=root/'scratch_fold1_best.pt'
    for p in [RAW_PATH,ckpt_path]: assert p.is_file(),f'Missing {p}'
    DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if DEVICE.type=='cpu': torch.set_num_threads(min(8,os.cpu_count() or 2))
    DATASET_SHA256=sha_file(RAW_PATH)
    assert DATASET_SHA256==EXPECTED_PROTOCOL['dataset_sha256'],'Dataset differs from original experiment'
    ck=torch.load(ckpt_path,map_location='cpu',weights_only=True)
    assert ck['initialization']=='Random TRACE' and ck['source_sha256'] is None
    assert ck['fold']==1 and ck['seed']==42
    assert abs(float(ck['metrics']['macro_auc'])-0.7762173689643074)<1e-7,'Not the original fold-1 best checkpoint'
    cfg=dict(ck['config']); state=ck['model']; shift=float(ck['channel_logit_shift'])
    assert all(cfg[k] for k in ['relational','heterogeneous','summary','engagement'])
    assert cfg['seq_len']==64 and cfg['experts']==4 and not cfg['use_click'] and not cfg['use_cost']
    ckhash=sha_file(ckpt_path)
    print('Device:',DEVICE,'Checkpoint SHA256:',ckhash,'Config:',cfg,flush=True)
    if globals().get('PUBLIC_PROTOCOL')!=EXPECTED_PROTOCOL:
        df=pd.read_csv(RAW_PATH)
        exec(compile(PANEL_SOURCE,'original_LK_panel','exec'),globals())
    assert PUBLIC_PROTOCOL==EXPECTED_PROTOCOL,'Original protocol fingerprints do not match'
    IS_DEVELOPMENT_USER=np.zeros(N_USERS,dtype=bool); IS_DEVELOPMENT_USER[DEV_USERS]=True
    train=np.asarray(FOLDS[0]['train_users']); val=np.asarray(FOLDS[0]['val_users'])
    assert not np.intersect1d(val,TEST_USERS).size
    train_y=PANEL[train,1:,:]
    pos=int(train_y[:,:,:5].sum()); neg=5*int(train_y[:,:,:5].any(-1).sum())-pos
    assert np.isclose(shift,math.log(neg/pos)),'Class weighting mismatch'
    del train_y
    batch=int(globals().get('LK_BATCH',512)); n=int(globals().get('LK_SAMPLE_USERS',4096))
    assert batch>0 and 1<=n<=len(val)
    chosen=np.sort(np.random.default_rng(20261210).choice(val,n,replace=False))
    users=np.repeat(chosen,N_FORECAST_WINDOWS); origins=np.tile(np.arange(N_FORECAST_WINDOWS),n)
    y=PANEL[users,origins+1,:]; eligible=KNOWN_AT_ORIGIN[users,origins].astype(bool)
    assert (y.sum(0)>0).all() and (y.sum(0)<len(y)).all()
    print('Fixed validation customers:',n,'positions:',len(y),'positives per target:',y.sum(0).tolist(),flush=True)
    model=make_model(cfg,state,'Full TRACE',DEVICE)
    # Profile a deterministic slice of actual validation examples (not used to choose variants).
    p=min(len(y),4096)
    predict_variant(model,users[:min(batch,p)],origins[:min(batch,p)],shift,batch)
    _,elapsed=predict_variant(model,users[:p],origins[:p],shift,batch)
    speed=p/elapsed
    print('Profile:',round(speed,1),'positions/s; estimated total minutes:',round(len(y)*len(VARIANTS)/speed/60,1),flush=True)
    del model
    if globals().get('LK_PROFILE_ONLY',True):
        print('PROFILE ONLY — no sensitivity table computed. Set LK_PROFILE_ONLY=False and call lk_run().',flush=True)
        return
    out=root/'sensitivity_results'/f'fold1_n{n}_{ckhash[:12]}_{time.strftime("%Y%m%d_%H%M%S")}'
    out.mkdir(parents=True,exist_ok=False)
    np.save(out/'validation_users.npy',chosen)
    (out/'protocol.json').write_text(json.dumps(dict(protocol=PUBLIC_PROTOCOL,checkpoint_sha256=ckhash,config=cfg,variants=VARIANTS,sample_seed=20261210,n_users=n,device=str(DEVICE),mode='frozen inference sensitivity',batch=batch),indent=2))
    rows=[]
    reference=None
    for variant in VARIANTS:
        model=make_model(cfg,state,variant,DEVICE)
        scores,seconds=predict_variant(model,users,origins,shift,batch)
        row=dict(variant=variant,positions=len(y),seconds=seconds,**evaluate(scores,y,eligible))
        if reference is None: reference=row.copy()
        for k in ['macro_auc','macro_ap','conversion_auc','conversion_ap','channel_macro_auc','channel_macro_ap']:
            row['delta_'+k]=row[k]-reference[k]
        rows.append(row)
        pd.DataFrame(rows).to_csv(out/'component_sensitivity.csv',index=False)
        print(row,flush=True)
        del model,scores
    print('COMPLETE — no weights updated, no test inference:',out)
    display(pd.DataFrame(rows).round(6))

if globals().get('LK_AUTORUN',True): lk_run()
