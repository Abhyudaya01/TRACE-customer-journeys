import torch
from torch import nn
from torch.nn import functional as F
HASH_BINS=8192
STAT_DIM=15

class RelationalBlock(nn.Module):
    def __init__(self,d,h,p,relational=True,heterogeneous=True):
        super().__init__(); assert d%h==0
        self.h=h; self.dh=d//h; self.p=p; self.relational=relational; self.heterogeneous=heterogeneous
        self.n1=nn.LayerNorm(d); self.n2=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d); self.out=nn.Linear(d,d)
        self.time=nn.Embedding(32,h); nn.init.zeros_(self.time.weight)
        self.decay=nn.Parameter(torch.full((h,),-2.)); self.repeat=nn.Parameter(torch.zeros(h))
        self.condition=nn.Linear(d,2*h); nn.init.zeros_(self.condition.weight); nn.init.zeros_(self.condition.bias)
        self.up=nn.Linear(d,6*d); self.down=nn.Linear(3*d,d); self.drop=nn.Dropout(p)
    def forward(self,x,valid,age,buckets,repeated,context):
        B,L,D=x.shape
        q,k,v=self.qkv(self.n1(x)).reshape(B,L,3,self.h,self.dh).permute(2,0,3,1,4).unbind(0)
        if self.relational:
            decay,repeat=self.condition(context).float().chunk(2,-1) if self.heterogeneous else (0.,0.)
            decay=F.softplus(self.decay+decay); repeat=self.repeat+repeat
            bias=self.time(buckets).permute(0,3,1,2)+repeat.reshape(-1,self.h,1,1)*repeated[:,None]
            bias=bias-decay.reshape(-1,self.h,1,1)*torch.log1p(age)[:,None,None,:]
            mask=bias.to(q.dtype).masked_fill(~valid[:,None,None,:],float("-inf"))
        else: mask=valid[:,None,None,:]
        z=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=self.p if self.training else 0.)
        x=x+self.drop(self.out(z.transpose(1,2).reshape(B,L,D)))
        a,b=self.up(self.n2(x)).chunk(2,-1)
        return x+self.drop(self.down(a*F.silu(b)))

class Backbone(nn.Module):
    def __init__(self,cfg):
        super().__init__(); d=cfg['d']; self.cfg=dict(cfg)
        self.camp=nn.Embedding(676,64,padding_idx=0)
        self.cat=nn.Embedding(9*(HASH_BINS+1),16); self.register_buffer('offsets',torch.arange(9)*(HASH_BINS+1))
        self.adapter=nn.Sequential(nn.Linear(64+9*16+4,d),nn.LayerNorm(d),nn.GELU(),nn.Linear(d,d))
        self.rank=nn.Embedding(129,d); self.cls=nn.Parameter(torch.randn(1,1,d)*.02)
        self.context=nn.Sequential(nn.Linear(STAT_DIM,d),nn.LayerNorm(d),nn.GELU(),nn.Linear(d,d))
        self.blocks=nn.ModuleList([RelationalBlock(d,cfg['h'],cfg['dropout'],cfg['relational'],cfg['heterogeneous']) for _ in range(cfg['layers'])])
        self.engage=nn.Sequential(nn.Linear(2*d+1,d),nn.LayerNorm(d),nn.GELU())
        self.sequence=nn.Sequential(nn.Linear(2*d,d),nn.LayerNorm(d),nn.GELU())
        self.fusion=nn.Linear(3*d,3); self.norm=nn.LayerNorm(d); self.drop=nn.Dropout(cfg['dropout'])
    def forward(self,b):
        c=b['campaign']; age=b['age']; valid=b['valid']; B,L=c.shape
        cat=self.cat(b['cats']+self.offsets).flatten(-2)
        num=torch.stack([b['click'],torch.log1p(b['cost']*1e6),torch.log1p(age),torch.log1p(b['gap'])],-1)
        rank=(valid.sum(1,keepdim=True)-torch.arange(L,device=c.device)[None,:]).clamp(0,128)
        x=self.drop(self.adapter(torch.cat([self.camp(c),cat,num],-1))+self.rank(rank))
        context=self.context(b['stats']) if self.cfg['summary'] else torch.zeros(B,x.shape[-1],device=x.device,dtype=x.dtype)
        z=torch.cat([self.cls.expand(B,-1,-1).to(x.dtype),x],1)
        cp=F.pad(c,(1,0)); ap=F.pad(age,(1,0)); vp=F.pad(valid,(1,0),value=True)
        delta=ap[:,:,None]-ap[:,None,:]
        buckets=torch.log2(1+delta.abs()*60).floor().long().clamp(0,15)+16*(delta<0).long()
        repeated=(cp[:,:,None]==cp[:,None,:])&(cp[:,:,None]>0)
        for block in self.blocks: z=block(z,vp,ap,buckets,repeated,context)
        tokens=z[:,1:]; exposure=(tokens*valid[:,:,None]).sum(1)/valid.sum(1,keepdim=True).clamp_min(1)
        clicked=valid&(b['click']>0); engaged=(tokens*clicked[:,:,None]).sum(1)/clicked.sum(1,keepdim=True).clamp_min(1)
        eng=self.engage(torch.cat([exposure,engaged,torch.log1p(clicked.sum(1,keepdim=True).float())],1))
        seq=self.sequence(torch.cat([z[:,0],exposure],1))
        weights=self.fusion(torch.cat([seq,eng,context],1)).float()
        if not self.cfg['engagement']: weights[:,1]=float('-inf')
        if not self.cfg['summary']: weights[:,2]=float('-inf')
        weights=weights.softmax(-1).to(seq.dtype)
        return self.norm((torch.stack([seq,eng,context],1)*weights[:,:,None]).sum(1))
