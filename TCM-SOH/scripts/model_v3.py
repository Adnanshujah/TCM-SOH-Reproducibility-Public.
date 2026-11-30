from __future__ import annotations
import math,torch
from torch import nn

class MLPHead(nn.Module):
    def __init__(self,d,drop):super().__init__();self.net=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Dropout(drop),nn.Linear(d,1))
    def forward(self,x):return self.net(x)

class TrainableWeightThreeHead(nn.Module):
    def __init__(self,d=16,nhead=2,layers=1,ff_mult=2,dropout=.1,attn_dropout=.1,aux_weight=.3,cross_weight=.3,gate_reg=.01,use_gap=True,weighting="hybrid",beta=.5,beta_trainable=False):
        super().__init__();assert d%nhead==0
        self.d=d;self.aux_weight=aux_weight;self.cross_weight=cross_weight;self.gate_reg=gate_reg;self.use_gap=use_gap;self.weighting=weighting;self.beta=float(beta)
        self.td_s=nn.Linear(6,d);self.td_f=nn.Linear(6,d);self.fd=nn.Linear(5,d);self.gap=nn.Sequential(nn.Linear(1,d),nn.Tanh(),nn.Linear(d,d))
        layer=lambda:nn.TransformerEncoderLayer(d,nhead,d*ff_mult,dropout,batch_first=True,norm_first=True,activation="gelu")
        self.td_enc=nn.TransformerEncoder(layer(),layers,enable_nested_tensor=False);self.fd_enc=nn.TransformerEncoder(layer(),layers,enable_nested_tensor=False)
        self.t_to_f=nn.MultiheadAttention(d,nhead,attn_dropout,batch_first=True);self.f_to_t=nn.MultiheadAttention(d,nhead,attn_dropout,batch_first=True);self.norm_tf=nn.LayerNorm(d);self.norm_ft=nn.LayerNorm(d)
        self.td_head=MLPHead(d,dropout);self.fd_head=MLPHead(d,dropout);self.cross_head=MLPHead(6*d,dropout)
        self.reliability=nn.Sequential(nn.Linear(4*d+1,d),nn.GELU(),nn.Dropout(dropout),nn.Linear(d,3))
        self.head_weight_logits=nn.Parameter(torch.zeros(3))
        if beta_trainable:
            z=math.log(beta/(1-beta));self.beta_logit=nn.Parameter(torch.tensor(z,dtype=torch.float32))
        else:self.register_parameter("beta_logit",None)
    def encode(self,b):
        r=b["rate"][:,None,None];et=torch.where(r==0,self.td_s(b["td"]),self.td_f(b["td"]));ef=self.fd(b["fd"])
        if self.use_gap:pe=self.gap(b["gap"]);et=et+pe;ef=ef+pe
        pad=~b["mask"];return self.td_enc(et,src_key_padding_mask=pad),self.fd_enc(ef,src_key_padding_mask=pad)
    def forward(self,b,input_mode="both",return_attention=False):
        et,ef=self.encode(b);B=et.shape[0];yes=torch.ones(B,1,device=et.device,dtype=torch.bool);no=torch.zeros_like(yes)
        avt,avf={"both":(yes,yes),"td":(yes,no),"fd":(no,yes)}[input_mode];et=et*avt[:,:,None];ef=ef*avf[:,:,None];ht=et[:,-1];hf=ef[:,-1];pad=~b["mask"]
        ctf,atf=self.t_to_f(ht[:,None],ef,ef,key_padding_mask=pad,need_weights=return_attention,average_attn_weights=False);ctf=self.norm_tf(ht+ctf[:,0]);cft,aft=self.f_to_t(hf[:,None],et,et,key_padding_mask=pad,need_weights=return_attention,average_attn_weights=False);cft=self.norm_ft(hf+cft[:,0])
        yt=self.td_head(ht);yf=self.fd_head(hf);yx=self.cross_head(torch.cat([ht,hf,ctf,cft,ht*hf,torch.abs(ht-hf)],1));experts=torch.cat([yt,yf,yx],1)
        residual=self.reliability(torch.cat([ht,hf,ctf,cft,torch.abs(yt-yf)],1));beta=torch.sigmoid(self.beta_logit) if self.beta_logit is not None else torch.as_tensor(self.beta,device=ht.device)
        logits=self.head_weight_logits[None].expand(B,-1)+(0 if self.weighting=="global" else beta*residual);both=avt&avf;available=torch.cat([avt,avf,both],1);pi=torch.softmax(logits.masked_fill(~available,-1e9),1);y=(pi*experts).sum(1,keepdim=True)
        return {"td":yt,"fd":yf,"cross":yx,"fusion":y,"gate":pi,"global_gate":torch.softmax(self.head_weight_logits,0),"beta":beta,"attn_tf":atf,"attn_ft":aft}
    def base_loss(self,o,b,progress=0):
        w=b["weight"];y=b["y"];mse=lambda p:(w*(p-y).square()).sum()/w.sum();lf=mse(o["fusion"]);lt=mse(o["td"]);ld=mse(o["fd"]);lx=mse(o["cross"]);ent=(o["gate"].clamp_min(1e-8)*o["gate"].clamp_min(1e-8).log()).sum(1).mean();return lf+self.aux_weight*(lt+ld)+self.cross_weight*lx+self.gate_reg*(1-progress)*ent,{"fusion":lf,"td":lt,"fd":ld,"cross":lx}
