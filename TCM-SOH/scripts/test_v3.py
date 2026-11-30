import io,torch
from common_v3 import seed_all
from model_v3 import TrainableWeightThreeHead
seed_all(3);B,L=6,8;b={"td":torch.randn(B,L,6),"fd":torch.randn(B,L,5),"gap":torch.rand(B,L,1),"mask":torch.ones(B,L,dtype=torch.bool),"rate":torch.tensor([0,1,0,1,0,1]),"y":torch.rand(B,1),"weight":torch.ones(B,1)}
m=TrainableWeightThreeHead(dropout=0,attn_dropout=0);o=m(b,"both");((o["fusion"]-b["y"])**2).mean().backward();assert m.head_weight_logits.grad is not None and m.head_weight_logits.grad.abs().sum()>0
assert torch.allclose(o["global_gate"].sum(),torch.tensor(1.));assert torch.allclose(o["gate"].sum(1),torch.ones(B))
m.eval();ot=m(b,"td");of=m(b,"fd");assert torch.equal(ot["fusion"],ot["td"]);assert torch.equal(of["fusion"],of["fd"])
assert ot["gate"][:,0].eq(1).all() and of["gate"][:,1].eq(1).all();assert torch.isfinite(o["fusion"]).all()
buf=io.BytesIO();torch.save(m.state_dict(),buf);buf.seek(0);n=TrainableWeightThreeHead(dropout=0,attn_dropout=0);n.load_state_dict(torch.load(buf,weights_only=True));n.eval();assert torch.equal(m(b,"both")["fusion"],n(b,"both")["fusion"])
print({"status":"PASS","tests":7,"global_weight_gradient":m.head_weight_logits.grad.tolist(),"global_weights":o["global_gate"].tolist()})
