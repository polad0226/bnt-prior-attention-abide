"""Unit tests for PriorBNT. Run from the BrainNetworkTransformer folder:
    cd BrainNetworkTransformer && PYTHONPATH=$PWD python ../code/test_prior.py
"""
import os
import numpy as np, torch
from omegaconf import OmegaConf
from source.models.BNT.bnt import BrainNetworkTransformer
from source.models.BNT.bnt_prior import PriorBNT
from source.components import optimizer_factory

def make_cfg(path):
    return OmegaConf.create({"dataset": {"node_sz": 200, "node_feature_sz": 200, "timeseries_sz": 100},
                             "model": OmegaConf.load(path)})

torch.manual_seed(0)
bnt = BrainNetworkTransformer(make_cfg("source/conf/model/bnt.yaml")).eval()
pri = PriorBNT(make_cfg("source/conf/model/bnt_prior.yaml")).eval()
missing, _ = pri.load_state_dict(bnt.state_dict(), strict=False)
print("only new parts missing:", sorted(missing))

x = torch.from_numpy(np.load(os.environ.get("ABIDE_DATA", "../data/abide.npy"), allow_pickle=True).item()["corr"][:4]).float()
ts = torch.zeros(4, 200, 100)
with torch.no_grad():
    out_bnt, out_pri = bnt(ts, x), pri(ts, x)
print(f"A. lambda=mu=0 vs BNT: max |difference| = {(out_bnt - out_pri).abs().max():.2e}  (should be 0)")
with torch.no_grad():
    pri.prior_lam.fill_(0.5); pri.prior_mu.fill_(0.5); out_on = pri(ts, x)
print(f"B. with lambda=mu=0.5: max |output change| = {(out_on - out_pri).abs().max():.2e}  (> 0)")
with torch.no_grad():
    pri.prior_lam.zero_(); pri.prior_mu.zero_()
pri(ts, x).sum().backward()
print(f"C. gradient at 0: |grad lambda| = {pri.prior_lam.grad.abs().sum():.2e}, |grad mu| = {pri.prior_mu.grad.abs().sum():.2e}  (> 0)")
with torch.no_grad():
    pri.prior_lam[0] = torch.tensor([1., 2., 3., 4.]); pri.prior_mu.zero_()
    m = pri.attention_bias(x, 0)
    ok = all(torch.allclose(m[b * 4 + h], (h + 1) * x[b]) for b in range(4) for h in range(4))
print("D. mask row b*heads+h == lambda[h] * FC[b]:", ok)
n_bnt = sum(p.numel() for p in bnt.parameters()); n_pri = sum(p.numel() for p in pri.parameters())
print(f"E. parameters: BNT {n_bnt:,} | PriorBNT {n_pri:,} | added {n_pri - n_bnt}")

opt_cfg = OmegaConf.load("source/conf/optimizer/adam_prior.yaml")[0]
opt = optimizer_factory(pri, opt_cfg)
for g in opt.param_groups:                     # what the scheduler does each step, at base_lr = 1e-4
    g["lr"] = 1e-4 * g.get("lr_scale", 1.0)
print("F. optimizer groups:", [(len(g["params"]), g["weight_decay"], g.get("lr_scale", 1.0), g["lr"]) for g in opt.param_groups],
      "(expect 2 groups: BNT weights wd 1e-4 lr 1e-4; 2 prior tensors wd 0 lr 1e-2)")
opt_b = optimizer_factory(bnt, OmegaConf.load("source/conf/optimizer/adam.yaml")[0])
print("   original BNT with adam.yaml:", [(len(g["params"]), g["weight_decay"], g.get("lr_scale", 1.0)) for g in opt_b.param_groups],
      "(expect 1 group, wd 1e-4, scale 1)")
