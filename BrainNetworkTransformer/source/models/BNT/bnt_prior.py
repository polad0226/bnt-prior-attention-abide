"""Prior-biased BNT: attention score + lambda*FC(i,j) + mu*[same network(i,j)] (+ optional 8x8 network-pair bias).
Inherits everything from BNT; only forward() changes. With lambda = mu = 0 it equals the original BNT.
Prior parameters are named prior_* so the optimizer can give them their own learning rate."""
import numpy as np
import torch
import torch.nn as nn
from omegaconf import DictConfig
from .bnt import BrainNetworkTransformer


class PriorBNT(BrainNetworkTransformer):

    def __init__(self, config: DictConfig):
        super().__init__(config)
        m = config.model
        self.use_lambda = bool(m.get("use_lambda", True))
        self.use_mu = bool(m.get("use_mu", True))
        self.use_pair = bool(m.get("use_pair", False))
        self.n_heads = 4                                   # nhead=4 in bnt.py
        n_layers = len(self.attention_list)

        comm = torch.from_numpy(np.load(m.community_path).astype(np.int64))   # (200,) network id per region
        self.register_buffer("comm", comm)
        self.register_buffer("same_net", (comm[:, None] == comm[None, :]).float())

        # one value per layer and head, starting at 0 -> the model starts as plain BNT
        self.prior_lam = nn.Parameter(torch.zeros(n_layers, self.n_heads))
        self.prior_mu = nn.Parameter(torch.zeros(n_layers, self.n_heads))
        if self.use_pair:
            k = int(comm.max().item()) + 1
            self.prior_pair = nn.Parameter(torch.zeros(n_layers, self.n_heads, k, k))

    def attention_bias(self, fc: torch.Tensor, layer: int):
        """Additive attention mask, shape (batch * heads, N, N), batch-major; None if all priors are off."""
        if not (self.use_lambda or self.use_mu or self.use_pair):
            return None
        b, n, _ = fc.shape
        h = self.n_heads
        bias = fc.new_zeros(b, h, n, n)
        if self.use_lambda:
            bias = bias + self.prior_lam[layer].view(1, h, 1, 1) * fc.unsqueeze(1)
        if self.use_mu:
            bias = bias + self.prior_mu[layer].view(1, h, 1, 1) * self.same_net.view(1, 1, n, n)
        if self.use_pair:
            p = 0.5 * (self.prior_pair[layer] + self.prior_pair[layer].transpose(-1, -2))
            bias = bias + p[:, self.comm][:, :, self.comm].unsqueeze(0)
        return bias.reshape(b * h, n, n)

    def forward(self, time_seires: torch.Tensor, node_feature: torch.Tensor):
        bz = node_feature.shape[0]
        fc = node_feature                    # input connectivity (already mixup-mixed during training)
        x = node_feature
        if self.pos_encoding == "identity":
            pos_emb = self.node_identity.expand(bz, *self.node_identity.shape)
            x = torch.cat([x, pos_emb], dim=-1)
        for layer, atten in enumerate(self.attention_list):
            x = atten.transformer(x, src_mask=self.attention_bias(fc, layer))
            if atten.pooling:
                x, _ = atten.dec(x)
        x = self.dim_reduction(x)
        return self.fc(x.reshape((bz, -1)))

    def prior_values(self):
        """Learned lambda and mu (layers x heads), for the analysis in task 6."""
        return {"lambda": self.prior_lam.detach().cpu().numpy(), "mu": self.prior_mu.detach().cpu().numpy()}
