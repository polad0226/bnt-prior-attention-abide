# Changes to the original Brain Network Transformer

This folder is the source of [Wayfear/BrainNetworkTransformer](https://github.com/Wayfear/BrainNetworkTransformer) (MIT licence, Kan et al., NeurIPS 2022) with the changes below. The original `readme.md` is unchanged; the original MIT copyright notice is kept in the repository's root `LICENSE`.

## 1. Prior-biased attention

| File | Change |
|---|---|
| `source/models/BNT/bnt_prior.py` | **New.** `PriorBNT` inherits from BNT and only changes `forward()`. Each attention layer gets an additive mask `λ[layer, head] · FC(i, j) + μ[layer, head] · [same network(i, j)]`. λ and μ start at 0 (plain BNT). `use_lambda` and `use_mu` switch each term on or off. |
| `source/models/__init__.py` | Registers `PriorBNT`. |
| `source/conf/model/bnt_prior.yaml` | **New.** Same architecture as `bnt.yaml`, plus `use_lambda`, `use_mu`, `use_pair` and `community_path` (network id per region, `folds/community_200.npy`). |
| `source/conf/optimizer/adam_prior.yaml` | **New.** Same as `adam.yaml`, plus `prior_lr_scale: 100`. |
| `source/components/optimizer.py` | Parameters named `prior_*` go into their own group, with no weight decay and an `lr_scale`. |
| `source/components/lr_scheduler.py` | The scheduler respects each group's `lr_scale`, so λ and μ train at 100× the learning rate. |

The same changes as one patch: [`../docs/prior_attention.diff`](../docs/prior_attention.diff).

## 2. Bug fix in a baseline

| File | Change |
|---|---|
| `source/models/brainnetcnn.py` | `F.dropout(..., training=self.training)`. The original applied dropout at test time as well. |

## 3. PyTorch 2.x compatibility

BNT was written for PyTorch 1.x. On PyTorch 2.1 there are three silent problems:

| Where | Problem | Fix |
|---|---|---|
| `source/models/BNT/components/transformer_encoder.py` | PyTorch 2.x passes `is_causal` to `_sa_block`. | Accept the argument (BNT never uses a causal mask). |
| same file | PyTorch 2.1 inserted a `bias` argument before `device`, so BNT's positional call built the attention layers **without biases**. | Pass the arguments by name. |
| `../code/runner.py` | Under `torch.no_grad()`, PyTorch 2.x uses a fused attention kernel that returns **NaN** with PriorBNT's 3-D attention mask. | The final test prediction runs with gradients enabled (eval mode, standard path), as in BNT's own evaluation loop. |

**Check:** `#model params` in the log should be **3,980,890** for BNT and **3,980,906** for BNT + λ + μ (16 extra = 2 layers × 4 heads × 2 terms). A count of 3,976,042 means the attention biases are missing.

## Paths

`source/conf/dataset/ABIDE.yaml` (`path:`) and `source/conf/model/bnt_prior.yaml` (`community_path:`) point to `../data/abide.npy` and `../folds/community_200.npy`, relative to this folder, which is where BNT's own entry point (`python -m source ...`) runs. The scripts in `../code/` pass both paths explicitly.
