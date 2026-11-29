# Changes to the original Brain Network Transformer

This folder is the source of [Wayfear/BrainNetworkTransformer](https://github.com/Wayfear/BrainNetworkTransformer) (MIT licence, Kan et al., NeurIPS 2022) with the changes below. The original `readme.md` and `LICENSE` are kept unchanged.

## 1. Prior-biased attention (task 2, Huseyin)

| File | Change |
|---|---|
| `source/models/BNT/bnt_prior.py` | **new.** `PriorBNT` inherits from BNT and only changes `forward()`. Each attention layer gets an additive mask `λ[layer, head] · FC(i, j) + μ[layer, head] · [same network(i, j)]`. λ and μ start at 0 (= plain BNT). `use_lambda` / `use_mu` switch each term on or off. |
| `source/models/__init__.py` | registers `PriorBNT` |
| `source/conf/model/bnt_prior.yaml` | **new.** Same architecture as `bnt.yaml`, plus `use_lambda`, `use_mu`, `use_pair` and `community_path` (network id per region, `folds/community_200.npy`) |
| `source/conf/optimizer/adam_prior.yaml` | **new.** Same as `adam.yaml`, plus `prior_lr_scale: 100` |
| `source/components/optimizer.py` | parameters named `prior_*` go into their own group, with no weight decay and an `lr_scale` |
| `source/components/lr_scheduler.py` | the scheduler respects each group's `lr_scale`, so λ and μ train at 100× the learning rate |

The same changes as a patch: [`../task2_prior_biased_attention/bnt_changes.diff`](../task2_prior_biased_attention/bnt_changes.diff).

## 2. Bug fix in the baseline (Huseyin)

| File | Change |
|---|---|
| `source/models/brainnetcnn.py` | `F.dropout(..., training=self.training)`. The original applied dropout at test time too. |

## 3. PyTorch 2.x compatibility (tasks 4–6, Polad, 2026-11-15)

BNT was written for PyTorch 1.x. On PyTorch 2.1 there were three silent problems:

| Where | Problem | Fix |
|---|---|---|
| `source/models/BNT/components/transformer_encoder.py` | PyTorch 2.x passes `is_causal` to `_sa_block` | accept the argument (BNT never uses a causal mask) |
| same file | PyTorch 2.1 inserted a `bias` argument before `device`, so BNT's positional call built the attention layers **without biases** | pass the arguments by name |
| `tasks4-6_pipeline/code/runner.py` | under `torch.no_grad()` PyTorch 2.x uses a fused attention kernel that returns **NaN** with PriorBNT's 3-D attention mask | the final test prediction runs with grad on (eval mode, standard path), as in BNT's own evaluation loop |

**Check:** `#model params` in the log must be **3,980,890** for BNT and **3,980,906** for BNT + λ + μ (16 extra = 2 layers × 4 heads × 2 terms). If you see 3,976,042, the biases are missing.

## Paths to change before running

- `source/conf/dataset/ABIDE.yaml` → `path:` points to our copy of `abide.npy`.
- `source/conf/model/bnt_prior.yaml` → `community_path:` points to our copy of `community_200.npy`. The task 4–6 runner overrides it with `folds/community_200.npy`.
