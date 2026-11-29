# Task 2: prior-biased attention, the change to BNT (Huseyin)

**Idea:** BNT learns all 200 × 200 attention weights from scratch. We add two hints to every attention score:

```
score(i, j)  +  λ[layer, head] · FC(i, j)  +  μ[layer, head] · [i and j in the same network]
```

- `FC(i, j)`: this person's correlation between regions i and j.
- `[same network]`: 1 if both regions belong to the same functional network (from [`../folds/community_200.npy`](../folds/community_200.npy)), else 0.
- λ and μ start at 0, so the model starts as plain BNT. There is one value per layer and head (2 × 4 each), so 16 new numbers in total. They train at 100× the base learning rate, with no weight decay.

## Where the code is
- The model: [`../BrainNetworkTransformer/source/models/BNT/bnt_prior.py`](../BrainNetworkTransformer/source/models/BNT/bnt_prior.py) (`PriorBNT`)
- All changes to BNT as one patch: `bnt_changes.diff` (apply it to a fresh BNT clone, or use our [`../BrainNetworkTransformer`](../BrainNetworkTransformer) directly). The changes are listed in [`../BrainNetworkTransformer/CHANGES.md`](../BrainNetworkTransformer/CHANGES.md).
- Switches (in `conf/model/bnt_prior.yaml` or on the command line): `model.use_lambda=true|false`, `model.use_mu=true|false`. The four variants used later are bnt, lam (λ only), mu (μ only) and both.

## Tests
`test_prior.py` (run from the `BrainNetworkTransformer` folder with `PYTHONPATH=$PWD`) checks:
- **A.** λ = μ = 0 gives exactly BNT's output.
- **B.** λ = μ = 0.5 changes the output.
- **C.** The gradient at 0 is non-zero, so λ and μ can actually learn.
- **D.** The mask row order (batch × heads) matches PyTorch's layout.
- **E.** The parameter count: 16 added.
- It also checks that the prior parameters get the 100× learning rate.

`slurm/run_prior_smoke.sh` is a 20-epoch run of `PriorBNT` through BNT's own entry point. Its log is in `logs/prior-smoke-4864312.out`.

## Key result
The term switches work, λ = μ = 0 reproduces BNT, and both terms receive gradients. The effect on accuracy is tested in tasks 3–6.
