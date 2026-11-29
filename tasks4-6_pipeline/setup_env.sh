#!/bin/bash
# One-time setup: Python 3.9 environment for tasks 4-6 in /data/users4/pyunisov1/abide/env
# (Huseyin's packages live in his private ~/.local, so we need our own copy.)
#   bash setup_env.sh          ~10 min, downloads ~2.5 GB (PyTorch with CUDA 11.8)
#   bash setup_env.sh --force  delete and rebuild the environment
set -euo pipefail

ABIDE=/data/users4/pyunisov1/abide
ENV=$ABIDE/env
PYBASE=/sysapps/ubuntu-applications/miniconda/25.5.1/miniconda3/bin/python3.9   # same Python as Huseyin (3.9)

if [ "${1:-}" = "--force" ]; then rm -rf "$ENV"; fi
if [ -x "$ENV/bin/python" ]; then
    echo "environment already exists: $ENV  (bash setup_env.sh --force to rebuild)"
else
    "$PYBASE" -m venv "$ENV"
    "$ENV/bin/pip" install --no-cache-dir --upgrade pip
    "$ENV/bin/pip" install --no-cache-dir torch==2.1.2 --index-url https://download.pytorch.org/whl/cu118
    "$ENV/bin/pip" install --no-cache-dir numpy==1.26.4 scipy==1.13.1 scikit-learn==1.5.2 pandas==2.2.3 \
        matplotlib==3.9.2 hydra-core==1.3.2 omegaconf==2.3.0
fi

# import check only (no GPU on the login node is fine: cuda=False here, True inside the jobs)
"$ENV/bin/python" -c "import torch, hydra, omegaconf, sklearn, scipy, pandas, matplotlib; \
print('torch', torch.__version__, '| cuda build', torch.version.cuda, '| hydra', hydra.__version__, \
'| sklearn', sklearn.__version__, '| pandas', pandas.__version__)"
echo "OK. Next: bash run_test.sh"
