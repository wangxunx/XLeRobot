#!/usr/bin/env bash
# openpi policy server env on the robot PC (W=~/project/xle_openpi; needs setup_env.sh and the patch there).
# Same pins as the training workstation (setup_env.sh); also copy cache/big_vision/paligemma_tokenizer.model
# from a machine that has it (the anonymous GCS download is refused).
set -euxo pipefail
W=${W:-$HOME/project/xle_openpi}
cd $W
command -v uv || [ -x $HOME/.local/bin/uv ] || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=$HOME/.local/bin:$PATH
[ -d openpi ] || git clone https://github.com/Physical-Intelligence/openpi.git openpi
git -C openpi checkout -q 215abfb217dbac7d5f1273282331b9b1866c0479
git -C openpi apply --check $W/openpi_215abfb_xlerobot.patch && git -C openpi apply $W/openpi_215abfb_xlerobot.patch || echo "patch already applied?"
W=$W bash $W/setup_env.sh
$W/venv/bin/python -c "import torch; x=torch.randn(512,512,device='cuda'); print('GPU OK', torch.cuda.get_device_name(0), float((x@x).sum()))"
echo BOOTSTRAP_DONE
