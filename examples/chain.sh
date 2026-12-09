#!/bin/sh
# The same chain with plain gq run calls. -q prints only the job id.
set -e
T=$(gq run -q python train.py --epochs 50)
E=$(gq run -q --after "$T" --expect metrics.json python eval.py --ckpt model.pt)
gq run --after "$E" --cores 1 python summary.py metrics.json
