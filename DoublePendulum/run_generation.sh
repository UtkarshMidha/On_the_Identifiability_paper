#!/bin/bash
opt="--len-episode 80 --dt 0.025 --noise-std 1e-2 --outdir ./"
range="--range-init -1.57 1.57 --range-G 5.0 15.0 --range-m-ratio 0.5 1.5"

python generate.py ${opt} --name train --n-samples 20000 --seed 1234 ${range}
python generate.py ${opt} --name valid --n-samples 5000 --seed 1235 ${range}
python generate.py ${opt} --name test --n-samples 5000 --seed 1236 ${range}