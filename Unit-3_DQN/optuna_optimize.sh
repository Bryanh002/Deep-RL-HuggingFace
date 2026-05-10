#!/usr/bin/env bash

echo "Starting Optuna Optimization on Atari"

python3 -m rl_zoo3.train \
        --algo dqn \
        --env SpaceInvadersNoFrameskip-v4 \
        -n 500000 \
        -optimize \
        --n-trials 10 \
        --sampler tpe \
        --pruner median