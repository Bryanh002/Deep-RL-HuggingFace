#!/usr/bin/env bash

python3 -m rl_zoo3.enjoy \
        --algo dqn \
        --env SpaceInvadersNoFrameskip-v4 \
        --no-render \
        --n-timesteps 5000 \
        --folder Unit-3_DQN/logs