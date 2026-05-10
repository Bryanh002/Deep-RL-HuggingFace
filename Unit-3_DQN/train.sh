#!/usr/bin/env bash

echo "Starting DQN Training on Atari"

python3 -m rl_zoo3.train \
        --algo dqn \
        --env SpaceInvadersNoFrameskip-v4 \
        -f Unit-3_DQN/logs \
        -c Unit-3_DQN/dqn.yml \