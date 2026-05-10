#!/usr/bin/env bash

python3 -m rl_zoo3.push_to_hub \
        --algo dqn \
        --env SpaceInvadersNoFrameskip-v4 \
        --repo-name dqn-SpaceInvadersNoFrameskip-v4 \
        -orga BryanH002 \
        -f Unit-3_DQN/logs