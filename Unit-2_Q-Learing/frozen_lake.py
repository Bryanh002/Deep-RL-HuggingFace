import gymnasium as gym
from q_learning import Q_Learning

env = gym.make(
    'FrozenLake-v1', 
    desc=None, 
    map_name="4x4", 
    max_episode_steps=99,
    is_slippery=False, 
    render_mode="rgb_array",
    reward_schedule=(1, 0, 0),
)

q_learn = Q_Learning(env=env, train_episodes=50000, max_steps=99, n=1, alpha=0.5, gamma=0.9)

q_learn.train()

q_learn.push_to_hub(repo_id="BryanH002/FrozenLake-v1")


