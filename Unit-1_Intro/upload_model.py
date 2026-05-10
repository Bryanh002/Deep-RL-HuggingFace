import gymnasium as gm
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.env_util import make_vec_env
from huggingface_sb3 import package_to_hub


model_name = "Bryan-PPO-LunarLander-v2"
model = PPO.load(model_name)

env_id = "LunarLander-v2"
model_architecture = "PPO"
repo_id = "BryanH002/ppo-LunarLander-v2"
commit_message = "Upload PPO Lunar Lander v2 trained agent"

eval_env = DummyVecEnv([lambda: Monitor(gm.make(env_id, render_mode="rgb_array"))])

package_to_hub(
    model=model,
    model_name=model_name,
    model_architecture=model_architecture,
    env_id=env_id,
    eval_env=eval_env,
    repo_id=repo_id,
    commit_message=commit_message
)