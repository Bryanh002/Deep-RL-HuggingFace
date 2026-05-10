import gymnasium as gm
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.callbacks import BaseCallback

"""
env = gm.make("LunarLander-v2")

class EntropyDecayCallback(BaseCallback):

    def __init__(self, total_timesteps, ent_coef_start, ent_coef_end, verbose=0):
        super().__init__(verbose)
        self.total_timesteps = total_timesteps
        self.ent_coef_start = ent_coef_start
        self.ent_coef_end = ent_coef_end
        self.step = (self.ent_coef_start - self.ent_coef_end) / self.total_timesteps

    def _on_step(self) -> bool:
        self.model.ent_coef = max(self.ent_coef_end, self.ent_coef_start - self.step * self.num_timesteps)
        return True

total_timesteps=1500000

callback = EntropyDecayCallback(total_timesteps, ent_coef_start=0.05, ent_coef_end=0.01, verbose=1)

model = PPO(
    'MlpPolicy', 
    env, 
    n_steps=1024,
    batch_size=64,
    n_epochs=4,
    gamma=0.999,
    gae_lambda=0.98,
    ent_coef=0.05,
    verbose=1,
)

model.learn(total_timesteps, callback=callback)
model_name = "Bryan-PPO-LunarLander-v2"
model.save(model_name)
"""

eval_env = Monitor(gm.make("LunarLander-v2"))
model_name = "Bryan-PPO-LunarLander-v2"
model = PPO.load(model_name)

mean_reward, std_reward = evaluate_policy(model, eval_env, n_eval_episodes=100, deterministic=True)
print(f"mean_reward={mean_reward:.2f} +/- {std_reward}")
