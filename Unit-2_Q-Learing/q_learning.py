from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.repocard import metadata_eval_result, metadata_save
from pathlib import Path
from tqdm import tqdm
from collections import deque

import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import datetime
import json
import pickle
import random
import imageio
import os

class Q_Learning:

    def __init__(
            self, 
            env, 
            train_episodes=10000, 
            eval_episodes=100, 
            max_epsilon=1.0, 
            min_epsilon=0.05,
            seed=None,
            alpha=0.7,
            gamma=0.95,
            n=1,
            max_steps=99,
            linear_epsilon=False):

        #Episodes  
        self.train_episodes = train_episodes
        self.eval_episodes = eval_episodes
        print("========== Episode Lengths ==========")
        print(f"Set training episodes to: {self.train_episodes}")
        print(f"Set eval episodes to: {self.eval_episodes}")
        print("=====================================\n")

        #HyperParamaters
        
        #Epsilon
        self.epsilon = max_epsilon
        self.min_epsilon = min_epsilon
        self.linear_decrease = linear_epsilon
        self.k = 2.0/self.train_episodes #decay constant
        self.determine_epsilon_step()
        print("===== Epsilon Paramaters =====")
        print(f"Linear Decay: {self.linear_decrease}")
        print(f"Max Epsilon: {self.epsilon}")
        print(f"Min Epsilon: {self.min_epsilon}")
        print(f"Decay Constant: {self.k:.9f}")
        print("==============================\n")
        
        #Bellman Related Constants
        self.alpha = alpha
        self.gamma = gamma
        self.n = n

        #Episode Related 
        self.seed = seed
        self.max_steps = max_steps

        print("===== Hyperparameters =====")
        print(f"Alpha (Learning Rate): {self.alpha}")
        print(f"Gamma (Discount Factor): {self.gamma}")
        print(f"{self.n}-step TD")
        print(f"Max Steps: {self.max_steps}")
        print("===========================\n")

        #Store Environment
        self.env = env
        print("===== Environment Info =====")
        print(f"Action Space:      {self.env.action_space}")
        print(f"Observation Space: {self.env.observation_space}")
        print(f"Metadata:          {self.env.metadata}")
        print("============================\n")

        #Intialize q_table
        state_space = env.observation_space.n
        action_space = env.action_space.n
        self.q_table = np.zeros((state_space, action_space))

    def plot_q_table(self):
        rows = self.env.unwrapped.nrow
        cols = self.env.unwrapped.ncol
        #Get the max Q-value for each state to see "state value"
        state_values = np.max(self.q_table, axis=1).reshape(rows, cols)

        plt.figure(figsize=(8,6))
        sns.heatmap(state_values, annot=True, fmt=".2f", cmap="YlGnBu")
        plt.title("Q-Table State Value (Max Action per Tile)")
        plt.show()

    def determine_epsilon_step(self):
        
        #If linear decrease is set then do a simple constant decrease calculation
        if self.linear_decrease:
            self.epsilon_step = (
                (self.epsilon - self.min_epsilon) / self.epsilon_steps
            )
        #Else we create a array x filled with as many points as there are episodes
        #This is used to fit an exponential decay function
        else:
            x = np.linspace(0, self.train_episodes, self.train_episodes)
            self.y = self.min_epsilon + (self.epsilon - self.min_epsilon)*np.exp(-self.k * x)

    def update_epsilon(self, episode=0):
        
        #Self Explanatory
        if self.linear_decrease:
            self.epsilon -= self.epsilon_step
        else:
            self.epsilon = self.y[episode]

    def greedy_policy(self, state):

        #used by target policy
        return np.argmax(self.q_table[state])

    def epsilon_greedy_policy(self, state):

        #used by behavioural policy
        if np.random.random() < self.epsilon:
            action = self.env.action_space.sample()
        else:
            action = np.argmax(self.q_table[state])

        return action
    
    def train(self):

        if self.n == 1:
            self._train_1_step()
        elif self.n > 1:
            self._train_n_step()
        else:
            print("INVALID N PROVIDED")

    def _train_1_step(self):

        #One Step TD
        for i in tqdm(range(self.train_episodes)):

            #Reset the environment
            state, info = self.env.reset()
            step = 0
            terminated = False
            truncated = False

            #Update Epsilon
            if self.linear_decrease:
                self.update_epsilon()
            else:
                self.update_epsilon(i)
            
            #Run the Episode
            for step in range(self.max_steps):
                
                #Take action according to epsilon greedy policy (Our Behavioural Policy)
                action = self.epsilon_greedy_policy(state)

                #Take action and get required info
                obs, reward, terminated, truncated, info = self.env.step(action)

                #Set action value's for updating
                current_q = self.q_table[state, action]

                if terminated or truncated:
                    next_q = 0
                else:
                    #Update Q value according to argmax policy (Target Policy, this is off-policy algo)
                    argmax_action = self.greedy_policy(obs)
                    next_q = self.q_table[obs, argmax_action]

                #Update Q Value
                self.q_table[state, action] = current_q + self.alpha*(reward + (self.gamma*(next_q)) - current_q)

                #Check if episode has ended
                if terminated or truncated:
                    break

                #For next step set the current state to the next state
                state = obs
        
        #self.plot_q_table()

    def _train_n_step(self):

        for i in tqdm(range(self.train_episodes)):

            #Reset the environment and related variables
            state, info = self.env.reset()
            step = 0
            terminated = False
            truncated = False

            #N-step TD variables
            update_step = 0

            #holds [state, action, reward] for each item
            que = deque(maxlen=self.n)

            #Update Epsilon
            if self.linear_decrease:
                self.update_epsilon()
            else:
                self.update_epsilon(i)
            
            for step in range(self.max_steps):

                #Set a target that is reset each step    
                target = 0

                #Take action according to epsilon greedy policy
                current_action = self.epsilon_greedy_policy(state)

                #Take action and get required info
                obs, reward, terminated, truncated, info = self.env.step(current_action)
                
                #Save list of state's, action's and reward's
                sar = [state, current_action, reward]

                #Append SAR
                que.append(sar)

                #if the que is full then we have required info for n-step TD
                if len(que) == self.n and not (terminated or truncated):

                    #Set the state that is being updated
                    update_state, update_action, _ = que[0] 

                    #Calculate target using n rewards
                    for index, (s, a, r) in enumerate(que):
                        target += np.power(self.gamma, index) * r

                    old_q = self.q_table[update_state, update_action]

                    max_action = self.greedy_policy(obs)
                    next_q = self.q_table[obs, max_action]

                    #Update Rule
                    self.q_table[update_state, update_action] = (
                        old_q + self.alpha*(target + (np.power(self.gamma, self.n)*(next_q)) - old_q)
                    )

                #Check if episode has ended
                if terminated or truncated:
                    
                    #Here we deal with any remaining SAR pairs and update their corresponding q values
                    #which don't use any boostrapping in the update rule, this is because since the exist
                    #with the end state having reached, we know the actual return, and we use this value instead
                    #the return being the discounted sum of rewards!
                    while len(que) > 0:

                        target = 0

                        update_state, update_action, _ = que[0]

                        for index,(_, _, r) in enumerate(que):
                            target += np.power(self.gamma, index) * r

                        old_q = self.q_table[update_state, update_action]

                        self.q_table[update_state, update_action] = (
                            old_q + self.alpha*(target - old_q)
                        )

                        que.popleft()

                    break

                state = obs
        
        #self.plot_q_table()

    def evaluate_agent(self):
        
        episode_rewards = []

        for episode in tqdm(range(self.eval_episodes)):
            if self.seed:
                state, info = self.env.reset(seed=self.seed[episode])
            else:
                state, info = self.env.reset()

            step = 0
            truncated = False
            terminated = False
            total_rewards_ep = 0

            for step in range(self.max_steps):

                action = self.greedy_policy(state)

                obs, reward, terminated, truncated, info = self.env.step(action)

                total_rewards_ep += reward

                if terminated or truncated:
                    break

                state = obs
            
            episode_rewards.append(total_rewards_ep)
                    
        
        mean_reward = np.mean(episode_rewards)
        std_reward = np.std(episode_rewards)

        return mean_reward, std_reward
    
    def record_video(self, out_directory, fps=1):
        """
        Generate a replay video of the agent
        :param env
        :param Qtable: Qtable of our agent
        :param out_directory
        :param fps: how many frame per seconds (with taxi-v3 and frozenlake-v1 we use 1)
        """
        images = []
        terminated = False
        truncated = False
        state, info = self.env.reset(seed=random.randint(0, 500))
        img = self.env.render()
        images.append(img)
        while not terminated or truncated:
            # Take the action (index) that have the maximum expected future reward given that state
            action = np.argmax(self.q_table[state][:])
            state, reward, terminated, truncated, info = self.env.step(
                action
            )  # We directly put next_state = state for recording logic
            img = self.env.render()
            images.append(img)
        imageio.mimsave(out_directory, [np.array(img) for i, img in enumerate(images)], fps=fps)

    def push_to_hub(self, repo_id, video_fps=1, local_repo_path="hub"):
        """
        Evaluate, Generate a video and Upload a model to Hugging Face Hub.
        This method does the complete pipeline:
        - It evaluates the model
        - It generates the model card
        - It generates a replay video of the agent
        - It pushes everything to the Hub

        :param repo_id: repo_id: id of the model repository from the Hugging Face Hub
        :param env
        :param video_fps: how many frame per seconds to record our video replay
        (with taxi-v3 and frozenlake-v1 we use 1)
        :param local_repo_path: where the local repository is
        """
        _, repo_name = repo_id.split("/")

        model = {
            "env_id": self.env.spec.id,
            "max_steps": self.max_steps,
            "n_training_episodes": self.train_episodes,
            "n_eval_episodes": self.eval_episodes,
            "eval_seed": self.seed,
            "learning_rate": self.alpha,
            "gamma": self.gamma,
            "max_epsilon": self.epsilon,
            "min_epsilon": self.min_epsilon,
            "decay_rate": self.k,
            "qtable": self.q_table
        }

        eval_env = self.env
        api = HfApi()

        # Step 1: Create the repo
        repo_url = api.create_repo(
            repo_id=repo_id,
            exist_ok=True,
        )

        # Step 2: Download files
        repo_local_path = Path(snapshot_download(repo_id=repo_id))

        # Step 3: Save the model
        if self.env.spec.kwargs.get("map_name"):
            self.map_name = self.env.spec.kwargs.get("map_name")
            if self.env.spec.kwargs.get("is_slippery", "") == False:
                model["slippery"] = False

        # Pickle the model
        with open((repo_local_path) / "q-learning.pkl", "wb") as f:
            pickle.dump(model, f)

        # Step 4: Evaluate the model and build JSON with evaluation metrics
        mean_reward, std_reward = self.evaluate_agent()

        evaluate_data = {
            "env_id": model["env_id"],
            "mean_reward": mean_reward,
            "n_eval_episodes": model["n_eval_episodes"],
            "eval_datetime": datetime.datetime.now().isoformat(),
        }

        # Write a JSON file called "results.json" that will contain the
        # evaluation results
        with open(repo_local_path / "results.json", "w") as outfile:
            json.dump(evaluate_data, outfile)

        # Step 5: Create the model card
        env_name = model["env_id"]
        if self.env.spec.kwargs.get("map_name"):
            env_name += "-" + self.env.spec.kwargs.get("map_name")

        if self.env.spec.kwargs.get("is_slippery", "") == False:
            env_name += "-" + "no_slippery"

        metadata = {}
        metadata["tags"] = [env_name, "q-learning", "reinforcement-learning", "custom-implementation"]

        # Add metrics
        eval = metadata_eval_result(
            model_pretty_name=repo_name,
            task_pretty_name="reinforcement-learning",
            task_id="reinforcement-learning",
            metrics_pretty_name="mean_reward",
            metrics_id="mean_reward",
            metrics_value=f"{mean_reward:.2f} +/- {std_reward:.2f}",
            dataset_pretty_name=env_name,
            dataset_id=env_name,
        )

        # Merges both dictionaries
        metadata = {**metadata, **eval}

        model_card = f"""
        # **Q-Learning** Agent playing1 **{model["env_id"]}**
        This is a trained model of a **Q-Learning** agent playing **{model["env_id"]}** .

        ## Usage

        model = load_from_hub(repo_id="{repo_id}", filename="q-learning.pkl")

        # Don't forget to check if you need to add additional attributes (is_slippery=False etc)
        env = gym.make(model["env_id"])
        """

        self.evaluate_agent()

        readme_path = repo_local_path / "README.md"
        readme = ""
        print(readme_path.exists())
        if readme_path.exists():
            with readme_path.open("r", encoding="utf8") as f:
                readme = f.read()
        else:
            readme = model_card

        with readme_path.open("w", encoding="utf-8") as f:
            f.write(readme)

        # Save our metrics to Readme metadata
        metadata_save(readme_path, metadata)

        # Step 6: Record a video
        video_path = repo_local_path / "replay.mp4"
        self.record_video(video_path, video_fps)

        # Step 7. Push everything to the Hub
        api.upload_folder(
            repo_id=repo_id,
            folder_path=repo_local_path,
            path_in_repo=".",
        )

        print("Your model is pushed to the Hub. You can view your model here: ", repo_url)