import gymnasium
import numpy as np
from stable_baselines3 import PPO, DDPG
from tqdm import trange
from gymnasium import spaces 
import gymnasium as gym
from torch import nn
import matplotlib.pyplot as plt


x=np.random.rand(100)
y=2*x+1
y=y+0.1*np.random.rand(100)

plt.scatter(x,y)
plt.show()


class AdvDiff(gym.Env):
    def __init__(self):
        self.observation_space= spaces.Box(low=0,high=1,shape=(1,))


        self.action_space = spaces.Box(low=1,high=3,shape=(1,))

    def _get_obs(self):
        return self._current_obs
    
    def reset(self, seed=0, options=None):
        # We need the following line to seed self.np_random
        super().reset(seed=0)
        self.counter=0
        # Choose the agent's location uniformly at random
        self._anomaly_status=0
        self._machine_status=0
        self._time=0
        self._current_obs=x[0]
        observation = self._get_obs()
        info = {}

        return np.array([observation]), info
    
    def step(self, action):
        self._current_obs=x[self._time]
        reward=-(y[self._time]-action)**2
        self._time=self._time+1

        info={}
        done=False
        if self._time==100:
            done = True
            self._current_obs=-1
        else:
            self._current_obs=x[self._time]

        return np.array([self._current_obs]), reward, False, done , info


env=AdvDiff()
model = PPO('MlpPolicy', env, verbose=2,learning_rate=0.005,gamma=1,policy_kwargs=dict(net_arch=dict(pi=[1, 1], vf=[1, 1]),activation_fn=nn.Identity))
print(model.policy)
print("Ciao")
model.learn(total_timesteps=250000,progress_bar=1)

rl_vals=np.zeros(100)
obs, info = env.reset()
for i in range(100):
    action, _states = model.predict(obs,deterministic=True)
    obs, rewards, _ ,dones, info = env.step(action)
    rl_vals[i]=action

plt.scatter(x,y)
plt.plot(x,rl_vals)
plt.show()
