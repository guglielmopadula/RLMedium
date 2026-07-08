import gymnasium
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack
from scipy.sparse.linalg import svds
from skfem import *
from stable_baselines3 import PPO, DDPG
from skfem.helpers import ddot, dot, grad
from skfem.models.general import divergence, rot
from skfem.models.poisson import laplace, mass, vector_laplace
from skfem.utils import _flatten_dofs
from skfem.visuals.matplotlib import plot
from sparse import COO
from tqdm import trange
from gymnasium import spaces 
import gymnasium as gym
import matplotlib.pyplot as plt
def myassemble():
    mesh = MeshQuad().refined(4)
    mesh=mesh.with_boundaries({
    'left':   lambda x: x[0] < 1e-10,
    'right':  lambda x: x[0] > 1 - 1e-10,
    'bottom': lambda x: x[1] < 1e-10,
    'top':    lambda x: x[1] > 1 - 1e-10,
    })

    element=ElementQuad2()
    basis = Basis(mesh, element)


    def wall(x):
        """return the plane Poiseuille parabolic inlet profile"""
        return 0
    @LinearForm
    def initcond(v, w):

        x, y = w.x  # global coordinates

        f = (1-x)*x*(1-y)*y
        return f * v

    wall_dofs = basis.get_dofs(['right','left','bottom','top'])
    wall_basis = FacetBasis(mesh, element, facets=np.concatenate((mesh.boundaries['bottom'],mesh.boundaries['right'],mesh.boundaries['left'],mesh.boundaries['top']),dtype=np.int32))
    wall_basis=wall_basis.project(wall)

    @BilinearForm
    def sdot(u,v,_):
        return u*v

    beta=[1,1]
    mu=1
    @BilinearForm
    def coefficient(psi,phi,w):
        return mu*dot(grad(psi),grad(phi))+psi*(beta[0]*grad(phi)[0]+beta[1]*grad(phi)[1])#



    A=asm(coefficient,basis)
    M=asm(sdot,basis)
    u_init=solve(M,asm(initcond,basis))

    delta_t=0.01
    diffstab=(mu*delta_t)/(1/(A.shape[0]))
    tmp_matrix=M+delta_t*A
    tmp_matrix= enforce(tmp_matrix,x=wall_basis,D=wall_dofs)[0]
    M= enforce(M, D=wall_dofs)
    M=M.todense()
    tmp_matrix=tmp_matrix.todense()
    matrix=np.linalg.inv(tmp_matrix)@M

    x_pts,y_pts=np.meshgrid(np.array([0.2,0.4,0.6,0.8]),np.array([0.2,0.4,0.6,0.8]))
    x_pts=x_pts.reshape(-1)
    y_pts=y_pts.reshape(-1)

    c_matrix=np.zeros((16,1089))
    wall_dofs=_flatten_dofs(wall_dofs)
    for i in range(16):
        @LinearForm
        def cont_fun(v, w):
            x, y = w.x  # global coordinates
            f= np.exp(-(x-x_pts[i])**2-(y-y_pts[i])**2)
            return f * v
        c_matrix[i]=asm(cont_fun,basis)
    
    for elem in wall_dofs:
        c_matrix[:,elem]=0

    c_matrix=c_matrix.T

    c_matrix=np.linalg.inv(tmp_matrix)@c_matrix
    for i in range(c_matrix.shape[1]):
        c_matrix[:,i]=0.02*c_matrix[:,i]/np.linalg.norm(c_matrix[:,i])

    return u_init,matrix,c_matrix


'''
u_init,matrix,c_matrix=myassemble()

Q=np.eye(1089)
R=1/10*np.eye(16)
A=matrix
B=c_matrix  



tmp=u_init.reshape(1089,1)

contr_vals=np.zeros(50)

for i in trange(50):
    tmp_c=Q
    for j in range(1,50-i):
        tmp_c=A.T@tmp_c@A-(A.T@tmp_c@B)@np.linalg.inv(R+B.T@tmp_c@B)@(B.T@tmp_c@A)+Q
    F=np.linalg.inv(R+B.T@tmp_c@B)@(B.T@tmp_c@A )
    print(np.min(F@tmp))
    print(np.max(F@tmp))
    tmp=(matrix-c_matrix@F)@tmp
    contr_vals[i]=np.linalg.norm(tmp)

np.save("contr_vals_1.npy",contr_vals)

tmp=u_init.reshape(1089,1)

norm_vals=np.zeros(50)

for i in trange(50):
    tmp_c=Q
    tmp=(matrix)@tmp
    norm_vals[i]=np.linalg.norm(tmp)
np.save("norm_vals_1.npy",norm_vals)
'''
norm_vals=np.load("norm_vals_1.npy")
contr_vals=np.load("contr_vals_1.npy")

'''
class AdvDiff(gym.Env):
    def __init__(self):
        #A machine is working normally when working full (machine status 0) and without anomalies (anomaly status 0). At random, there is a big anomaly (status 4). 
        #To revert the anomaly, the machine must go in repair mode(status 1). In this mode, the anomaly will decrease to 1 at every step. In full mode, intermediate anomalies will increase.

        self.observation_space= spaces.Box(low=-np.inf,high=np.inf,shape=(1089,))


        # We have 2 actions, corresponding to "change mode (1)" "or do nothing (0)"
        self.action_space = spaces.Box(low=-0.4,high=0.4,shape=(16,))

    def _get_obs(self):
        return self._current_obs
    
    def reset(self, seed=0, options=None):
        # We need the following line to seed self.np_random
        super().reset(seed=0)
        self._current_obs=u_init
        self.counter=0
        # Choose the agent's location uniformly at random
        self._anomaly_status=0
        self._machine_status=0
        self._time=0
        observation = self._get_obs()
        info = {}

        return observation, info
    
    def step(self, action):

        if self._time<50:
            self._current_obs=self._current_obs.reshape(1089,1)
            action=action.reshape(16,1)
            self._current_obs=matrix@self._current_obs+c_matrix@action
            self._time=self._time+1
        info={}
        reward=-(np.linalg.norm(self._current_obs)**2+1/10*np.linalg.norm(action)**2)
        done=False
        if self._time==50:
            done = True

        return self._current_obs.reshape(-1), reward, False, done , info


env=AdvDiff()
model = DDPG('MlpPolicy', env, verbose=2,learning_rate=0.0005,gamma=1)
print("Ciao")
model.learn(total_timesteps=10000,progress_bar=1)



rl_vals=np.zeros(50)
obs, info = env.reset()
for i in range(50):
    action, _states = model.predict(obs,deterministic=True)
    obs, rewards, _ ,dones, info = env.step(action)
    rl_vals[i]=np.linalg.norm(obs)

np.save("rl_vals_1.npy",rl_vals)
'''
rl_vals=np.load("rl_vals_1.npy")
print(np.sum(rl_vals))
print(np.sum(norm_vals))
print(np.sum(contr_vals))
plt.plot(np.arange(len(rl_vals)),rl_vals,label="DDPG")
plt.plot(np.arange(len(norm_vals)),contr_vals,label="LQR")
plt.plot(np.arange(len(norm_vals)),norm_vals,label="Unconstrained")
plt.legend()
plt.savefig("ddpg_vs_lqr_uncontrolled.png", dpi=150)

plt.legend()
plt.show()