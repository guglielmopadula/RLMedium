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


    element = {'u': ElementVector(ElementQuad2()),
            'p': ElementQuad1()}
    basis = {variable: Basis(mesh, e, intorder=3)
            for variable, e in element.items()}

    def wall(x):
        """return the plane Poiseuille parabolic inlet profile"""
        return np.stack([np.zeros_like(x[0]), np.zeros_like(x[0])])
    @LinearForm
    def initcond(v,w):
        x, y = w.x  # global coordinates
        return dot(np.stack([x*(1-x)*y*(1-y),x*(1-x)*y*(1-y)]),v)

    wall_dofs = basis['u'].get_dofs(['right','left','bottom','top'])
    wall_basis = FacetBasis(mesh, element['u'], facets=np.concatenate((mesh.boundaries['bottom'],mesh.boundaries['right'],mesh.boundaries['left'],mesh.boundaries['top']),dtype=np.int32))
    wall_basis=wall_basis.project(wall)

    start_vec=asm(initcond,basis['u'])

    def matmul(u,v):
        v=np.expand_dims(v,axis=1)    
        return np.sum(u*v,axis=1)

    Cp=asm(mass,basis['p'])
    @BilinearForm
    def vmass(u,v,_):
        return dot(u,v)

    @TrilinearForm
    def c(u, v, w, _):
        return dot(matmul(grad(u), v),w)



    A = asm(vector_laplace, basis['u'])
    B = asm(divergence, basis['u'], basis['p'])
    M=asm(vmass,basis['u'])

    u_init=solve(M,start_vec)
    np.linalg.norm(u_init)
    C=asm(c, basis['u'])


    B=B

    A,b = enforce(A,b=np.zeros(A.shape[0]),x=wall_basis,D=wall_dofs)


    C=COO(C.indices,C.data,shape=C.shape)


    wall_dofs=_flatten_dofs(wall_dofs)

    for elem in wall_dofs:
        l=np.where(C.coords[2] == elem)[0]
        C.data[l]=0
        B[:,elem]=0
        M[:,elem]=0



    B=B.T
    C=C.transpose((2,1,0))

    x_pts,y_pts=np.meshgrid(np.array([0.25,0.75]),np.array([0.25,0.75]))
    x_pts=x_pts.reshape(-1)
    y_pts=y_pts.reshape(-1)
    c_matrix=np.zeros((4,4,B.shape[0]+B.shape[1]))
    wall_dofs=_flatten_dofs(wall_dofs)
    for i in range(4):
        for j in range(4):
            @LinearForm
            def cont_fun(v, w):
                x, y = w.x  # global coordinates
                f= np.stack([np.exp(-(x-x_pts[i])**2-(y-y_pts[i])**2),np.exp(-(x-x_pts[j])**2-(y-y_pts[j])**2)])
                return dot(f, v)
            c_matrix[i,j,:B.shape[0]]=asm(cont_fun,basis['u'])
    c_matrix=c_matrix.reshape(16,-1)



    for elem in wall_dofs:
        c_matrix[:,elem]=0
    
    c_matrix=c_matrix.T

    delta_t=0.01

    matrix_u=M+delta_t*(A+(C.dot(u_init)))

    M=M.todense()
    B=B.todense()
    A=A.todense()
    Cp=Cp.todense()
    tmp_matrix=np.block([[matrix_u, B],[B.T, 1e-08*Cp]])


    c_matrix_2=np.linalg.inv(tmp_matrix)@c_matrix
    coeffs=np.zeros(16)
    for i in range(c_matrix_2.shape[1]):
        coeffs[i]=0.02*1/np.linalg.norm(c_matrix_2[:,i])


    return u_init,A,B,C,M,c_matrix,coeffs,Cp

u_init,A,B,C,M,c_matrix,coeffs,Cp=myassemble()
u_len=u_init.shape[0]
tmp_vec=np.zeros(B.shape[0]+B.shape[1])
tmp=u_init.copy()

norm_vals=np.zeros(15)

delta_t=0.01

for i in trange(15):
    tmp_vec=np.zeros_like(tmp_vec)
    matrix_u=M+delta_t*(A+(C.dot(tmp)))
    tmp_vec[:u_init.shape[0]]=M@tmp
    matrix=np.block([[matrix_u, B],[B.T, 1e-08*Cp]])
    tmp_vec=np.linalg.inv(matrix)@tmp_vec
    tmp=tmp_vec[:u_len]
    norm_vals[i]=np.linalg.norm(tmp)

print(np.sum(norm_vals**2))
np.save("norm_vals_2.npy",norm_vals)



class AdvDiff(gym.Env):
    def __init__(self):
        #A machine is working normally when working full (machine status 0) and without anomalies (anomaly status 0). At random, there is a big anomaly (status 4). 
        #To revert the anomaly, the machine must go in repair mode(status 1). In this mode, the anomaly will decrease to 1 at every step. In full mode, intermediate anomalies will increase.

        self.observation_space= spaces.Box(low=-np.inf,high=np.inf,shape=(2178,))


        # We have 2 actions, corresponding to "change mode (1)" "or do nothing (0)"
        self.action_space = spaces.Box(low=0,high=0.1,shape=(1,)) 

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
        self._myrew=0
        self._myregrew=0
        observation = self._get_obs()
        info = {}

        return observation, info
    
    def step(self, action):

        if self._time<15:
            self._current_obs=self._current_obs.reshape(2178)
            tmp=self._current_obs
            tmp_vec=np.zeros(B.shape[0]+B.shape[1])
            action_val=action*self._current_obs
            tmp_vec[:2178]=self._current_obs*(1-action)
            matrix_u=M+delta_t*(A+(C.dot(tmp)))
            matrix=np.block([[matrix_u, B],[B.T, 1e-08*Cp]])
            inv_matrix=np.linalg.inv(matrix)
            c_matrix_tmp=inv_matrix@c_matrix
            matrix_tmp=inv_matrix@np.block([[M,np.zeros((B.shape[0],B.shape[1]))],[np.zeros((B.shape[1],B.shape[0])),np.zeros((B.shape[1],B.shape[1]))]])
            tmp_vec=matrix_tmp@(tmp_vec.reshape(-1,1))
            tmp=tmp_vec[:u_len]
            self._current_obs=tmp_vec[:2178]
            self._time=self._time+1
        info={}
        reward=-(np.linalg.norm(self._current_obs))**2-1/500*(np.linalg.norm(action_val))**2
        self._myrew=self._myrew+(np.linalg.norm(self._current_obs))**2
        self._myregrew=self._myregrew+(np.linalg.norm(self._current_obs))**2+1/500*np.linalg.norm(action_val)**2

        done=False
        if self._time==15:
            done = True

        return self._current_obs.reshape(-1), reward, False, done , info
    

env=AdvDiff()
model = DDPG('MlpPolicy', env, verbose=2,learning_rate=0.005,gamma=1)
print("Ciao")
model.learn(total_timesteps=120,progress_bar=1)


rl_vals=np.zeros(15)
obs, info = env.reset()
for i in range(15):
    action, _states = model.predict(obs,deterministic=True)
    obs, rewards, _ ,dones, info = env.step(action)
    rl_vals[i]=np.linalg.norm(obs)

np.save("rl_vals_2.npy",rl_vals)

norm_vals=np.load("norm_vals_2.npy")

rl_vals=np.load("rl_vals_2.npy")
plt.plot(np.arange(len(rl_vals)),rl_vals,label="rl")
plt.plot(np.arange(len(norm_vals)),norm_vals,label="norm")
plt.legend()
plt.show()