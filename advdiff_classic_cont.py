import gymnasium
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack
from scipy.sparse.linalg import svds
from skfem import *
from sparse import COO
from skfem.utils import _flatten_dofs
from tqdm import trange 
import matplotlib.pyplot as plt
from skfem.helpers import grad, dot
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

    return u_init,matrix,c_matrix

u_init,matrix,c_matrix=myassemble()
c_matrix=c_matrix.T
Q=np.eye(1089)
R=1/10*np.eye(16)
A=matrix
B=c_matrix  



tmp=u_init.reshape(1089,1)

contr_vals=np.zeros(100)

for i in trange(100):
    tmp_c=Q
    for j in range(1,100-i):
        tmp_c=A.T@tmp_c@A-(A.T@tmp_c@B)@np.linalg.inv(R+B.T@tmp_c@B)@(B.T@tmp_c@A)+Q
    F=np.linalg.inv(R+B.T@tmp_c@B)@(B.T@tmp_c@A )
    tmp=(matrix-c_matrix@F)@tmp
    contr_vals[i]=np.linalg.norm(tmp)

np.save("contr_vals.npy",contr_vals)
'''

'''
tmp=u_init.reshape(1089,1)

norm_vals=np.zeros(100)

for i in trange(100):
    tmp_c=Q
    tmp=(matrix)@tmp
    norm_vals[i]=np.linalg.norm(tmp)

np.save("norm_vals.npy",norm_vals)


norm_vals=np.load("norm_vals.npy")
contr_vals=np.load("contr_vals.npy")

plt.plot(np.arange(len(norm_vals)),contr_vals,label="contr")
plt.plot(np.arange(len(norm_vals)),norm_vals,label="norm")
plt.legend()
plt.show()