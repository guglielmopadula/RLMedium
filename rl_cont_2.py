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
    mesh = mesh.with_boundaries({
        'left':   lambda x: x[0] < 1e-10,
        'right':  lambda x: x[0] > 1 - 1e-10,
        'bottom': lambda x: x[1] < 1e-10,
        'top':    lambda x: x[1] > 1 - 1e-10,
    })

    element = {
        'u': ElementVector(ElementQuad2()),
        'p': ElementQuad1()
    }
    basis = {
        variable: Basis(mesh, e, intorder=3)
        for variable, e in element.items()
    }

    def wall(x):
        """Return zero velocity at walls."""
        return np.stack([np.zeros_like(x[0]), np.zeros_like(x[0])])

    @LinearForm
    def initcond(v, w):
        x, y = w.x
        return dot(np.stack([x*(1-x)*y*(1-y), x*(1-x)*y*(1-y)]), v)

    wall_dofs = basis['u'].get_dofs(['right', 'left', 'bottom', 'top'])
    wall_basis = FacetBasis(
        mesh, element['u'],
        facets=np.concatenate((
            mesh.boundaries['bottom'],
            mesh.boundaries['right'],
            mesh.boundaries['left'],
            mesh.boundaries['top']
        ), dtype=np.int32)
    )
    wall_basis = wall_basis.project(wall)

    start_vec = asm(initcond, basis['u'])

    def matmul(u, v):
        v = np.expand_dims(v, axis=1)
        return np.sum(u * v, axis=1)

    Cp = asm(mass, basis['p'])

    @BilinearForm
    def vmass(u, v, _):
        return dot(u, v)

    @TrilinearForm
    def c(u, v, w, _):
        return dot(matmul(grad(u), v), w)

    A_visc = asm(vector_laplace, basis['u'])   # viscous stiffness (u-block only)
    B_div  = asm(divergence, basis['u'], basis['p'])  # divergence operator (u->p)
    M      = asm(vmass, basis['u'])

    u_init = solve(M, start_vec)
    C = asm(c, basis['u'])

    # Enforce wall BCs on A_visc
    A_visc, _ = enforce(A_visc, b=np.zeros(A_visc.shape[0]), x=wall_basis, D=wall_dofs)

    C = COO(C.indices, C.data, shape=C.shape)

    wall_dofs_flat = _flatten_dofs(wall_dofs)

    for elem in wall_dofs_flat:
        l = np.where(C.coords[2] == elem)[0]
        C.data[l] = 0
        M[:, elem] = 0

    # Zero velocity wall dofs in B_div.
    # skfem's divergence returns (n_p, n_u), so wall u-dofs are columns.
    n_u_check = M.shape[0]
    if B_div.shape[1] == n_u_check:          # (n_p, n_u) — zero columns
        for elem in wall_dofs_flat:
            B_div[:, elem] = 0
    else:                                     # (n_u, n_p) — zero rows
        for elem in wall_dofs_flat:
            B_div[elem, :] = 0

    # B_div shape: (n_u, n_p)  →  keep it this way throughout
    # The saddle-point system is  [[M+dtA, B_div], [B_div.T, εCp]]
    C = C.transpose((2, 1, 0))

    # --- Control actuator matrix ---
    x_pts, y_pts = np.meshgrid(np.array([0.25, 0.75]), np.array([0.25, 0.75]))
    x_pts = x_pts.reshape(-1)
    y_pts = y_pts.reshape(-1)

    n_u = M.shape[0]       # 2178  (mass matrix is n_u x n_u, unambiguous)
    n_p = Cp.shape[0]      # 289   (pressure mass matrix is n_p x n_p)
    n_act = 16

    # c_matrix_full: (n_u + n_p) x n_act  — full saddle-point rhs for controls
    c_matrix_full = np.zeros((n_u + n_p, n_act))
    for i in range(4):
        for j in range(4):
            act_idx = i * 4 + j

            @LinearForm
            def cont_fun(v, w, _i=i, _j=j):
                x, y = w.x
                f = np.stack([
                    np.exp(-(x - x_pts[_i])**2 - (y - y_pts[_i])**2),
                    np.exp(-(x - x_pts[_j])**2 - (y - y_pts[_j])**2)
                ])
                return dot(f, v)

            lf = asm(cont_fun, basis['u'])
            # Zero out wall dofs
            for elem in wall_dofs_flat:
                lf[elem] = 0
            c_matrix_full[:n_u, act_idx] = lf

    # --- Precompute linearised (frozen) propagator and control matrix ---
    delta_t = 0.01

    M_d  = M.todense()
    B_d  = B_div.todense()
    # skfem's divergence operator may be (n_p, n_u); we need (n_u, n_p)
    if B_d.shape[0] == n_p and B_d.shape[1] == n_u:
        B_d = B_d.T
    Av_d = A_visc.todense()    # (n_u, n_u)
    Cp_d = Cp.todense()        # (n_p, n_p)

    matrix_u = M_d + delta_t * Av_d   # linearised (no convection) u-block — kept for shape check only

    print(f"B_d shape: {B_d.shape}")
    print(f"C   shape: {C.shape}")

    return (u_init,
            M_d, Cp_d, Av_d, B_d, C,
            c_matrix_full,
            wall_dofs_flat, delta_t, n_u, n_p)


# ── Assemble ──────────────────────────────────────────────────────────────────
(u_init,
 M_d, Cp_d, A_visc_d, B_d, C,
 c_matrix_full,
 wall_dofs_flat, delta_t, n_u, n_p) = myassemble()


# ── Uncontrolled simulation ───────────────────────────────────────────────────
norm_vals = np.zeros(15)
tmp = u_init.copy()
for i in trange(15, desc="Uncontrolled"):
    # Linearised step (no convection) to get reference norms
    rhs = np.zeros(n_u + n_p)
    rhs[:n_u] = M_d @ tmp
    saddle = np.block([
        [M_d + delta_t * A_visc_d,  delta_t * B_d],
        [-delta_t * B_d.T,          1e-8 * Cp_d]
    ])
    tmp = np.linalg.solve(saddle, rhs)[:n_u]
    norm_vals[i] = np.linalg.norm(tmp)
np.save("norm_vals_2.npy", norm_vals)



# ── Gymnasium environment ─────────────────────────────────────────────────────
class AdvDiff(gym.Env):
    """
    Navier-Stokes flow control environment.
    State  : velocity DOF vector  (n_u,)
    Action : 16 actuator weights  (16,)
    Reward : -( ||u||^2 + 0.1 * ||a||^2 )
    """

    def __init__(self):
        super().__init__()
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(n_u,), dtype=np.float64
        )
        self.action_space = spaces.Box(
            low=-0.5, high=0.5, shape=(16,), dtype=np.float64
        )

    def _get_obs(self):
        return self._state.copy()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._state = u_init.copy().reshape(n_u)
        self._time  = 0
        return self._get_obs(), {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float64).reshape(16)

        if self._time < 10:
            u = self._state  # (n_u,)

            # --- Nonlinear convection term (state-dependent) ---
            # C has been transposed to (w, v, u) order; C.dot(u) gives
            # the (n_u x n_u) convection matrix for current velocity u.
            conv = C.dot(u)           # sparse (n_u, n_u)

            matrix_u = M_d + delta_t * (A_visc_d + conv)  # (n_u, n_u)

            # Build full saddle-point system
            saddle = np.block([
                [matrix_u,          delta_t * B_d],
                [-delta_t * B_d.T,  1e-8 * Cp_d]
            ])
            saddle_inv = np.linalg.inv(saddle)   # (n_u+n_p, n_u+n_p)

            # State propagation (u part only)
            rhs = np.zeros(n_u + n_p)
            rhs[:n_u] = M_d @ u
            full_next = saddle_inv @ rhs

            # Control contribution (u part only)
            ctrl_next = (saddle_inv @ c_matrix_full)[:n_u, :] @ action

            self._state = full_next[:n_u] + ctrl_next
            self._time += 1

        reward = -(np.linalg.norm(self._state)**2)
                   # + 0.1 * np.linalg.norm(action)**2)
        terminated = False
        truncated  = (self._time >= 10)
        return self._get_obs(), reward, terminated, truncated, {}


# ── Train DDPG ────────────────────────────────────────────────────────────────
env   = AdvDiff()
model = DDPG(
    'MlpPolicy', env,
    verbose=1,
    learning_rate=5e-4,
    gamma=1.0
)
print("Starting DDPG training …")
model.learn(total_timesteps=10000, progress_bar=True)


# ── Evaluate DDPG ─────────────────────────────────────────────────────────────
rl_vals = np.zeros(15)
obs, _ = env.reset()
for i in range(15):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, _ = env.step(action)
    rl_vals[i] = np.linalg.norm(obs)

np.save("rl_vals_2.npy", rl_vals)


# ── Final comparison plot ─────────────────────────────────────────────────────
norm_vals  = np.load("norm_vals_2.npy")
rl_vals    = np.load("rl_vals_2.npy")

plt.figure()
plt.plot(rl_vals,   label="DDPG controlled")
plt.plot(norm_vals, label="Uncontrolled")
plt.xlabel("Time step")
plt.ylabel(r"$\|u\|$")
plt.legend()
plt.title("DDPG vs uncontrolled")
plt.tight_layout()
plt.savefig("ddpg_vs_uncontrolled.png", dpi=150)
plt.show()