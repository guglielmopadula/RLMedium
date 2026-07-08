import numpy as np
from skfem import *
from stable_baselines3 import DDPG
from stable_baselines3.common.noise import NormalActionNoise
from skfem.helpers import dot, grad
from skfem.models.general import divergence
from skfem.models.poisson import mass, vector_laplace
from skfem.utils import _flatten_dofs
from sparse import COO
from tqdm import trange
from gymnasium import spaces
import gymnasium as gym
import matplotlib.pyplot as plt


# ── Assembly ──────────────────────────────────────────────────────────────────
def myassemble():
    mesh = MeshQuad().refined(4)
    mesh = mesh.with_boundaries({
        'left':   lambda x: x[0] < 1e-10,
        'right':  lambda x: x[0] > 1 - 1e-10,
        'bottom': lambda x: x[1] < 1e-10,
        'top':    lambda x: x[1] > 1 - 1e-10,
    })

    element = {'u': ElementVector(ElementQuad2()), 'p': ElementQuad1()}
    basis = {v: Basis(mesh, e, intorder=3) for v, e in element.items()}

    def wall(x):
        return np.stack([np.zeros_like(x[0]), np.zeros_like(x[0])])

    @LinearForm
    def initcond(v, w):
        x, y = w.x
        return dot(np.stack([x*(1-x)*y*(1-y), x*(1-x)*y*(1-y)]), v)

    wall_dofs = basis['u'].get_dofs(['right', 'left', 'bottom', 'top'])
    wall_basis = FacetBasis(
        mesh, element['u'],
        facets=np.concatenate([mesh.boundaries[b]
                                for b in ['bottom', 'right', 'left', 'top']],
                               dtype=np.int32)
    )
    wall_basis = wall_basis.project(wall)

    start_vec = asm(initcond, basis['u'])

    def matmul(u, v):
        return np.sum(u * np.expand_dims(v, axis=1), axis=1)

    Cp    = asm(mass, basis['p'])

    @BilinearForm
    def vmass(u, v, _):
        return dot(u, v)

    @TrilinearForm
    def c_form(u, v, w, _):
        return dot(matmul(grad(u), v), w)

    A_visc = asm(vector_laplace, basis['u'])
    B_div  = asm(divergence, basis['u'], basis['p'])
    M      = asm(vmass, basis['u'])

    u_init = solve(M, start_vec)
    C = asm(c_form, basis['u'])
    A_visc, _ = enforce(A_visc, b=np.zeros(A_visc.shape[0]),
                         x=wall_basis, D=wall_dofs)

    C = COO(C.indices, C.data, shape=C.shape)
    wall_dofs_flat = _flatten_dofs(wall_dofs)

    for elem in wall_dofs_flat:
        idx = np.where(C.coords[2] == elem)[0]
        C.data[idx] = 0
        M[:, elem] = 0

    n_u = M.shape[0]   # 2178
    n_p = Cp.shape[0]  # 289

    if B_div.shape[1] == n_u:   # (n_p, n_u) → zero columns
        for elem in wall_dofs_flat:
            B_div[:, elem] = 0
    else:                        # (n_u, n_p) → zero rows
        for elem in wall_dofs_flat:
            B_div[elem, :] = 0

    C = C.transpose((2, 1, 0))

    # ── Actuator matrix ────────────────────────────────────────────────────
    x_pts, y_pts = np.meshgrid([0.25, 0.75], [0.25, 0.75])
    x_pts, y_pts = x_pts.reshape(-1), y_pts.reshape(-1)
    n_act = 16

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
            for elem in wall_dofs_flat:
                lf[elem] = 0
            c_matrix_full[:n_u, act_idx] = lf

    delta_t = 0.01
    M_d  = M.todense()
    Av_d = A_visc.todense()
    Cp_d = Cp.todense()

    B_d = B_div.todense()
    if B_d.shape[0] == n_p and B_d.shape[1] == n_u:
        B_d = B_d.T   # ensure (n_u, n_p)

    # ── Precompute LINEARISED saddle-point inverse (used in env step) ──────
    saddle = np.block([
        [M_d + delta_t * Av_d,  delta_t * B_d],
        [-delta_t * B_d.T,      1e-8 * Cp_d]
    ])
    saddle_inv = np.linalg.inv(saddle)

    rhs_mat = np.zeros((n_u + n_p, n_u + n_p))
    rhs_mat[:n_u, :n_u] = M_d

    prop_full = saddle_inv @ rhs_mat          # (n_u+n_p, n_u+n_p)
    ctrl_full = saddle_inv @ c_matrix_full    # (n_u+n_p, n_act)

    prop_u  = prop_full[:n_u, :n_u]   # (n_u, n_u)  — linearised propagator
    ctrl_u  = ctrl_full[:n_u, :]      # (n_u, n_act) — control influence

    # ── POD reduction ─────────────────────────────────────────────────────
    # Collect snapshots from a short uncontrolled linearised rollout
    N_MODES = 30
    N_SNAP  = 200
    snaps = np.zeros((n_u, N_SNAP))
    s = u_init.copy()
    for k in range(N_SNAP):
        s = prop_u @ s
        snaps[:, k] = s
    # SVD → POD basis  Φ: (n_u, N_MODES)
    U, _, _ = np.linalg.svd(snaps, full_matrices=False)
    Phi = U[:, :N_MODES]   # (n_u, N_MODES)

    # Project operators into POD space
    prop_r  = Phi.T @ prop_u @ Phi    # (r, r)
    ctrl_r  = Phi.T @ ctrl_u          # (r, n_act)
    u_init_r = Phi.T @ u_init         # (r,)

    print(f"n_u={n_u}, n_p={n_p}, N_MODES={N_MODES}")
    print(f"prop_r shape: {prop_r.shape}, ctrl_r shape: {ctrl_r.shape}")

    return (u_init, u_init_r,
            prop_u, ctrl_u,
            prop_r, ctrl_r, Phi,
            delta_t, n_u, n_p, N_MODES)

'''

(u_init, u_init_r,
 prop_u, ctrl_u,
 prop_r, ctrl_r, Phi,
 delta_t, n_u, n_p, N_MODES) = myassemble()


# ── Uncontrolled reference (for plot only) ────────────────────────────────────
N_STEPS = 50

uncontrolled_err = np.zeros(N_STEPS)   # ||u(t) - u_init||  in full space
s = u_init.copy()
for i in trange(N_STEPS, desc="Uncontrolled"):
    s = prop_u @ s
    uncontrolled_err[i] = np.linalg.norm(s - u_init)
np.save("uncontrolled_err.npy", uncontrolled_err)


# ── Gymnasium environment (POD-reduced state) ─────────────────────────────────
class NS(gym.Env):
    """
    Linearised N-S flow control in POD-reduced coordinates.
    Objective : keep the flow as close as possible to the initial state u_init.
    State  : r-dim POD coefficient vector
    Action : 16 actuator weights
    Reward : -||u_r(t) - u_init_r||^2 - alpha * ||a||^2
             Zero reward when perfectly at u_init; uncontrolled drifts away
             giving increasingly negative reward → agent must act to stay close.
    """
    ALPHA = 1e-3

    def __init__(self):
        super().__init__()
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(N_MODES,), dtype=np.float64
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(16,), dtype=np.float64
        )

    def _get_obs(self):
        return self._state_r.copy().astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._state_r = u_init_r.copy()
        self._time    = 0
        return self._get_obs(), {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float64).reshape(16)
        self._state_r = prop_r @ self._state_r + ctrl_r @ action
        self._time   += 1

        diff = self._state_r - u_init_r
        reward = -(float(diff @ diff) + self.ALPHA * float(action @ action))

        truncated  = (self._time >= N_STEPS)
        terminated = False
        return self._get_obs(), reward, terminated, truncated, {}


# ── Train DDPG ────────────────────────────────────────────────────────────────
env = NS()

# Exploration noise scaled to action range
n_actions = env.action_space.shape[0]
action_noise = NormalActionNoise(
    mean=np.zeros(n_actions),
    sigma=0.1 * np.ones(n_actions)
)

model = DDPG(
    'MlpPolicy', env,
    action_noise=action_noise,
    verbose=1,
    learning_rate=1e-3,
    gamma=0.99,
    batch_size=256,
    buffer_size=100_000,
    learning_starts=1000,
    policy_kwargs=dict(net_arch=[256, 256]),
)
print("Starting DDPG training …")
model.learn(total_timesteps=100_000, progress_bar=True)
model.save("ddpg_ns")


# ── Evaluate ──────────────────────────────────────────────────────────────────
rl_err = np.zeros(N_STEPS)
obs, _ = env.reset()
for i in range(N_STEPS):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, _ = env.step(action)
    rl_err[i] = np.linalg.norm(Phi @ obs - u_init)

np.save("rl_err.npy", rl_err)
'''


# ── Plot ──────────────────────────────────────────────────────────────────────
uncontrolled_err = np.load("uncontrolled_err.npy")
rl_err           = np.load("rl_err.npy")

plt.figure(figsize=(8, 4))
plt.plot(uncontrolled_err, label="Uncontrolled")
plt.plot(rl_err,           label="DDPG (POD-reduced)")
plt.xlabel("Time step")
plt.ylabel(r"$\|u(t) - u_{\rm init}\|$")
plt.legend()
plt.title("Tracking error: DDPG vs uncontrolled")
plt.tight_layout()
plt.savefig("ddpg_vs_uncontrolled.png", dpi=150)
plt.show()