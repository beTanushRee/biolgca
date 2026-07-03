import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from bisect import bisect_left
from random import random
from lgca import get_lgca

def rest_or_align(lgca):
    newnodes = np.zeros_like(lgca.nodes)
    resting = lgca.nodes[..., lgca.velocitychannels:].sum(-1)
    resting = lgca.nb_sum(resting)
    g = lgca.calc_flux(lgca.nodes)
    g = lgca.nb_sum(g)
    relevant = (
        (lgca.cell_density[lgca.nonborder] > 0) &
        (lgca.cell_density[lgca.nonborder] < lgca.K)
    )
    coords = [a[relevant] for a in lgca.nonborder]
    for coord in zip(*coords):
        n = lgca.cell_density[coord]
        permutations = lgca.get_permutations(n)
        j = lgca.j[n]
        n_rest = permutations[:, lgca.velocitychannels:].sum(-1)
        weights = np.exp(
            lgca.beta * np.einsum('i,ji->j', g[coord], j)
            + lgca.alpha * n_rest * resting[coord]
        ).cumsum()
        ind = bisect_left(weights, random() * weights[-1])
        newnodes[coord] = permutations[ind]
    lgca.nodes = newnodes

def get_flux(lgca):
    flux = lgca.calc_flux(lgca.nodes)
    # remove border padding
    fx = flux[1:-1, 1:-1, 0]
    fy = flux[1:-1, 1:-1, 1]
    mag = np.sqrt(fx**2 + fy**2)
    return fx, fy, mag

#Setup
lgca = get_lgca(dims=(80, 80), density=0.9, restchannels=1)
lgca._permutation_cache = {}
lgca.j = {}
for n in range(1, lgca.K + 1):
    perms = lgca.get_permutations(n)
    lgca.j[n] = lgca.calc_flux(perms)
lgca.beta = 2.0
lgca.alpha = 2.0
lgca.interaction = rest_or_align

# Initial flux
fx, fy, magnitude = get_flux(lgca)
print("fx shape after border removal:", fx.shape)  # should be (80,80)

# Quiver grid
step = 4
x = np.arange(0, fx.shape[1], step)
y = np.arange(0, fx.shape[0], step)
X, Y = np.meshgrid(x, y)
nx, ny = len(x), len(y)
U = fx[::step, ::step][:ny, :nx]
V = fy[::step, ::step][:ny, :nx]
print("X shape:", X.shape, "  U shape:", U.shape)  # must match

#Figure
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
ax_mag, ax_vel = axes

im = ax_mag.imshow(magnitude, origin='lower', cmap='viridis', vmin=0, vmax=lgca.K)
ax_mag.set_title("Flux magnitude  |  t = 0")
ax_mag.set_xlabel("x")
ax_mag.set_ylabel("y")
plt.colorbar(im, ax=ax_mag, label='magnitude')

im2 = ax_vel.imshow(magnitude, origin='lower', cmap='viridis', alpha=0.5, vmin=0, vmax=lgca.K)
Q = ax_vel.quiver(X, Y, U, V,
                  color='white',
                  scale=20,
                  scale_units='inches',
                  pivot='mid',
                  width=0.003)
ax_vel.set_title("Velocity field  |  t = 0")
ax_vel.set_xlabel("x")
plt.colorbar(im2, ax=ax_vel, label='magnitude')
plt.suptitle("Active Matter LGCA — Alignment", fontweight='bold')
plt.tight_layout()

#Animation
def update(t):
    for _ in range(10):
        lgca.timestep()

    fx, fy, magnitude = get_flux(lgca)
    U = fx[::step, ::step][:ny, :nx]
    V = fy[::step, ::step][:ny, :nx]

    im.set_data(magnitude)
    im.set_clim(vmin=0, vmax=magnitude.max() + 0.1)
    im2.set_data(magnitude)
    im2.set_clim(vmin=0, vmax=magnitude.max() + 0.1)
    Q.set_UVC(U, V)

    ax_mag.set_title(f"Flux magnitude  |  t = {t * 10}")
    ax_vel.set_title(f"Velocity field  |  t = {t * 10}")
    plt.tight_layout()
    return im, im2, Q

anim = animation.FuncAnimation(
    fig=fig,
    func=update,
    frames=100,
    interval=100,
    blit=False
)

plt.show()