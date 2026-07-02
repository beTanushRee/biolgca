import numpy as np
import matplotlib.pyplot as plt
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

lgca = get_lgca(
    dims=(80, 80),
    density=0.9,
    restchannels=1
)
lgca._permutation_cache = {}
lgca.j = {}
for n in range(1, lgca.K + 1):
    perms = lgca.get_permutations(n)
    lgca.j[n] = lgca.calc_flux(perms)

lgca.beta = 2.0
lgca.alpha = 2.0
lgca.interaction = rest_or_align

# Visualization
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
ax_mag, ax_vec = axes

for t in range(1000):
    lgca.timestep()

    if t % 10 == 0:
        flux = lgca.calc_flux(lgca.nodes)   # shape: (80, 80, 2)
        fx = flux[..., 0]                   # x-component
        fy = flux[..., 1]                   # y-component
        magnitude = np.sqrt(fx**2 + fy**2)

        # Plot 1: Magnitude heatmap 
        ax_mag.clear()
        im = ax_mag.imshow(magnitude, origin='lower', cmap='viridis', vmin=0)
        ax_mag.set_title(f"Flux magnitude  |  t = {t}")
        ax_mag.set_xlabel("x")
        ax_mag.set_ylabel("y")

        # Plot 2: Vector field (quiver, downsampled) 
        ax_vec.clear()
        step = 4   # show every 4th arrow to avoid clutter
        X, Y = np.meshgrid(
            np.arange(0, fx.shape[1], step),
            np.arange(0, fx.shape[0], step)
        )
        U = fx[::step, ::step]
        V = fy[::step, ::step]
        ax_vec.imshow(magnitude, origin='lower', cmap='viridis',
                      alpha=0.4, vmin=0)
        ax_vec.quiver(X, Y, U, V,
                      color='white',
                      scale=None,
                      scale_units='xy',
                      angles='xy',
                      pivot='mid')
        ax_vec.set_title(f"Flux direction  |  t = {t}")
        ax_vec.set_xlabel("x")

        plt.suptitle("Active Matter LGCA-Alignment", fontweight='bold')
        plt.tight_layout()
        plt.pause(0.05)

plt.show()
