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
    density=0.9,          #high density leads to anisotropic ordering (band like structures)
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
fig, ax = plt.subplots()
for t in range(1000):
    lgca.timestep()
    if t % 10 == 0:
        ax.clear()
        flux = lgca.calc_flux(lgca.nodes)
        magnitude = np.linalg.norm(flux, axis=-1)
        im = ax.imshow(
            magnitude,
            origin='lower'
        )
        ax.set_title(f"Timestep {t}")
        plt.pause(0.01)
plt.show()

#alternate code to run the simulation
#anim = lgca.live_animate_flux(interval=50)
#plt.show()