import numpy as np
from bisect import bisect_left
from random import random
from lgca import get_lgca
import matplotlib.pyplot as plt

def rest_or_align(lgca):
    newnodes = np.zeros_like(lgca.nodes)
    resting = lgca.nodes[..., lgca.velocitychannels:].sum(-1)
    resting = lgca.nb_sum(resting)
    g = lgca.calc_flux(lgca.nodes)
    g = lgca.nb_sum(g)
    relevant = (lgca.cell_density[lgca.nonborder] > 0) & (lgca.cell_density[lgca.nonborder] < lgca.K)
    coords = [a[relevant] for a in lgca.nonborder]
    for coord in zip(*coords):
        n = lgca.cell_density[coord]
        permutations = lgca.permutations[n]
        j = lgca.j[n]  # respective fluxes
        n_rest = permutations[:, lgca.velocitychannels:].sum(-1)
        weights = np.exp(lgca.beta * np.einsum('i,ij', g[coord], j) + lgca.alpha * n_rest * resting[coord]).cumsum()
        ind = bisect_left(weights, random() * weights[-1])
        newnodes[coord] = permutations[ind]
    lgca.nodes = newnodes
lgca = get_lgca(restchannels=1, beta=2)
lgca.permutations=lgca.get_permutations()
lgca.j={}
for n in lgca.permutations:
    lgca.j[n]=lgca.calc_flux(lgca.permutations[n])
lgca.alpha = 2.0
lgca.interaction = rest_or_align  # set the required interaction function
for t in range (100):
 lgca.timestep()
anim=lgca.live_animate_flux()
plt.show()

