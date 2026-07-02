from lgca import get_lgca
import matplotlib.pyplot as plt
import numpy as np

lgca = get_lgca(
    geometry='hex',
    interaction='alignment',
    bc='periodic',      # periodic boundary works better
    density=0.9,        # high density
    restchannels=0
)
lgca.beta = 2.0         # high sensitivity = stronger alignment

print("="*40)
print("Particles :", lgca.nodes.sum())
print("Grid size :", lgca.lx, "x", lgca.ly)
print("Beta      :", lgca.beta)
print("="*40)

fig, ax = plt.subplots(figsize=(7, 7))
cbar = None

for t in range(5000):
    lgca.timestep()
    if t % 5 == 0:
        ax.clear()
        flux = lgca.calc_flux(lgca.nodes)
        fx, fy = flux[..., 0], flux[..., 1]
        magnitude = np.sqrt(fx**2 + fy**2)
        im = ax.imshow(magnitude.T, origin='lower', cmap='viridis',
                       vmin=0, vmax=lgca.velocitychannels)
        ax.set_title(f"t={t} | particles={int(lgca.nodes.sum())} | beta={lgca.beta}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        if cbar is None:
            cbar = plt.colorbar(im, ax=ax, label='Flux magnitude')
        plt.pause(20)

plt.show()