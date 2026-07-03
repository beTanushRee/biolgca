import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from lgca import get_lgca

#Setup
lgca = get_lgca(
    interaction='chemotaxis',
    dims=(80, 80),
    density=0.3,
    restchannels=2
)
print(dir(lgca))
print("="*50)
print("CHEMOTAXIS LGCA")
print("="*50)
print(f"Grid size          : {lgca.lx} x {lgca.ly}")
print(f"Total cells        : {lgca.lx * lgca.ly}")
print(f"Velocity channels  : {lgca.velocitychannels}")
print(f"Resting channels   : {lgca.restchannels}")
print(f"Total channels (K) : {lgca.K}")
print(f"Total particles    : {lgca.nodes.sum()}")
print("Interaction params:", lgca.interaction_params)
print("="*50)

def get_fields(lgca):
    # density
    density = lgca.cell_density[1:-1, 1:-1]
    # flux
    flux = lgca.calc_flux(lgca.nodes)
    fx = flux[1:-1, 1:-1, 0]
    fy = flux[1:-1, 1:-1, 1]
    mag = np.sqrt(fx**2 + fy**2)
    # chemoattractant field
    try:
        chemo = lgca.props['gradient'][1:-1, 1:-1]
    except:
        chemo = density   # fallback if no gradient stored
    return density, fx, fy, mag, chemo

# Initial fields
density, fx, fy, mag, chemo = get_fields(lgca)

# quiver grid
step = 4
x = np.arange(0, fx.shape[1], step)
y = np.arange(0, fx.shape[0], step)
X, Y = np.meshgrid(x, y)
nx, ny = len(x), len(y)
U = fx[::step, ::step][:ny, :nx]
V = fy[::step, ::step][:ny, :nx]

# figure dimensions
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
ax_den, ax_chem, ax_vel = axes

# Plot 1: cell density
im_den = ax_den.imshow(density, origin='lower', cmap='hot', vmin=0, vmax=lgca.K)
ax_den.set_title("Cell density\n(bright = many cells)")
ax_den.set_xlabel("x"); ax_den.set_ylabel("y")
plt.colorbar(im_den, ax=ax_den, label='particles/cell')

# Plot 2: chemoattractant gradient
im_chem = ax_chem.imshow(chemo, origin='lower', cmap='Blues', vmin=0)
ax_chem.set_title("Chemoattractant\n(cells move toward high conc)")
ax_chem.set_xlabel("x")
plt.colorbar(im_chem, ax=ax_chem, label='concentration')

# Plot 3: velocity field
Q = ax_vel.quiver(X, Y, U, V,
                  np.sqrt(U**2 + V**2),
                  cmap='plasma',
                  scale=15,
                  scale_units='inches',
                  pivot='mid',
                  width=0.004)
ax_vel.set_facecolor('black')
ax_vel.set_title("Velocity field\n(arrow = direction of motion)")
ax_vel.set_xlabel("x")
plt.colorbar(Q, ax=ax_vel, label='speed')

plt.suptitle("Active Matter LGCA - Chemotaxis", fontweight='bold')
plt.tight_layout()

#Animation
def update(t):
    for _ in range(10):
        lgca.timestep()

    density, fx, fy, mag, chemo = get_fields(lgca)
    U = fx[::step, ::step][:ny, :nx]
    V = fy[::step, ::step][:ny, :nx]
    speed = np.sqrt(U**2 + V**2)

    im_den.set_data(density)
    im_den.set_clim(0, lgca.K)

    im_chem.set_data(chemo)
    im_chem.set_clim(0, chemo.max() + 0.1)

    Q.set_UVC(U, V, speed)

    ax_den.set_title(f"Cell density  |  t = {t*10}")
    ax_chem.set_title(f"Chemoattractant  |  t = {t*10}")
    ax_vel.set_title(f"Velocity field  |  t = {t*10}")
    plt.tight_layout()
    return im_den, im_chem, Q

anim = animation.FuncAnimation(
    fig=fig,
    func=update,
    frames=100,
    interval=100,
    blit=False
)

plt.show()
