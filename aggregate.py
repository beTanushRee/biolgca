import numpy as np
import matplotlib.pyplot as plt
from lgca import get_lgca

lgca = get_lgca(
    geometry='square',
    interaction='aggregation',
    density=0.3,
    restchannels=3,
    dims=(50, 50)
)

plt.figure(figsize=(6, 6))
anim = lgca.live_animate_density(interval=50)
plt.show()

# Record and inspect
lgca.timeevo(100, record=True)
print("nodes_t shape:", lgca.nodes_t.shape)