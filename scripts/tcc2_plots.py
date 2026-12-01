import numpy as np
import matplotlib.pyplot as plt


def sakoe_chiba_mask(n, m, radius):
    """True where cell (i, j) is allowed: |i - j*(n-1)/(m-1)| <= radius."""
    i, j = np.indices((n, m))
    return np.abs(i - j * (n - 1) / (m - 1)) <= radius


n, m, radius = 30, 30, 5
mask = sakoe_chiba_mask(n, m, radius)

plt.rcParams["font.size"] = 14
plt.imshow(mask, origin="lower", cmap="Greys", alpha=0.3)
plt.plot([0, m - 1], [0, n - 1], "r--", label="diagonal")
# plt.title(f"Sakoe-Chiba mask (radius = {radius})")
plt.legend()
plt.savefig("../draft_2/medias/sakoe_chiba.svg")
