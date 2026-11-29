"""Exercise 8.3: Gini index, classification error and entropy for two classes.

With two classes p_m2 = 1 - p_m1, so writing p = p_m1 the book's formulas
(8.5)-(8.7) become

    E = 1 - max(p, 1 - p)
    G = p(1 - p) + (1 - p)p = 2p(1 - p)
    D = -p log p - (1 - p) log(1 - p)      (natural log, 0 log 0 := 0)

Run from the repo root:  uv run python A4/ex8_3_impurity.py
Writes ex8_3_impurity.pdf next to this script (included in A4_conceptual.tex).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only, no GUI window needed

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

p = np.linspace(0.0, 1.0, 1001)
q = 1.0 - p

class_error = 1.0 - np.maximum(p, q)
gini = 2.0 * p * q
# xlogy(0, 0) = 0, so the entropy is 0 at both ends instead of nan.
with np.errstate(divide="ignore", invalid="ignore"):
    entropy = -(np.where(p > 0, p * np.log(p), 0.0) + np.where(q > 0, q * np.log(q), 0.0))

fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
ax.plot(p, gini, label="Gini index $G$", color="#0072B2", lw=2)
ax.plot(p, entropy, label="Entropy $D$", color="#D55E00", lw=2)
ax.plot(p, class_error, label="Classification error $E$", color="#009E73", lw=2)

ax.set_xlabel(r"$\hat{p}_{m1}$")
ax.set_ylabel("Value")
ax.set_xlim(0, 1)
ax.set_ylim(0, 0.82)
ax.grid(alpha=0.3)
ax.legend(frameon=False, loc="upper center", ncol=3)

out = Path(__file__).with_name("ex8_3_impurity.pdf")
fig.savefig(out)
print(f"Saved {out}")
