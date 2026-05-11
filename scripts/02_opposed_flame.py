import ct_utils.opposed_premixed_flame as opflame
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from ct_utils.styles import apply_style

FIGURES_DIR = Path(__file__).resolve().parents[1] / "figures"
apply_style()

strain_rates = [50, 200, 500, 1000, 2000]  # 1/s — adjust to your mechanism

fig, ax = plt.subplots(figsize=(7, 4))

Z_eq = np.linspace(0, 1, 200)
T_eq = opflame.equilibrium_T_of_Z(Z_eq)
ax.plot(Z_eq, T_eq, "k--", lw=1.5, label="Equilibrium $T_{eq}(Z)$")

for a in strain_rates:
    flame = opflame.solve_counterflow(a)
    Z, T, chi, Z_st = opflame.extract_TZ_profile(flame)
    ax.plot(Z, T, label=f"$\\chi_{{st}}$ = {chi:.1f} s$^{{-1}}$")

ax.axvline(Z_st, ls=":", color="#4A4A4A", lw=0.8, label=f"$Z_{{st}}$ = {Z_st:.3f}")
ax.set_title(r"$T(Z)$ for Differing $\chi_{st}$")
ax.set_xlabel("Mixture fraction $Z$")
ax.set_ylabel("Temperature  $T$  [K]")
ax.legend(fontsize=8)
ax.set_xlim(0, 1)
fig.tight_layout()
fig.savefig(
    FIGURES_DIR / "00005_cantera_T(Z)_with_strain_rate_variation.png",
    bbox_inches="tight",
)
