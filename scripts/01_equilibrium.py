import ct_utils.general as cttools
import numpy as np
import matplotlib.pyplot as plt
from ct_utils.styles import apply_style
from pathlib import Path

FIGURES_DIR = Path(__file__).resolve().parents[1] / "figures"
apply_style()

# =========== Task 1 ===========
phi_range = np.linspace(0.3, 3.0, 100)

T_ad = cttools.equilibrium_sweep_phi(phi_range)


fig, ax = plt.subplots()
ax.plot(phi_range, T_ad, label="Equilibrum Temperature")
ax.axvline(1.0, linestyle="--", color="k", label=r"$\phi = 1$")
ax.set_title(r"Sweep of Equivalence Ratio $\phi$")
ax.set_xlabel(r"Equivalence Ratio $\phi$")
ax.set_ylabel("Adiabatic flame temperature [K]")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES_DIR / "00001_cantera_equilibrium_sweep.png", bbox_inches="tight")
plt.show()

# =========== Task 2 ===========

T_u_range = np.linspace(300, 800, 100)
phis = [0.7, 1.0, 1.3]
DT_ad = []
dT_ad_dT_u = []
fig, ax = plt.subplots()
print(f"{'ϕ':<8} {'dT_ad_dT_u':<15} {'ΔT_ad from T_u = 300 → 600 [K]'}")

for i, phi in enumerate(phis):
    T_ad = cttools.equilibrium_sweep_Tu(T_u_range, phi=phi)
    dT_ad_dT_u.append(np.gradient(T_ad, T_u_range))

    T_ad_300 = cttools.equilibrium_temperature(phi, T_u=300)
    T_ad_600 = cttools.equilibrium_temperature(phi, T_u=600)
    DT_ad.append(T_ad_600 - T_ad_300)

    print(f"{phi:<8} {np.mean(dT_ad_dT_u[i]):<15.2f} {DT_ad[i]:.2f}")

    ax.plot(T_u_range, T_ad, label=rf"$\phi$ = {phi}")
    ax.set_title(r"Sweep of Unburned Temperature $T_u$ [K]")
    ax.set_xlabel(r"Unburned Temperature $T_u$ [K]")
    ax.set_ylabel("Adiabatic flame temperature [K]")
    ax.legend()
    fig.tight_layout()


fig.savefig(FIGURES_DIR / "00002_cantera_temperature_sweep.png", bbox_inches="tight")
plt.show()

# =========== Task 3 ===========
atm = 101325.0
p_range_atm = np.linspace(1, 20, 100)
p_range_Pa = atm * p_range_atm

states = cttools.equilibrium_state_sweep_p(p_range_Pa)
T_ad = states.T

X_OH = np.array([s("OH").X for s in states])
X_H = np.array([s("H").X for s in states])
X_O = np.array([s("O").X for s in states])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle(r"Equilibrium Results for Pressure Sweep $p \in [1, 20] [atm]$")
ax1.set_title(r"Adiabatic Flame Temperature as a function of pressure $T_{ad}(p)$")
ax1.plot(p_range_atm, T_ad)
ax1.set_xlabel("Pressure [atm]")
ax1.set_ylabel("Adiabatic flame temperature [K]")

ax2.set_title(r"Species Mole Fraction as a Function of Pressure $X_{i}(p)$")
ax2.plot(p_range_atm, X_OH, label=r"$X_{OH}$")
ax2.plot(p_range_atm, X_H, label=r"$X_{H}$")
ax2.plot(p_range_atm, X_O, label=r"$X_{O}$")

ax2.set_xlabel("Pressure [atm]")
ax2.set_ylabel("Mole fraction")
ax2.legend()
fig.tight_layout()


fig.savefig(FIGURES_DIR / "00003_cantera_pressure_sweep.png", bbox_inches="tight")
plt.show()


# =========== Task 4 ===========

phi_range = np.linspace(0.5, 2.0, 100)
T_range = np.linspace(300, 800, 100)

T_u_map = cttools.equilibrium_map(phi_range, T_range, "T_u")
T_u_max = np.max(T_u_map)
T_u_max_idx = np.unravel_index(np.argmax(T_u_map), T_u_map.shape)
T_u_max_conds = (
    ((2.0 - 0.5) / 100) * (T_u_max_idx[1] + 1) + 0.5,
    ((800 - 300) / 100) * (T_u_max_idx[0] + 1) + 300,
)
print(
    f"{'T_ad max for T_u sweep':<25}"
    + f"= {T_u_max:.2f}K     @ T_u = {T_u_max_conds[1]:.2f}K, ϕ = {T_u_max_conds[0]:.2f}"
)

p_map = cttools.equilibrium_map(phi_range, p_range_Pa, "p")
p_max = np.max(p_map)
p_max_idx = np.unravel_index(np.argmax(p_map), p_map.shape)
p_max_conds = (
    ((2.0 - 0.5) / 100) * (p_max_idx[1] + 1) + 0.5,
    ((20 - 1) / 100) * (p_max_idx[0] + 1) + 1,
)
print(
    f"{'T_ad max for p sweep':<25}"
    + f"= {p_max:.2f}K     @ p = {p_max_conds[1]:.2f}atm, ϕ = {p_max_conds[0]:.2f}"
)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle(r"Contour plots of $T_{ad}$ [K] for Sweeps over $\phi$, $T_u$, $p$")
ax1.set_title(r"Sweep over $\phi$ and $T_u$")
T_plot = ax1.contourf(phi_range, T_range, T_u_map, levels=100, cmap="plasma")
Isotherm = ax1.contour(
    phi_range,
    T_range,
    T_u_map,
    levels=[1800],
    colors="white",
    linewidths=1.5,
    linestyles="--",
)
ax1.set_xlabel(r"Equivalence Ratio $\phi$")
ax1.set_ylabel(r"Unburned Temperature $T_u$ [K]")
ax1.clabel(Isotherm, fmt="%d K")
fig.colorbar(T_plot)

ax2.set_title(r"Sweep over $\phi$ and $p$")
p_plot = ax2.contourf(phi_range, p_range_atm, p_map, levels=100, cmap="plasma")
ax2.set_xlabel(r"Equivalence Ratio $\phi$")
ax2.set_ylabel("Pressure [atm]")
fig.colorbar(p_plot)

fig.savefig(FIGURES_DIR / "00004_cantera_equilibrium_contours.png", bbox_inches="tight")
plt.show()
