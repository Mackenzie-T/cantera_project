import ct_utils.free_flame as fflame
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from ct_utils.styles import apply_style
import cantera as ct
from scipy.optimize import curve_fit

FIGURES_DIR = Path(__file__).resolve().parents[1] / "figures"
apply_style()

phi = 1
p = 101325

flame = fflame.solve_free_flame(phi)

# ========== Task 1 ===========
# %%

gas = flame.gas

T_x = flame.T
T_u = T_x[0]
T_b = T_x[-1]

x_mm = flame.grid * 1e3  # m → mm

fig, axes = plt.subplots(4, 1, figsize=(7, 8), sharex=True)

# Panel 1: Temperature
axes[0].set_title(r"Flame Temperture $T(x)$")
axes[0].plot(x_mm, flame.T, label=r"$T(x)$")
axes[0].set_ylabel("Temperature  [K]")
axes[0].axhline(T_u, color="black", ls="--", label=r"$T_u$")
axes[0].axhline(T_b, color="#A4A4A4", ls="--", label=r"$T_b$")
axes[0].legend()


# Panel 2, 3: Species
axes[1].set_title(r"Species Mass Fraction $Y(x)$")
for sp in ["H2", "O2", "H2O"]:
    axes[1].plot(x_mm, flame.Y[gas.species_index(sp)], label=sp)
axes[1].set_ylabel("Mass fraction  [–]")
axes[1].legend(fontsize=8)

for sp in ["OH", "H"]:
    axes[2].plot(x_mm, flame.Y[gas.species_index(sp)], label=sp)
axes[2].set_ylabel("Mass fraction  [–]")
axes[2].legend(fontsize=8)


# Panel 3: Heat release rate
axes[3].set_title(r"Heat Release Rate $HRR(x)$")
axes[3].plot(x_mm, flame.heat_release_rate / 1e6)
axes[3].set_ylabel("HRR  [MW m$^{-3}$]")
axes[3].set_xlabel("Position  [mm]")

fig.tight_layout()
fig.savefig(
    FIGURES_DIR / "00006_cantera_free_flame_T(x)_Y(x)_HRR(x)", bbox_inches="tight"
)

# ========== Task 2 ===========
# %%

# Equilibrium reference
gas_eq = ct.Solution("h2o2.yaml")
gas_eq.set_equivalence_ratio(1.0, "H2", "O2:1, N2:3.76")
gas_eq.TP = 300, ct.one_atm
gas_eq.equilibrate("HP")

print(f"T_eq  = {gas_eq.T:.1f} K")
print(f"T_b   = {T_b:.1f} K")
print(f"Error = {abs(T_b - gas_eq.T) / gas_eq.T * 100:.2f} %")

major_sepcies = ["H2", "O2", "H2O", "OH", "H"]
fig, axes = plt.subplots(1, 2, figsize=(10, 6), sharey=True)

Y_i_sim = []
Y_i_eqm = []
for sp in major_sepcies:
    Y_i_sim.append(flame.Y[gas.species_index(sp)][-1])
    Y_i_eqm.append(gas.Y[gas.species_index(sp)])

axes[0].set_title("Burned Gas Flame Mass Fractions Y")
axes[0].set_ylabel("Mass fraction  [–]")
axes[0].bar(major_sepcies, Y_i_sim)

axes[1].set_title("Burned Gas Flame Mass Fractions Y")
axes[1].bar(major_sepcies, Y_i_eqm)

fig.tight_layout()
fig.savefig(
    FIGURES_DIR / "00007_cantera_burned_gas_vs_equlilibrium_species",
    bbox_inches="tight",
)


# ========== Task 3 ===========
# %%
flame_ma = fflame.solve_free_flame(phi=1.0, transport="mixture-averaged")
flame_le = fflame.solve_free_flame(phi=1.0, transport="unity-Lewis-number")

print(
    f"MixAvg:  S_L = {fflame.flame_speed(flame_ma) * 100:.2f} cm/s,  "
    f"delta_L = {fflame.flame_thickness(flame_ma) * 1e3:.3f} mm"
)
print(
    f"Le = 1:  S_L = {fflame.flame_speed(flame_le) * 100:.2f} cm/s,  "
    f"delta_L = {fflame.flame_thickness(flame_le) * 1e3:.3f} mm"
)

# %%

Z_ma = fflame.bilger_mixture_fraction(flame_ma)
T_ma = flame_ma.T
Z_le = fflame.bilger_mixture_fraction(flame_le)
T_le = flame_le.T
s = gas.stoich_air_fuel_ratio("H2", "O2:1, N2:3.76")
Z_st = 1 / (1 + s)

# shift
T_mid_ma = T_ma[0] + (T_ma[-1] - T_ma[0]) / 2
T_mid_le = T_le[0] + (T_le[-1] - T_le[0]) / 2

x_ma = flame_ma.grid * 1e3
x_le = flame_le.grid * 1e3

idx_ma = np.argmin(np.abs(T_ma - T_mid_ma))
idx_le = np.argmin(np.abs(T_le - T_mid_le))

x_ma = x_ma - x_ma[idx_ma]
x_le = x_le - x_le[idx_le]


fig, ax = plt.subplots(figsize=(6, 3))
ax.set_title(r"Flame Tempersture $T(x)$ for differing transport models")
ax.plot(x_ma, T_ma, label="Mixture-averaged")
ax.plot(x_le, T_le, label="Unity Lewis")
ax.set_xlabel("Position  [mm]")
ax.set_ylabel("Flame Temperature $T$  [K]")
ax.legend()
fig.tight_layout()
fig.savefig(
    FIGURES_DIR / "00008_cantera_T(x)_for_ma_and_le_Transport", bbox_inches="tight"
)


fig, ax = plt.subplots(figsize=(6, 3))
ax.set_title(r"Mixture Fraction $Z(x)$ for differing transport models")
ax.plot(flame_ma.grid * 1e3, Z_ma, label="Mixture-averaged")
ax.plot(flame_le.grid * 1e3, Z_le, label="Unity Lewis")
ax.axhline(Z_st, ls="--", color="gray", lw=0.8, label=f"$Z_{{st}}$ = {Z_st:.3f}")
ax.set_xlabel("Position  [mm]")
ax.set_ylabel("Mixture fraction  $Z$  [–]")
ax.legend()
fig.tight_layout()
fig.savefig(
    FIGURES_DIR / "00009_cantera_Z(x)_for_ma_and_le_Transport", bbox_inches="tight"
)

# ========== Task 4 ===========
# %%
phi_range = np.linspace(0.4, 2.5, 100)

flames_ma = fflame.flame_sweep_phi(phi_range, transport="mixture-averaged")
flames_le = fflame.flame_sweep_phi(phi_range, transport="unity-Lewis-number")

d_Ls_ma = fflame.flame_thickness_sweep(flames_ma)
S_Ls_ma = fflame.flame_speed_sweep(flames_ma)

d_Ls_le = fflame.flame_thickness_sweep(flames_le)
S_Ls_le = fflame.flame_speed_sweep(flames_le)

# %%

fig, axes = plt.subplots(3, 1, figsize=(7, 9), sharex=True)

axes[0].set_title(r"Flame Thickness as a Function of Equivalnce Ratio $\delta_L(\phi)$")
axes[0].plot(phi_range, d_Ls_ma * 1e3, label="mixture-averaged transport")
axes[0].plot(phi_range, d_Ls_le * 1e3, label="unity-Lewis-number transport", ls="--")
axes[0].set_ylabel(r"$\delta_L$ [mm]")
axes[0].legend()

axes[1].set_title(r"Flame Speed as a Function of Equivalnce Ratio $S_L(\phi)$")
axes[1].plot(phi_range, S_Ls_ma, label="mixture-averaged transport")
axes[1].plot(phi_range, S_Ls_le, label="unity-Lewis-number transport", ls="--")
axes[1].set_ylabel(r"$S_L$ [m/s]")
axes[1].legend()

axes[2].set_title(r"$(\delta_L \times S_L)(\phi)$")
axes[2].plot(phi_range, S_Ls_ma * d_Ls_ma, label="mixture-averaged transport")
axes[2].plot(
    phi_range, S_Ls_le * d_Ls_le, label="unity-Lewis-number transport", ls="--"
)
axes[2].set_ylabel(r"$\delta_L \times S_L$ [$m^2/s$]")
axes[2].legend()
axes[2].set_xlabel(r"$\phi$ [-]")

fig.tight_layout()
fig.savefig(
    FIGURES_DIR / "00010_cantera_phi_sweep_for_delta_L_and_S_L", bbox_inches="tight"
)

# ========== Task 5 ===========
# %%
p_range = ct.one_atm * np.linspace(1, 20, 100)
T_u_range = np.linspace(300, 700, 100)

flames_p = fflame.flame_sweep_p(p_range)
flames_T_u = fflame.flame_sweep_T_u(T_u_range)

d_Ls_p = fflame.flame_thickness_sweep(flames_p)
S_Ls_p = fflame.flame_speed_sweep(flames_p)

d_Ls_T_u = fflame.flame_thickness_sweep(flames_T_u)
S_Ls_T_u = fflame.flame_speed_sweep(flames_T_u)

# %%


def pwr_law(x, a, b):
    return a * np.power(x, b)


p_consts, p_cov = curve_fit(pwr_law, p_range, S_Ls_p)

a_p, n_p = p_consts
p_fit = pwr_law(p_range, a_p, n_p)

T_u_consts, T_u_cov = curve_fit(pwr_law, T_u_range, S_Ls_T_u)

a_T_u, n_T_u = T_u_consts
T_u_fit = pwr_law(T_u_range, a_T_u, n_T_u)

# %%

fig, axes = plt.subplots(2, 1, figsize=(7, 6), sharex=True)

axes[0].set_title(r"Flame Thickness as a Function of Pressure $\delta_L(p)$")
axes[0].plot(p_range, d_Ls_p * 1e3)
axes[0].set_xscale("log")
axes[0].set_ylabel(r"$\delta_L$ [mm]")

axes[1].set_title(r"Flame Speed as a Function of Pressure $S_L(p)$")
axes[1].plot(p_range, S_Ls_p, label="Solver Speed")
axes[1].plot(
    p_range,
    p_fit,
    linestyle="--",
    label=f"Pwr Law Fit With n={n_p:.1f}",
)
axes[1].set_ylabel(r"$S_L$ [m/s]")
axes[1].set_xlabel(r"Pressure [Pa]")
axes[1].legend()

fig.tight_layout()
fig.savefig(
    FIGURES_DIR / "00011_cantera_p_sweep_for_delta_L_and_S_L", bbox_inches="tight"
)


fig, axes = plt.subplots(2, 1, figsize=(7, 6), sharex=True)

axes[0].set_title(
    r"Flame Thickness as a Function of Unburned Temperature $\delta_L(T_u)$"
)
axes[0].plot(T_u_range, d_Ls_T_u * 1e3)
axes[0].set_xscale("log")
axes[0].set_ylabel(r"$\delta_L$ [mm]")

axes[1].set_title(r"Flame Speed as a Function of Unburned Temperature $S_L(T_u)$")
axes[1].plot(T_u_range, S_Ls_T_u, label="Solver Speed")
axes[1].plot(
    T_u_range,
    T_u_fit,
    linestyle="--",
    label=f"Pwr Law Fit With n={n_T_u:.1f}",
)
axes[1].set_xscale("log")
axes[1].set_ylabel(r"$S_L$ [m/s]")
axes[1].set_xlabel(r"$T_u$ [K]")
axes[1].legend()

fig.tight_layout()
fig.savefig(
    FIGURES_DIR / "00012_cantera_T_u_sweep_for_delta_L_and_S_L", bbox_inches="tight"
)
