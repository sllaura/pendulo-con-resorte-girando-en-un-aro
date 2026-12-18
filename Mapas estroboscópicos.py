import numpy as np
import matplotlib.pyplot as plt
from numba import njit, prange, set_num_threads, config

set_num_threads(min(8, config.NUMBA_NUM_THREADS))

# 1. Parametros fisicos

alpha = 0.5
K1 = 200
K2 = 2

g = 9.81
L0 = 1.0

om = np.sqrt(g/(L0*K2))

# 2. Condiciones iniciales

phi0_values = np.linspace(-np.pi, np.pi, 19, endpoint=False)
v0_values = np.linspace(-5, 5, 11)/om

l0 = 1.0
u0 = 0.0/(L0*om)

PH0, V0 = np.meshgrid(phi0_values, v0_values)

phi0_flat = PH0.ravel()
v0_flat = V0.ravel()
n_orbits = len(phi0_flat)

# 3. Parametros numericos

T = 2.0*np.pi
steps_per_T = 2500
dt = T/steps_per_T

Trans = 400
Nperiods = 2000

l_min = 1e-5

# 4. Ecuaciones de movimiento

@njit
def derivs_phys(y, alpha, K1, K2, l_min):

    phi, v, l, u, tau = y
    dy = np.empty(5, dtype=np.float64)

    if l <= l_min or not np.all(np.isfinite(y)):
        dy[:] = np.nan
        return dy

    dy[0] = v
    dy[1] = (-2*u*v + alpha*np.cos(phi-tau) - K2*np.sin(phi))/l
    dy[2] = u
    dy[3] = l*v**2 - K1*(l-1) + K2*np.cos(phi) + alpha*np.sin(phi-tau)
    dy[4] = 1.0

    return dy

# 5. Metodo Runge-Kutta de cuarto orden

@njit
def rk4_phys(y, h, alpha, K1, K2, l_min):

    k1 = derivs_phys(y, alpha, K1, K2, l_min)
    k2 = derivs_phys(y + 0.5*h*k1, alpha, K1, K2, l_min)
    k3 = derivs_phys(y + 0.5*h*k2, alpha, K1, K2, l_min)
    k4 = derivs_phys(y + h*k3, alpha, K1, K2, l_min)

    return y + (h/6.0)*(k1 + 2*k2 + 2*k3 + k4)

# 6. Calculo del mapa estroboscopico

@njit(parallel=True)
def compute_strobe(phi0_flat, v0_flat, l0, u0, alpha, K1, K2,
                   T, steps_per_T, Trans, Nperiods, l_min):

    n_orbits = len(phi0_flat)
    h = T/steps_per_T

    phi_sec = np.full((n_orbits, Nperiods), np.nan)
    v_sec = np.full((n_orbits, Nperiods), np.nan)
    valid_orbits = np.zeros(n_orbits, dtype=np.bool_)

    for i in prange(n_orbits):

        y = np.array([phi0_flat[i], v0_flat[i], l0, u0, 0.0])
        count = 0
        valid = True

        for p in range(Trans + Nperiods):

            for j in range(steps_per_T):

                y = rk4_phys(y, h, alpha, K1, K2, l_min)

                if not np.all(np.isfinite(y)) or y[2] <= l_min:
                    valid = False
                    break

            if not valid:
                break

            # Reducir el angulo al intervalo [-pi, pi)
            y[0] = (y[0] + np.pi) % (2*np.pi) - np.pi

            # Reiniciar la fase del forzamiento
            y[4] = 0.0

            # Registrar despues del transitorio
            if p >= Trans:
                phi_sec[i, count] = y[0]
                v_sec[i, count] = y[1]
                count += 1

        valid_orbits[i] = valid and count == Nperiods

    return phi_sec, v_sec, valid_orbits

# 7. Ejecucion

phi_strobe, v_strobe, ok = compute_strobe(
    phi0_flat, v0_flat, l0, u0, alpha, K1, K2,
    T, steps_per_T, Trans, Nperiods, l_min
)

# 8. Verificacion de resultados

print("K1:", K1)
print("K2:", K2)
print("Alpha:", alpha)
print("Paso temporal:", dt)
print("Pasos por periodo:", steps_per_T)
print("Orbitas totales:", n_orbits)
print("Orbitas completas:", np.sum(ok))
print("Orbitas descartadas:", np.sum(~ok))
print(f"Porcentaje descartado: {100*np.mean(~ok):.2f}%")

# 9. Desplazamiento del intervalo angular

phi_c = 0.0

phi_min = phi_c - np.pi
phi_max = phi_c + np.pi

phi_plot = (phi_strobe - phi_min) % (2*np.pi) + phi_min

# 10. Colores de las trayectorias

rng = np.random.default_rng(42)
colors = plt.cm.turbo(np.linspace(0, 1, n_orbits))
rng.shuffle(colors)

# 11. Mapa estroboscopico

fig, ax = plt.subplots(figsize=(7, 7))

for i in np.where(ok)[0]:
    ax.scatter(phi_plot[i], v_strobe[i], color=colors[i],
               s=0.3, alpha=0.85, linewidths=0, rasterized=True)

ax.set_xlabel(
    r"$\phi$",
    fontsize=16,
    math_fontfamily="stix"
)

ax.set_ylabel(
    r"$\dot{\phi}$",
    fontsize=16,
    math_fontfamily="stix"
)

ax.tick_params(
    axis="both",
    labelsize=12,
    direction="in",
    colors="black"
)

ax.set_xlim(phi_min, phi_max)
ax.set_box_aspect(1)

# Limites verticales opcionales
# ax.set_ylim(-8, 8)

# Parametros fisicos

parameters = (rf"$\kappa_1={K1:g}$" "\n"
              rf"$\kappa_2={K2:g}$" "\n"
              rf"$\alpha={alpha:g}$")

ax.text(
    0.03, 0.97,
    parameters,
    transform=ax.transAxes,
    fontsize=14,
    math_fontfamily="stix",
    color="black",
    va="top",
    ha="left"
)

ax.text(
    0.97, 0.97,
    r"$(b)$",
    transform=ax.transAxes,
    fontsize=14,
    math_fontfamily="stix",
    color="black",
    va="top",
    ha="right"
)

plt.tight_layout()

plt.savefig(f"MS_K1_{K1:g}_K2_{K2:g}_alpha_{alpha:g}.pdf",
            format="pdf", bbox_inches="tight", dpi=800)

plt.show()