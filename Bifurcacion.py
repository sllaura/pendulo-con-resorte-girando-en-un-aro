import matplotlib.pyplot as plt
from numba import njit, prange, set_num_threads
import numpy as np

set_num_threads(8)

# 1. Mismos parametros fisicos y numericos que MLE.py

alpha = 0.5
K2 = 0.1
delta = 0.1

# Condiciones iniciales

phi0 = 0.5
v0 = 0.0
l0 = 1.0
u0 = 0.0

# Parametros numericos

T = 2 * np.pi

dt_target = 0.01
steps_per_T = int(np.ceil(T / dt_target))
dt = T / steps_per_T

transientSteps = 150
Nkeep = 200
nPeriods = transientSteps + Nkeep

l_min = 1e-8

# Parametro de bifurcacion

K1_min = 0.1
K1_max = 2.0
N = 1901

K1_values = np.linspace(K1_min, K1_max, N)


# 2. Mismas ecuaciones de movimiento que MLE.py

@njit
def derivs_phys(y, alpha, K1, K2, delta):

    phi, v, l, u, tau = y

    dy = np.empty(5, dtype=np.float64)

    if l <= l_min or not np.all(np.isfinite(y)):
        dy[:] = np.nan
        return dy

    dy[0] = v

    dy[1] = (
        -2.0 * u * v
        + alpha * np.cos(phi - tau)
        - K2 * np.sin(phi)
    ) / l - delta * v

    dy[2] = u

    dy[3] = (
        l * v**2
        - K1 * (l - 1.0)
        + K2 * np.cos(phi)
        + alpha * np.sin(phi - tau)
        - delta * u
    )

    dy[4] = 1.0

    return dy


@njit
def rk4_phys(y, h, alpha, K1, K2, delta):

    k1 = derivs_phys(
        y, alpha, K1, K2, delta
    )

    k2 = derivs_phys(
        y + 0.5 * h * k1,
        alpha, K1, K2, delta
    )

    k3 = derivs_phys(
        y + 0.5 * h * k2,
        alpha, K1, K2, delta
    )

    k4 = derivs_phys(
        y + h * k3,
        alpha, K1, K2, delta
    )

    return y + (h / 6.0) * (
        k1 + 2.0 * k2 + 2.0 * k3 + k4
    )


# 3. Seccion estroboscopica cada T = 2*pi

@njit(parallel=True)
def compute_bifurcation(
        K1_arr, phi0, v0, l0, u0,
        alpha, K2, delta, T,
        nPeriods, transientSteps,
        steps_per_T, Nkeep):

    n = len(K1_arr)

    phi_sec = np.full((Nkeep, n), np.nan)
    v_sec = np.full((Nkeep, n), np.nan)

    h = T / steps_per_T

    for i in prange(n):

        K1 = K1_arr[i]

        y = np.array([
            phi0, v0, l0, u0, 0.0
        ])

        count = 0
        valid = True

        for period in range(nPeriods):

            for step in range(steps_per_T):

                y = rk4_phys(
                    y, h, alpha, K1, K2, delta
                )

                # Identificar trayectorias invalidas

                if (
                    not np.all(np.isfinite(y))
                    or y[2] <= l_min
                ):
                    valid = False
                    break

            if not valid:
                break

            # Reducir phi al intervalo [-pi, pi]

            y[0] = (
                (y[0] + np.pi) % (2.0 * np.pi)
            ) - np.pi

            # Reducir la fase al intervalo [0, 2*pi)

            y[4] = y[4] % (2.0 * np.pi)

            # Guardar puntos despues del transitorio

            if period >= transientSteps and count < Nkeep:

                phi_sec[count, i] = y[0]
                v_sec[count, i] = y[1]

                count += 1

        # Descartar completamente trayectorias invalidas

        if not valid or count != Nkeep:

            phi_sec[:, i] = np.nan
            v_sec[:, i] = np.nan

    return phi_sec, v_sec


phi_sec, v_sec = compute_bifurcation(
    K1_values,
    phi0, v0, l0, u0,
    alpha, K2, delta, T,
    nPeriods, transientSteps,
    steps_per_T, Nkeep
)


# 4. Verificacion de resultados

K_grid = np.tile(K1_values, (Nkeep, 1))

valid_orbits = (
    np.all(np.isfinite(phi_sec), axis=0)
    & np.all(np.isfinite(v_sec), axis=0)
)

ok = (
    np.isfinite(phi_sec)
    & np.isfinite(v_sec)
    & valid_orbits[np.newaxis, :]
)

print("Total de trayectorias:", N)

print("Trayectorias validas:",
      np.sum(valid_orbits))

print("Trayectorias invalidas:",
      np.sum(~valid_orbits))

print("Porcentaje de trayectorias invalidas:",
      100 * np.sum(~valid_orbits) / N)

print("Paso temporal:", dt)

if not np.any(valid_orbits):

    raise ValueError(
        "No se obtuvieron trayectorias validas."
    )


# 5. Grafica de bifurcacion con el mismo eje X que MLE.py

fig, ax = plt.subplots(figsize=(8, 4.6))

ax.scatter(
    K_grid[ok],
    v_sec[ok],
    s=0.4,
    color="dodgerblue",
    linewidths=0,
    rasterized=True
)

ax.set_xlabel(r"$K_1$", fontsize=16)

ax.set_ylabel(r"$\dot{\phi}$", fontsize=16)

ax.tick_params(
    axis="both",
    labelsize=13,
    direction="in"
)

ax.set_xlim(K1_min, K1_max)

ax.text(
    0.0, 1.03,
    rf"$\alpha={alpha:g},\ K_2={K2:g},"
    rf"\ \delta={delta:g}$",
    transform=ax.transAxes,
    fontsize=13,
    va="bottom",
    ha="left"
)

plt.tight_layout()

plt.savefig(
    "Bifurcacion_K1_amortiguada.pdf",
    format="pdf",
    bbox_inches="tight",
    dpi=800
)

plt.show()