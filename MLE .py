import matplotlib.pyplot as plt
from numba import njit, prange, set_num_threads
import numpy as np

set_num_threads(8)

# 1. Parametros fijos

alpha = 0.5
K2 = 0.1
delta = 0.1

# 2. Condiciones iniciales

phi0 = 0.5
v0 = 0.0
l0 = 1.0
u0 = 0.0

# 3. Parametros del metodo numerico

T = 2 * np.pi

transientSteps = 150
Nkeep = 200
nPeriods = transientSteps + Nkeep

delta0 = 1e-8

dt_target = 0.01
steps_per_T = int(np.ceil(T / dt_target))

l_min = 1e-8

# 4. Parametro de bifurcacion: K1

K1_min = 0.1
K1_max = 2.0
N = 1901

K1_values = np.linspace(K1_min, K1_max, N)


# 5. Dinamica del sistema y ecuaciones variacionales

@njit
def derivatives(y, alpha, K1, K2, delta):

    phi, v, l, u, tau, dphi, dv, dl, du = y

    dy = np.empty(9, dtype=np.float64)

    if l <= l_min or not np.all(np.isfinite(y)):
        dy[:] = np.nan
        return dy

    # Elementos de la matriz jacobiana

    J21 = (
        -alpha * np.sin(phi - tau)
        - K2 * np.cos(phi)
    ) / l

    J22 = -2.0 * u / l - delta

    J23 = (
        2.0 * u * v
        - alpha * np.cos(phi - tau)
        + K2 * np.sin(phi)
    ) / l**2

    J24 = -2.0 * v / l

    J41 = (
        -K2 * np.sin(phi)
        + alpha * np.cos(phi - tau)
    )

    J42 = 2.0 * l * v

    J43 = v**2 - K1

    J44 = -delta

    # Ecuaciones de movimiento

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

    # Ecuaciones variacionales

    dy[5] = dv

    dy[6] = (
        J21 * dphi
        + J22 * dv
        + J23 * dl
        + J24 * du
    )

    dy[7] = du

    dy[8] = (
        J41 * dphi
        + J42 * dv
        + J43 * dl
        + J44 * du
    )

    return dy


# 6. Metodo Runge-Kutta de cuarto orden

@njit
def rk4_step(y, h, alpha, K1, K2, delta):

    k1 = derivatives(
        y, alpha, K1, K2, delta
    )

    k2 = derivatives(
        y + 0.5 * h * k1,
        alpha, K1, K2, delta
    )

    k3 = derivatives(
        y + 0.5 * h * k2,
        alpha, K1, K2, delta
    )

    k4 = derivatives(
        y + h * k3,
        alpha, K1, K2, delta
    )

    return y + (h / 6.0) * (
        k1 + 2*k2 + 2*k3 + k4
    )


# 7. Exponente maximo de Lyapunov

@njit
def MLE(phi0, v0, l0, u0, alpha, K1, K2,
        delta, T, nPeriods, transientSteps,
        steps_per_T, delta0):

    h = T / steps_per_T

    pert0 = delta0 / 2.0

    y = np.array([
        phi0, v0, l0, u0, 0.0,
        pert0, pert0, pert0, pert0
    ])

    sumLog = 0.0

    for i in range(nPeriods):

        for j in range(steps_per_T):

            y = rk4_step(
                y, h, alpha, K1, K2, delta
            )

            # Descartar trayectorias invalidas

            if not np.all(np.isfinite(y)):
                return np.nan

            if y[2] <= l_min:
                return np.nan

        # Norma de la perturbacion

        dist = np.sqrt(
            y[5]**2
            + y[6]**2
            + y[7]**2
            + y[8]**2
        )

        if not np.isfinite(dist) or dist <= 0:
            return np.nan

        # Acumulacion despues del transitorio

        if i >= transientSteps:

            sumLog += np.log(dist / delta0)

        # Renormalizacion de la perturbacion

        factor = delta0 / dist

        y[5] *= factor
        y[6] *= factor
        y[7] *= factor
        y[8] *= factor

        # Reducir phi al intervalo [-pi, pi]

        y[0] = (
            (y[0] + np.pi) % (2 * np.pi)
        ) - np.pi

        # Reducir la fase al intervalo [0, 2*pi)

        y[4] = y[4] % (2 * np.pi)

    return sumLog / (
        (nPeriods - transientSteps) * T
    )


# 8. Barrido del parametro K1

@njit(parallel=True)
def sweep_K1(K1_arr, phi0, v0, l0, u0,
             alpha, K2, delta, T, nPeriods,
             transientSteps, steps_per_T, delta0):

    n = len(K1_arr)

    res = np.empty(n, dtype=np.float64)

    for i in prange(n):

        res[i] = MLE(
            phi0, v0, l0, u0,
            alpha, K1_arr[i], K2, delta,
            T, nPeriods, transientSteps,
            steps_per_T, delta0
        )

    return res


mle_curve = sweep_K1(
    K1_values,
    phi0, v0, l0, u0,
    alpha, K2, delta,
    T, nPeriods, transientSteps,
    steps_per_T, delta0
)


# 9. Verificacion de resultados

valid = np.isfinite(mle_curve)

print("Total de trayectorias:", N)

print("Trayectorias validas:",
      np.sum(valid))

print("Trayectorias invalidas:",
      np.sum(~valid))

print("Porcentaje de trayectorias invalidas:",
      100 * np.sum(~valid) / N)

print("Paso temporal:", T / steps_per_T)

if not np.any(valid):

    raise ValueError(
        "No se obtuvieron trayectorias validas."
    )


# 10. Grafica del exponente maximo de Lyapunov

fig, ax = plt.subplots(figsize=(8, 4.6))

ax.plot(
    K1_values,
    mle_curve,
    color="dodgerblue",
    lw=1.2
)

ax.axhline(
    0.0,
    color="crimson",
    ls="--",
    lw=0.9,
    label=r"$\lambda_{\max}=0$"
)

ax.set_xlabel(r"$K_1$", fontsize=16)

ax.set_ylabel(r"$\lambda_{\max}$", fontsize=16)

ax.tick_params(
    axis="both",
    labelsize=13,
    direction="in"
)

ax.set_xlim(K1_min, K1_max)

# Etiquetas fuera del cuadro de la grafica

ax.text(
    0.0, 1.03,
    rf"$\alpha={alpha:g},\ K_2={K2:g},"
    rf"\ \delta={delta:g}$",
    transform=ax.transAxes,
    fontsize=13,
    va="bottom",
    ha="left"
)

ax.legend(
    loc="lower right",
    bbox_to_anchor=(1.0, 1.01),
    fontsize=11,
    frameon=False
)

plt.tight_layout()

plt.savefig(
    "Exponente_Maximo_Lyapunov.pdf",
    format="pdf",
    bbox_inches="tight",
    dpi=800
)

plt.show()