import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from numba import njit, prange, set_num_threads
import numpy as np

set_num_threads(8)

# 1. Parametros fisicos y numericos unificados

alpha = 0.5
K2 = 0.1
delta = 0.1

# Condiciones iniciales

phi0 = 0.5
v0 = 0.0
l0 = 1.0
u0 = 0.0

# Parametros numericos

T = 2.0 * np.pi

transientSteps = 700
Nkeep = 200
nPeriods = transientSteps + Nkeep

delta0 = 1e-8

dt_target = 0.01
steps_per_T = int(np.ceil(T / dt_target))
dt = T / steps_per_T

l_min = 1e-8

# Parametro de bifurcacion

K1_min = 0.1
K1_max = 2.0

N = 1901

K1_values = np.linspace(K1_min, K1_max, N)


# 2. Sistema dinamico aumentado
# 4 variables fisicas + fase + 4 variacionales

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


# 3. Integracion conjunta:
# MLE (Benettin) + mapa estroboscopico

@njit(parallel=True)
def compute_fused_diagram(
        K1_arr, phi0, v0, l0, u0,
        alpha, K2, delta, T,
        nPeriods, transientSteps,
        steps_per_T, delta0, Nkeep):

    n = len(K1_arr)

    mle_res = np.full(n, np.nan)

    v_sec = np.full((Nkeep, n), np.nan)

    h = T / steps_per_T

    pert0 = delta0 / 2.0

    for idx in prange(n):

        K1 = K1_arr[idx]

        y = np.array([
            phi0, v0, l0, u0, 0.0,
            pert0, pert0, pert0, pert0
        ])

        sumLog = 0.0
        count = 0
        valid = True

        for i in range(nPeriods):

            for j in range(steps_per_T):

                y = rk4_step(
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

            # Norma de la perturbacion

            dist = np.sqrt(
                y[5]**2
                + y[6]**2
                + y[7]**2
                + y[8]**2
            )

            if not np.isfinite(dist) or dist <= 0.0:

                valid = False
                break

            # Registrar despues del transitorio

            if i >= transientSteps:

                sumLog += np.log(dist / delta0)

                # Punto estroboscopico cada periodo T

                if count < Nkeep:

                    v_sec[count, idx] = y[1]

                    count += 1

            # Renormalizacion de Benettin

            factor = delta0 / dist

            y[5] *= factor
            y[6] *= factor
            y[7] *= factor
            y[8] *= factor

            # Reducir phi al intervalo [-pi, pi]

            y[0] = (
                (y[0] + np.pi) % (2.0 * np.pi)
            ) - np.pi

            # Reducir la fase al intervalo [0, 2*pi)

            y[4] = y[4] % (2.0 * np.pi)

        if valid and count == Nkeep:

            mle_res[idx] = sumLog / (
                (nPeriods - transientSteps) * T
            )

        else:

            v_sec[:, idx] = np.nan

    return mle_res, v_sec


mle_vals, v_sec = compute_fused_diagram(
    K1_values,
    phi0, v0, l0, u0,
    alpha, K2, delta, T,
    nPeriods, transientSteps,
    steps_per_T, delta0, Nkeep
)


# 4. Verificacion de resultados

valid = np.isfinite(mle_vals)

print("Total de trayectorias:", N)

print("Trayectorias validas:",
      np.sum(valid))

print("Trayectorias invalidas:",
      np.sum(~valid))

print("Porcentaje de trayectorias invalidas:",
      100 * np.sum(~valid) / N)

print("Paso temporal:", dt)

if not np.any(valid):

    raise ValueError(
        "No se obtuvieron trayectorias validas."
    )

print("MLE minimo:", np.min(mle_vals[valid]))

print("MLE maximo:", np.max(mle_vals[valid]))


# 5. Preparar datos y ordenar por MLE
# para que el caos resalte nitidamente

K_grid = np.tile(K1_values, (Nkeep, 1))

MLE_grid = np.tile(mle_vals, (Nkeep, 1))

ok = np.isfinite(v_sec) & np.isfinite(MLE_grid)

x_pts = K_grid[ok]

y_pts = v_sec[ok]

c_pts = MLE_grid[ok]

order = np.argsort(c_pts)

x_pts = x_pts[order]
y_pts = y_pts[order]
c_pts = c_pts[order]

# Escala de colores incluyendo exponentes negativos

vmin = np.min(mle_vals[valid])

vmax = np.max(mle_vals[valid])

if vmax == vmin:
    vmax = vmin + 1e-12


# 6. Grafica fusionada estilo BifPARR

fig, ax = plt.subplots(figsize=(8, 6))

norm = Normalize(
    vmin=vmin,
    vmax=vmax,
    clip=True
)

sc = ax.scatter(
    x_pts,
    y_pts,
    c=c_pts,
    s=0.35,
    cmap="rainbow",
    norm=norm,
    linewidths=0,
    rasterized=True
)

ax.set_xlabel(
    r"$K_1$", fontsize=16,
    math_fontfamily="stix"
)

ax.set_ylabel(
    r"$\dot{\phi}$", fontsize=16,
    math_fontfamily="stix"
)

ax.tick_params(
    axis="both",
    labelsize=12,
    colors="black"
)

ax.set_xlim(K1_min, K1_max)

ax.set_xticks([
    0.1, 0.5, 1.0, 1.5, 2.0
])

# Parametros dentro de las esquinas superiores

ax.text(
    0.03, 0.97,
    rf"$\alpha={alpha:g},\ K_2={K2:g}$",
    transform=ax.transAxes,
    ha="left", va="top",
    fontsize=14,
    math_fontfamily="stix",
    color="black"
)

ax.text(
    0.97, 0.97,
    rf"$\delta={delta:g}$",
    transform=ax.transAxes,
    ha="right", va="top",
    fontsize=14,
    math_fontfamily="stix",
    color="black"
)

# Barra de color horizontal superior

cbar = fig.colorbar(
    sc,
    ax=ax,
    orientation="horizontal",
    location="top",
    fraction=0.045,
    pad=0.04,
    shrink=1.0,
    aspect=35
)

# Valores minimo y maximo de la barra

ticks = cbar.get_ticks()

ticks = ticks[
    (ticks > vmin + 0.005) &
    (ticks < vmax - 0.005)
]

ticks = np.concatenate(
    ([vmin], ticks, [vmax])
)

cbar.set_ticks(ticks)

cbar.set_ticklabels([
    f"{tick:.3f}" if i == 0 or i == len(ticks)-1
    else f"{tick:.2f}"
    for i, tick in enumerate(ticks)
])

cbar.ax.text(
    -0.02, 0.5,
    r"$\lambda_{\max}$",
    transform=cbar.ax.transAxes,
    fontsize=16,
    math_fontfamily="stix",
    va="center",
    ha="right",
    color="black"
)

cbar.ax.xaxis.set_ticks_position("top")

cbar.ax.tick_params(
    axis="x",
    labelsize=12,
    colors="black"
)

ax.set_box_aspect(0.65)

plt.tight_layout()

plt.savefig(
    "Bifurcacion_MLE_fusionado.pdf",
    format="pdf",
    bbox_inches="tight",
    dpi=800
)

plt.show()