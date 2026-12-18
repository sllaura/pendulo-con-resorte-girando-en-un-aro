import matplotlib.pyplot as plt
from numba import njit, prange, set_num_threads
import numpy as np

set_num_threads(8)

# 1. Parametros fisicos

alpha = 0.5
K1 = 1.288
K2 = 0.1
delta = 0.1

# 2. Condiciones iniciales

phi0 = 0.5
v0 = 0.0
l0 = 1.0
u0 = 0.0

# 3. Parametros numericos

T = 2.0 * np.pi

dt_target = 0.005
steps_per_T = int(np.ceil(T / dt_target))
dt = T / steps_per_T

Trans_atractor = 500
Nperiods_atractor = 500000

l_min = 1e-8

# 4. Ecuaciones de movimiento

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

# 5. Metodo Runge-Kutta de cuarto orden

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
        k1 + 2*k2 + 2*k3 + k4
    )

# 6. Calculo del atractor estroboscopico

@njit
def compute_attractor(
        phi0, v0, l0, u0,
        alpha, K1, K2, delta,
        T, steps_per_T,
        Trans, Nperiods):

    h = T / steps_per_T

    y = np.array([
        phi0, v0, l0, u0, 0.0
    ])

    phi_sec = np.full(Nperiods, np.nan)

    v_sec = np.full(Nperiods, np.nan)

    l_sec = np.full(Nperiods, np.nan)

    count = 0

    for i in range(Trans + Nperiods):

        for j in range(steps_per_T):

            y = rk4_phys(
                y, h, alpha, K1, K2, delta
            )

            # Identificar trayectorias invalidas

            if (
                not np.all(np.isfinite(y))
                or y[2] <= l_min
            ):
                return phi_sec, v_sec, l_sec

        # Reducir phi al intervalo [-pi, pi)

        y[0] = (
            (y[0] + np.pi) % (2.0 * np.pi)
        ) - np.pi

        # Reducir la fase al intervalo [0, 2*pi)

        y[4] = y[4] % (2.0 * np.pi)

        # Registrar puntos despues del transitorio

        if i >= Trans:

            phi_sec[count] = y[0]

            v_sec[count] = y[1]

            l_sec[count] = y[2]

            count += 1

    return phi_sec, v_sec, l_sec

phi_atractor, v_atractor, l_atractor = compute_attractor(
    phi0, v0, l0, u0,
    alpha, K1, K2, delta,
    T, steps_per_T,
    Trans_atractor,
    Nperiods_atractor
)

# 7. Verificacion de resultados

ok = (
    np.isfinite(phi_atractor)
    & np.isfinite(v_atractor)
    & np.isfinite(l_atractor)
)

print("K1 seleccionado:", K1)

print("Amortiguamiento:", delta)

print("Paso temporal:", dt)

print("Pasos por periodo:", steps_per_T)

print("Periodos transitorios:", Trans_atractor)

print("Puntos solicitados:", Nperiods_atractor)

print("Puntos validos:", np.sum(ok))

if np.sum(ok) != Nperiods_atractor:

    raise ValueError(
        "La trayectoria del atractor no se completo. "
        "Revisar el paso temporal y la longitud l."
    )

# Valores extremos de la longitud

l_color_min = np.min(l_atractor[ok])
l_color_max = np.max(l_atractor[ok])

print("Longitud minima:", l_color_min)
print("Longitud maxima:", l_color_max)

# 8. Desplazamiento del intervalo angular

phi_min = -4.0

phi_max = phi_min + 2*np.pi

phi_plot = (
    (phi_atractor - phi_min) % (2*np.pi)
) + phi_min

# 9. Grafica del atractor

fig, ax = plt.subplots(figsize=(7, 7))

sc = ax.scatter(
    phi_plot[ok],
    v_atractor[ok],
    c=l_atractor[ok],
    cmap="turbo",
    s=0.75,
    alpha=1.0,
    linewidths=0,
    rasterized=True
)

ax.set_xlabel(
    r"$\phi$", fontsize=16,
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

ax.set_xlim(phi_min, phi_max)

ax.set_xticks([
    -4, -3, -2, -1, 0, 1, 2
])

ax.set_box_aspect(1)

# Parametros en las esquinas superiores

ax.text(
    0.03, 0.97,
    rf"$K_1={K1:.3f}$",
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

# 10. Barra de colores horizontal superior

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

# Incluir los valores minimo y maximo

ticks = cbar.get_ticks()

margin_ticks = 0.05 * (
    l_color_max - l_color_min
)

ticks = ticks[
    (ticks > l_color_min + margin_ticks) &
    (ticks < l_color_max - margin_ticks)
]

ticks = np.unique(
    np.concatenate(
        ([l_color_min], ticks, [l_color_max])
    )
)

cbar.set_ticks(ticks)

cbar.set_ticklabels([
    f"{tick:.3f}" if i == 0 or i == len(ticks)-1
    else f"{tick:.2f}"
    for i, tick in enumerate(ticks)
])

# Etiqueta de la longitud adimensional

cbar.ax.text(
    -0.03, 0.5,
    r"$l$",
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

# 11. Guardar figura

plt.tight_layout()

plt.savefig(
    "Atractor_amortiguado.pdf",
    format="pdf",
    bbox_inches="tight",
    dpi=800
)

plt.show()