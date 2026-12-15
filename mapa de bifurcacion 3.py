import numpy as np
from numpy import sin, cos, pi
import matplotlib.pyplot as plt

# 1. Parametros del sistema

alpha = 0.5
K2 = 0.1
delta = 0.1

# 2. Condiciones iniciales

phi0 = 0.5
v0 = 0.0
l0 = 1.0
u0 = 0.0

# 3. Parametro de bifurcacion: K1

K1_min = 0.1
K1_max = 2.0

N = 1901

K1_values = np.linspace(K1_min, K1_max, N)

# Estado inicial: 4 bloques [phi, v, l, u]

y = np.concatenate([
    np.full(N, phi0),
    np.full(N, v0),
    np.full(N, l0),
    np.full(N, u0)
])

# 4. Parametros del metodo numerico

T = 2*pi

dt_target = 0.01

steps_per_T = int(np.ceil(T/dt_target))

dt = T/steps_per_T

Trans = 150
Nkeep = 200

l_min = 1e-8


# 5. Dinamica del sistema con amortiguamiento

def dyn(t, y):

    phi = y[:N]
    v = y[N:2*N]
    l = y[2*N:3*N]
    u = y[3*N:]

    # Identificar trayectorias validas

    valid = (
        (l > l_min)
        & np.isfinite(phi)
        & np.isfinite(v)
        & np.isfinite(l)
        & np.isfinite(u)
    )

    dphi = np.full(N, np.nan)
    dv = np.full(N, np.nan)
    dl = np.full(N, np.nan)
    du = np.full(N, np.nan)

    with np.errstate(
        divide='ignore',
        invalid='ignore',
        over='ignore'
    ):

        dphi[valid] = v[valid]

        dv[valid] = (
            -2*u[valid]*v[valid]
            + alpha*cos(phi[valid] - t)
            - K2*sin(phi[valid])
        ) / l[valid] - delta*v[valid]

        dl[valid] = u[valid]

        du[valid] = (
            l[valid]*v[valid]**2
            - K1_values[valid]*(l[valid] - 1)
            + K2*cos(phi[valid])
            + alpha*sin(phi[valid] - t)
            - delta*u[valid]
        )

    return np.concatenate([dphi, dv, dl, du])


# 6. Metodo Runge-Kutta de cuarto orden

def rk4(f, t, y, h):

    with np.errstate(
        divide='ignore',
        invalid='ignore',
        over='ignore'
    ):

        k1 = h*f(t, y)

        k2 = h*f(t + h/2, y + k1/2)

        k3 = h*f(t + h/2, y + k2/2)

        k4 = h*f(t + h, y + k3)

        return y + (k1 + 2*k2 + 2*k3 + k4)/6


# 7. Almacenamiento de puntos estroboscopicos

phi_sec = np.full((Nkeep, N), np.nan)

v_sec = np.full((Nkeep, N), np.nan)

save_index = 0

total_periods = Trans + Nkeep

total_steps = total_periods*steps_per_T


# 8. Integracion

for step in range(total_steps):

    t = step*dt

    y = rk4(dyn, t, y, dt)

    states = y.reshape(4, N)

    # Identificar trayectorias invalidas

    invalid = (
        (states[2] <= l_min)
        | ~np.all(np.isfinite(states), axis=0)
    )

    states[:, invalid] = np.nan

    # Muestreo cada periodo T

    if (step + 1) % steps_per_T == 0:

        completed_period = (step + 1)//steps_per_T

        # Reducir phi al intervalo [-pi, pi]

        y[:N] = (y[:N] + pi) % (2*pi) - pi

        # Guardar despues del transitorio

        if completed_period > Trans:

            phi_sec[save_index] = y[:N]

            v_sec[save_index] = y[N:2*N]

            save_index += 1


# 9. Organizacion de los resultados

K = np.tile(K1_values, (Nkeep, 1))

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
      100*np.sum(~valid_orbits)/N)

print("Paso temporal:", dt)


# 10. Diagrama de bifurcacion

fig, ax = plt.subplots(figsize=(7, 5))

ax.scatter(
    K[ok],
    v_sec[ok],
    s=0.1,
    color='blue',
    linewidths=0,
    rasterized=True
)

ax.set_xlabel(r'$K_1$', fontsize=20)
ax.set_ylabel(r'$\dot{\phi}$', fontsize=20)

ax.tick_params(
    axis='both',
    labelsize=16,
    direction='in'
)

ax.set_xlim(K1_min, K1_max)
ax.set_box_aspect(0.75)

plt.tight_layout()

plt.savefig(
    'Bifurcacion_K1_amortiguada.pdf',
    format='pdf',
    bbox_inches='tight',
    dpi=800
)

plt.show()