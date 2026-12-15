import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from numba import njit, prange, set_num_threads
from numba import get_num_threads

# 1. System parameters & Method parameters

alpha = 0.5
K1 = 1.0
K2 = 0.1

l0 = 1.0
u0 = 0.0

T = 2*np.pi
Tmax = 500
transientSteps = 30
delta0 = 1e-8
dt_target = 0.01
steps_per_T = int(np.ceil(T / dt_target))
dt = T / steps_per_T
nPeriods = int(np.floor(Tmax / T))

# 2. Initial conditions: grid

dphi = 0.01
dv = 0.01
phi_min = -np.pi + np.pi / 3 - 2*dphi
phi_max = np.pi + np.pi / 3 + 2*dphi
vmin = -1.0
vmax = 2.5
phi0_values = np.arange(phi_min, phi_max + dphi/2, dphi)
v0_values = np.arange(vmin, vmax + dv/2, dv)
PHI0, V0 = np.meshgrid(phi0_values, v0_values, indexing="xy")
CI = np.column_stack((PHI0.ravel(), V0.ravel()))

# 3. Equation of Motion and Variational Equations

@njit
def derivatives(y, alpha, K1, K2):

    phi, v, l, u, tau, dphi, dv, dl, du = y

    dy = np.empty(9, dtype=np.float64)

    if l <= 1e-8:
        dy[:] = np.nan
        return dy

    # Elementos de la matriz jacobiana

    J21 = (-alpha*np.sin(phi - tau)
           - K2*np.cos(phi))/l

    J23 = (2*u*v - alpha*np.cos(phi - tau)
           + K2*np.sin(phi))/l**2

    J41 = -K2*np.sin(phi) + alpha*np.cos(phi - tau)

    # Ecuaciones de movimiento

    dy[0] = v

    dy[1] = (-2*u*v + alpha*np.cos(phi - tau)
             - K2*np.sin(phi))/l

    dy[2] = u

    dy[3] = (l*v**2 - K1*(l - 1)
             + K2*np.cos(phi)
             + alpha*np.sin(phi - tau))

    dy[4] = 1.0

    # Ecuaciones variacionales

    dy[5] = dv

    dy[6] = (J21*dphi - (2*u/l)*dv
             + J23*dl - (2*v/l)*du)

    dy[7] = du

    dy[8] = (J41*dphi + 2*l*v*dv
             + (v**2 - K1)*dl)

    return dy


# 4. INTEGRADOR RUNGE-KUTTA DE CUARTO ORDEN

@njit
def rk4_step(y, h, alpha, K1, K2):

    k1 = derivatives(y, alpha, K1, K2)

    k2 = derivatives(y + 0.5*h*k1, alpha, K1, K2)

    k3 = derivatives(y + 0.5*h*k2, alpha, K1, K2)

    k4 = derivatives(y + h*k3, alpha, K1, K2)

    return y + (h/6.0)*(k1 + 2*k2 + 2*k3 + k4)


# 5. Maximum Lyapunov Exponent (Benettin)

@njit
def MLE(phi0, v0, l0, u0, alpha, K1, K2,
        T, nPeriods, transientSteps, steps_per_T, delta0):

    h = T / steps_per_T

    y = np.array([
        phi0,
        v0,
        l0,
        u0,
        0.0,
        delta0/2.0,
        delta0/2.0,
        delta0/2.0,
        delta0/2.0
    ])

    sumLog = 0.0

    for i in range(nPeriods):

        for j in range(steps_per_T):

            y = rk4_step(y, h, alpha, K1, K2)

            if not np.all(np.isfinite(y)) or y[2] <= 1e-8:
                return np.nan

        dist = np.sqrt(
            y[5]**2 + y[6]**2 +
            y[7]**2 + y[8]**2
        )

        if not np.isfinite(dist) or dist <= 0:
            return np.nan

        if i >= transientSteps:
            sumLog += np.log(dist / delta0)

        factor = delta0 / dist

        y[5] *= factor
        y[6] *= factor
        y[7] *= factor
        y[8] *= factor

        y[0] = ((y[0] + np.pi) % (2*np.pi)) - np.pi
        y[4] = y[4] % (2*np.pi)

    return sumLog / ((nPeriods - transientSteps)*T)


# 6. Calculation for all initial conditions

@njit(parallel=True)
def calculate_map(CI, l0, u0, alpha, K1, K2,
                  T, nPeriods, transientSteps,
                  steps_per_T, delta0):

    n = CI.shape[0]

    results = np.empty(n, dtype=np.float64)

    for i in prange(n):

        results[i] = MLE(
            CI[i, 0], CI[i, 1],
            l0, u0, alpha, K1, K2,
            T, nPeriods, transientSteps,
            steps_per_T, delta0
        )

    return results


mle_values = calculate_map(
    CI, l0, u0, alpha, K1, K2,
    T, nPeriods, transientSteps,
    steps_per_T, delta0
)


# 7. Organization of results

mle_map = mle_values.reshape(PHI0.shape)

valid = np.isfinite(mle_values)

mleDataClean = np.column_stack((
    CI[valid, 0],
    CI[valid, 1],
    mle_values[valid]
))

if not np.any(valid):
    raise ValueError("No se obtuvieron trayectorias validas.")

lambda_min = np.min(mle_values[valid])
lambda_max = np.max(mle_values[valid])


# 8. Lyapunov Map Graph

fig, ax = plt.subplots(figsize=(7, 8))

norm = Normalize(vmin=lambda_min, vmax=lambda_max)

im = ax.pcolormesh(
    phi0_values, v0_values, mle_map,
    shading="nearest", cmap="rainbow",
    norm=norm, rasterized=True
)

#ax.set_xlabel(r"$\phi$", fontsize=20)
#ax.set_ylabel(r"$\dot{\phi}$", fontsize=20)

ax.tick_params(axis="both", labelsize=18, direction="in")

ax.set_xlim(phi_min, phi_max)
ax.set_ylim(vmin, vmax)

ax.text(
    0.02, 0.98, rf"$K_1 = {K1:.1f}$",
    transform=ax.transAxes, fontsize=16,
    color="white", ha="left", va="top"
)

ax.text(
    0.98, 0.98, "(a)",
    transform=ax.transAxes,
    fontsize=16, color="white",
    ha="right", va="top"
)

cbar = fig.colorbar(
    im, ax=ax, orientation="horizontal",
    location="top", fraction=0.045,
    pad=0.06, shrink=1, aspect=30
)

cbar.ax.text(
    -0.03, 0.7, r"$\lambda_{\max}$",
    transform=cbar.ax.transAxes,
    fontsize=16, va="center", ha="right"
)

cbar.ax.xaxis.set_ticks_position("bottom")

cbar.ax.tick_params(
    axis="x", labelsize=14, direction="out"
)

ax.set_box_aspect(1)


# 9. Save figure

plt.savefig("ML.pdf", format='pdf',
            bbox_inches="tight", dpi=800)

plt.show()