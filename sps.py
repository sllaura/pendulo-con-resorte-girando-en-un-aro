"""
Péndulo resorte con soporte en un aro -- Manim (Community Edition)
Ecuaciones normalizadas (tau = omega*t, longitudes en unidades de la longitud natural):
    l''   = l*phi'^2 - K1*(l - 1) + K2*cos(phi) + alpha*sin(phi - tau)
    phi'' = (-2*l'*phi' + alpha*cos(phi - tau) - K2*sin(phi)) / l
El punto de suspensión recorre un aro de radio alpha con velocidad angular 1.
Compilar con extension de VScode y manim instalado, o desde terminal:
    manim -pqm pendulo_resorte_aro.py PenduloResorteAro
"""

import numpy as np
from numpy import sin, cos, pi
from manim import *

# -----------------------------------------------------------
# System parameters
# -----------------------------------------------------------
K1 = 2500.0       # constante del resorte (normalizada)
K2 = 5.0     # gravedad (normalizada)
alpha = 0.5     # radio del aro (en unidades de la longitud natural)

# -----------------------------------------------------------
# Initial conditions
# -----------------------------------------------------------
phi0 = np.radians(120.0)
v0 = 0.0        # phi'
l0 = 1.2
u0 = 0.0        # l'

# -----------------------------------------------------------
# method parameters
# -----------------------------------------------------------
tmax = 40       # en unidades de tau (un periodo del aro = 2*pi)
dt = 0.001


# -----------------------------------------------------------
# Dynamics
# -----------------------------------------------------------
def dyn(t, y):
    phi, v, l, u = y
    a_v = (-2*u*v + alpha*cos(phi - t) - K2*sin(phi)) / l
    a_u = l*v**2 - K1*(l - 1) + K2*cos(phi) + alpha*sin(phi - t)
    return np.array([v, a_v, u, a_u])


# -----------------------------------------------------------
# RK4
# -----------------------------------------------------------
def rk4(f, t, y, h):
    k1 = h * f(t, y)
    k2 = h * f(t + h / 2, y + k1 / 2)
    k3 = h * f(t + h / 2, y + k2 / 2)
    k4 = h * f(t + h, y + k3)
    return y + (k1 + 2 * k2 + 2 * k3 + k4) / 6


# -----------------------------------------------------------
# Integration using RK4
# -----------------------------------------------------------
n = int(tmax / dt)
t_arr = np.linspace(0, n * dt, n + 1)
y = np.empty((n + 1, 4))
y[0] = np.array([phi0, v0, l0, u0])
for i in range(n):
    y[i + 1] = rk4(dyn, t_arr[i], y[i], dt)

phi_arr = y[:, 0]
l_arr = y[:, 2]

# -----------------------------------------------------------
# Kinematics
# -----------------------------------------------------------
px, py = alpha * cos(t_arr), alpha * sin(t_arr)           # soporte sobre el aro
bx, by = px + l_arr * sin(phi_arr), py - l_arr * cos(phi_arr)   # masa

# -----------------------------------------------------------
# Escala física -> unidades de Manim
# -----------------------------------------------------------
R = float(np.ceil(max(np.abs(bx).max(), np.abs(by).max()) + 0.2))
SCALE = 2.9 / R


def pos_at(t):
    """Interpola soporte y masa en el instante t (continuo, sobre el arreglo integrado)."""
    return (np.interp(t, t_arr, px), np.interp(t, t_arr, py),
            np.interp(t, t_arr, bx), np.interp(t, t_arr, by))


class PenduloResorteAro(Scene):
    def construct(self):
        self.camera.background_color = "#1b1023"

        # ------------------------------------------------------
        # Eje de coordenadas de referencia
        # ------------------------------------------------------
        axes = Axes(
            x_range=[-R, R, 1],
            y_range=[-R, R, 1],
            x_length=2 * R * SCALE,
            y_length=2 * R * SCALE,
            axis_config={"color": "#6b5b73", "stroke_width": 1.5, "include_tip": True,
                         "tip_width": 0.15, "tip_height": 0.15},
        ).move_to(ORIGIN)
        axes.add_coordinates(
            font_size=22,
            color="#a89ba8",
        )

        # ------------------------------------------------------
        # Aro y centro
        # ------------------------------------------------------
        hoop = Circle(
            radius=alpha * SCALE,
            stroke_color="#f4d35e",
            stroke_width=4,
            fill_opacity=0,
        )
        center = Dot(ORIGIN, radius=0.05, color="#fdf0d5")

        # ------------------------------------------------------
        # Soporte (punto sin masa que recorre el aro)
        # ------------------------------------------------------
        block = Dot(
            radius=0.06,
            color="#ee6c4d",
            fill_opacity=1,
            stroke_color="#fdf0d5",
            stroke_width=1.5,
        )
        block.move_to(np.array([px[0] * SCALE, py[0] * SCALE, 0]))

        # ------------------------------------------------------
        # Masa del péndulo
        # ------------------------------------------------------
        bob = Dot(
            radius=0.13,
            color="#f4d35e",
            fill_opacity=1,
            stroke_color="#3a2e46",
            stroke_width=2,
        )
        bob.move_to(np.array([bx[0] * SCALE, by[0] * SCALE, 0]))

        # ------------------------------------------------------
        # Brazo del aro (centro -> soporte)
        # ------------------------------------------------------
        arm = always_redraw(
            lambda: DashedLine(
                ORIGIN,
                block.get_center(),
                color="#6b5b73",
                stroke_width=2,
                dash_length=0.08,
            )
        )

        # ------------------------------------------------------
        # Resorte helicoidal (soporte -> masa), con orientación arbitraria
        # ------------------------------------------------------
        def make_spring():
            p1 = block.get_center()
            p2 = bob.get_center()
            d = p2 - p1
            dist = np.linalg.norm(d) + 1e-9
            n_vec = np.array([-d[1], d[0], 0.0]) / dist
            L = dist / SCALE
            n_coils = 10
            s = np.linspace(0, 1, 400)
            env = np.clip(np.minimum(s, 1 - s) / 0.08, 0, 1)
            amp = float(np.clip(0.12 / np.sqrt(L), 0.07, 0.18))
            wave = amp * env * np.sin(2 * pi * n_coils * s)
            pts = p1 + np.outer(s, d) + np.outer(wave, n_vec)
            return VMobject(color="#e0b1cb", stroke_width=2.5).set_points_smoothly(pts)

        spring = always_redraw(make_spring)

        # ------------------------------------------------------
        # Rastro, contador de tiempo y parámetros
        # ------------------------------------------------------
        trace = TracedPath(
            bob.get_center, stroke_color="#f4d35e", stroke_width=2, stroke_opacity=0.5
        )

        time_tracker = ValueTracker(0)
        clock_label = always_redraw(
            lambda: Text(
                f"τ = {time_tracker.get_value():.1f}", font_size=30, color="#fdf0d5"
            ).to_corner(UL, buff=0.4)
        )

        param_label = MathTex(
            r"K_1=%.1f,\ K_2=%.2f,\ \alpha=%.1f" % (K1, K2, alpha),
            font_size=26, color="#a89ba8",
        ).to_corner(UR, buff=0.4)

        title = Text("Péndulo resorte en un aro", font_size=32, color="#fdf0d5")
        title.to_edge(UP, buff=0.4)

        self.add(axes, hoop, arm, spring, trace, block, bob, center,
                 clock_label, param_label, title)

        # ------------------------------------------------------
        # Animación continua sobre la trayectoria física real
        # ------------------------------------------------------
        def update_scene(mob, frac):
            ti = frac * tmax
            pxi, pyi, bxi, byi = pos_at(ti)
            time_tracker.set_value(ti)
            block.move_to(np.array([pxi * SCALE, pyi * SCALE, 0]))
            bob.move_to(np.array([bxi * SCALE, byi * SCALE, 0]))

        self.play(
            UpdateFromAlphaFunc(block, update_scene),
            run_time=tmax,
            rate_func=linear,
        )
        self.wait(0.5)