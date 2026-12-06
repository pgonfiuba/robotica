"""
Simulación del lazo de control discreto con la dinámica de Robotics Toolbox.

Ver: 06_control_posicion/1.control_PD.ipynb
"""
import numpy as np
from scipy.integrate import solve_ivp


def simular_lazo(robot, control, t, q_ref, qd_ref=None, qdd_ref=None, *, u_max=None,
                 q0=None, qd0=None, rtol=1e-8, atol=1e-10):
    """
    Lazo de control discreto: en cada instante t[k] se mide el estado, se calcula la acción de control y
    se la mantiene constante durante Ts = t[1] - t[0] mientras se integra la dinámica del robot.

    Parámetros
    ----------
    robot : rtb.DHRobot con sus motores (Jm, B, G): la dinámica incluye la inercia de los rotores y el
        rozamiento de los motores.
    control : función u = control(t, q, qd, q_ref, qd_ref, qdd_ref, estado) que devuelve el torque de
        cada motor. ``estado`` es un diccionario, vacío al empezar, donde el controlador puede guardar
        lo que tenga que recordar entre muestras.
    t : (K,) instantes de muestreo [s], equiespaciados.
    q_ref, qd_ref, qdd_ref : (K, n) referencia en cada instante (qd_ref y qdd_ref, opcionales).
    u_max : torque máximo de cada motor [N m] (saturación del actuador). None: sin límite.
    q0, qd0 : estado inicial. Por defecto, el de la referencia en t[0] (qd0 nula si no hay qd_ref).

    Devuelve un diccionario con t, q, qd, u (torque pedido por el control) y tau_m (torque que
    efectivamente entrega el motor, saturado).
    """
    t = np.asarray(t, dtype=float)
    Ts = t[1] - t[0]
    n = robot.n
    G = np.array([link.G for link in robot.links], dtype=float)     # reducciones
    q_ref = np.atleast_2d(q_ref)
    qd_ref = np.zeros_like(q_ref) if qd_ref is None else np.atleast_2d(qd_ref)
    qdd_ref = np.zeros_like(q_ref) if qdd_ref is None else np.atleast_2d(qdd_ref)

    q = np.array(q_ref[0] if q0 is None else q0, dtype=float)
    qd = np.array(qd_ref[0] if qd0 is None else qd0, dtype=float)
    estado = {}
    K = len(t)
    reg = {clave: np.zeros((K, n)) for clave in ('q', 'qd', 'u', 'tau_m')}

    for k in range(K):
        # 1) Medición
        reg['q'][k], reg['qd'][k] = q, qd
        # 2) Ley de control
        u = np.asarray(control(t[k], q, qd, q_ref[k], qd_ref[k], qdd_ref[k], estado), dtype=float)
        # 3) Actuador: el motor entrega como máximo u_max
        tau_m = u if u_max is None else np.clip(u, -np.asarray(u_max), np.asarray(u_max))
        reg['u'][k], reg['tau_m'][k] = u, tau_m
        # 4) Planta: se integra la dinámica durante Ts con el torque constante (en la junta: G u)
        sol = solve_ivp(lambda _, x: np.r_[x[n:], robot.accel(x[:n], x[n:], G * tau_m)],
                        [0, Ts], np.r_[q, qd], rtol=rtol, atol=atol)
        q, qd = sol.y[:n, -1], sol.y[n:, -1]

    reg['t'] = t
    return reg
