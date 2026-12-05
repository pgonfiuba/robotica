"""
Generación de trayectorias: perfiles de un tramo e interpolación multi-segmento en el espacio articular.

Ver: 04_trayectorias/1.movimiento_joint.ipynb

Cada tramo une tres puntos A (de donde se viene), B (punto de paso) y C (a donde se va). El tiempo del
tramo, tseg, va de -tacc a T - tacc:
- zona 1 (|tseg| < tacc): cambio de velocidad, de la del tramo anterior (B - A)/tacc a la del nuevo (C - B)/T;
- zona 2 (tseg >= tacc): velocidad constante (C - B)/T.
Las funciones operan componente a componente: q puede ser un escalar o un vector (varios ejes).
"""
import numpy as np


def tramo_trapezoidal(tseg, qA, qB, qC, T, tacc):
    """
    Perfil trapezoidal de velocidad: aceleración constante en la zona 1.

    Devuelve q, qd, qdd en el instante tseg del tramo.
    """
    DA = np.asarray(qA, dtype=float) - qB
    DC = np.asarray(qC, dtype=float) - qB
    if tseg < tacc:                                     # zona 1: aceleración constante
        qdd = (DC / T + DA / tacc) / (2 * tacc)
        qd = (DC / T) * (tseg + tacc) / (2 * tacc) + (DA / tacc) * (tseg - tacc) / (2 * tacc)
        q = (DC / T) * (tseg + tacc)**2 / (4 * tacc) + (DA / tacc) * (tseg - tacc)**2 / (4 * tacc) + qB
    else:                                               # zona 2: velocidad constante
        qdd = np.zeros_like(DC)
        qd = DC / T
        q = (DC / T) * tseg + qB
    return q, qd, qdd


def _coeficientes_Sprofile(qA, qB, qC, T, tacc, orden):
    """Coeficientes del polinomio de la zona 1 (una columna por eje), de mayor a menor potencia.
    Condiciones: posición y velocidad en -tacc, velocidad en +tacc, y derivadas de orden 2 a
    orden/2 nulas en ambos extremos."""
    n = np.arange(orden, -1, -1)
    M = [(-tacc)**n]
    coef = np.ones_like(n, dtype=float)
    n_min = n.copy()
    for _ in range(orden // 2):
        coef = coef * n_min
        n_min = np.where(n_min - 1 > 0, n_min - 1, 0)
        M.append(coef * (-tacc)**n_min)
        M.append(coef * tacc**n_min)
    M = np.vstack(M)
    qA, qB, qC = (np.atleast_1d(np.asarray(x, dtype=float)) for x in (qA, qB, qC))
    rhs = np.vstack([qA, (qB - qA) / tacc, (qC - qB) / T, np.zeros((M.shape[0] - 3, qA.size))])
    return n, np.linalg.solve(M, rhs)


def tramo_Sprofile(tseg, qA, qB, qC, T, tacc, orden=4):
    """
    Perfil S: la zona 1 es un polinomio de orden par (4, 6, ...), con aceleración continua
    (y derivadas superiores nulas en los extremos de la zona 1, según el orden).

    Devuelve q, qd, qdd en el instante tseg del tramo.
    """
    if orden < 4 or orden % 2 != 0:
        raise ValueError('el orden debe ser par y mayor o igual a 4 (el orden 2 es el trapezoidal)')
    if tseg >= tacc:                                    # zona 2: igual que el trapezoidal
        return tramo_trapezoidal(tseg, qA, qB, qC, T, tacc)
    n, p = _coeficientes_Sprofile(qA, qB, qC, T, tacc, orden)
    e1 = np.where(n - 1 > 0, n - 1, 0)
    e2 = np.where(n - 2 > 0, n - 2, 0)
    q = p.T @ (tseg**n)
    qd = p.T @ (n * tseg**e1)
    qdd = p.T @ (n * e1 * tseg**e2)
    if np.ndim(qB) == 0:
        return q[0], qd[0], qdd[0]
    return q, qd, qdd


def interp_joint(puntos, Td, vmax=None, tacc=0.2, Ts=1e-3, tramo=tramo_trapezoidal):
    """
    Interpolación multi-segmento en el espacio articular.

    Parámetros
    ----------
    puntos : (n_puntos, n_ejes) puntos de paso; la trayectoria se detiene en el último.
    Td : (n_puntos - 1,) duración deseada de cada segmento [s].
    vmax : velocidad máxima por eje (escalar o vector). Si un segmento la supera, se alarga.
    tacc : tiempo de aceleración [s].
    Ts : período de muestreo [s].
    tramo : perfil de cada tramo (tramo_trapezoidal, o por ejemplo
            lambda *args: tramo_Sprofile(*args, orden=6)).

    Devuelve t, q, qd, qdd (una fila por muestra).

    Ver: 04_trayectorias/1.movimiento_joint.ipynb
    """
    puntos = np.asarray(puntos, dtype=float)
    n_ejes = puntos.shape[1]
    vmax = np.full(n_ejes, np.inf) if vmax is None else np.broadcast_to(np.asarray(vmax, dtype=float), (n_ejes,))
    # Para detenerse en el último punto se agrega un tramo más hacia ese mismo punto
    puntos = np.vstack([puntos, puntos[-1]])
    Td = list(Td) + [0.0]

    q, qd, qdd = [], [], []
    qA = puntos[0]
    for i in range(len(puntos) - 1):
        qB, qC = puntos[i], puntos[i + 1]
        T = max(np.max(np.abs(qC - qB) / vmax), Td[i], 2 * tacc)
        ultimo = i == len(puntos) - 2
        fin = tacc if ultimo else T - tacc              # el tramo de detención termina con la zona 1
        for tseg in np.arange(-tacc + Ts, fin + Ts / 2, Ts):
            qi, qdi, qddi = tramo(tseg, qA, qB, qC, T, tacc)
            q.append(qi)
            qd.append(qdi)
            qdd.append(qddi)
        qA = q[-1]                                      # continuidad con el tramo siguiente
    q, qd, qdd = np.array(q), np.array(qd), np.array(qdd)
    t = np.arange(1, len(q) + 1) * Ts
    return t, q, qd, qdd
