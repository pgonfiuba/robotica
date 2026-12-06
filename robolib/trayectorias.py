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


def interp_cartesiano(poses, Td, tacc=0.2, Ts=1e-3, tramo=tramo_trapezoidal):
    """
    Interpolación multi-segmento en el espacio cartesiano: la posición en línea recta y la orientación con el
    vector de rotación relativo a la orientación de cada punto de paso (equivale a SLERP en la zona de velocidad
    constante), con los mismos perfiles de tramo que en el espacio articular.

    Parámetros
    ----------
    poses : lista de SE3, poses de paso; la trayectoria se detiene en la última.
    Td : (n_poses - 1,) duración de cada segmento [s].
    tacc, Ts, tramo : como en ``interp_joint``.

    Devuelve t, poses (lista de SE3), v, w, a, gam: velocidad y aceleración lineal y angular (N, 3), calculadas
    numéricamente a partir de las poses.

    Ver: 04_trayectorias/2.movimiento_cartesiano.ipynb
    """
    import spatialmath as sm

    poses = list(poses) + [poses[-1]]                 # detenerse en el último punto
    Td = list(Td) + [0.0]
    tray = []
    pose_A = poses[0]
    for i in range(len(poses) - 1):
        RB = poses[i].R
        # Puntos del tramo: posición y vector de rotación relativo a la orientación del punto de paso
        th, k = sm.SO3(pose_A.R @ RB.T).angvec()
        A = np.hstack([pose_A.t, th * k])
        B = np.hstack([poses[i].t, np.zeros(3)])
        th, k = sm.SO3(poses[i + 1].R @ RB.T).angvec()
        C = np.hstack([poses[i + 1].t, th * k])

        T = max(Td[i], 2 * tacc)
        ultimo = i == len(poses) - 2
        fin = tacc if ultimo else T - tacc           # el tramo de detención termina con la zona 1
        for tseg in np.arange(-tacc + Ts, fin + Ts / 2, Ts):
            X = tramo(tseg, A, B, C, T, tacc)[0]
            th = np.linalg.norm(X[3:])
            R_delta = sm.SO3.AngleAxis(th, X[3:] / th).A if th > 0 else np.eye(3)
            tray.append(sm.SE3.Rt(R_delta @ RB, X[:3]))
        pose_A = tray[-1]

    t = np.arange(len(tray)) * Ts
    p = np.array([P.t for P in tray])
    v = np.gradient(p, Ts, axis=0)
    a = np.gradient(v, Ts, axis=0)
    # Velocidad angular a partir de la rotación entre las muestras vecinas (diferencia centrada, como np.gradient)
    w = np.zeros_like(p)
    for k in range(len(tray)):
        k0, k1 = max(k - 1, 0), min(k + 1, len(tray) - 1)
        th, eje = sm.SO3(tray[k1].R @ tray[k0].R.T).angvec()
        w[k] = th * eje / ((k1 - k0) * Ts)
    gam = np.gradient(w, Ts, axis=0)
    return t, tray, v, w, a, gam


def cartesiano_a_joint(robot, poses, v, w, a, gam, *, q0=None, conf=None):
    """
    Referencias articulares a partir de una trayectoria cartesiana:

        q = cinemática inversa de cada pose
        qd = J(q)^-1 [v; w]
        qdd = J(q)^-1 ([a; gam] - Jd(q, qd) qd),   con Jd la derivada del Jacobiano (robot.jacob0_dot)

    Parámetros
    ----------
    robot : rtb.DHRobot de 6 juntas.
    poses, v, w, a, gam : de ``interp_cartesiano``.
    q0 : configuración articular de partida, para la cinemática inversa numérica.
    conf : configuración del robot para su cinemática inversa analítica (``robot.ikine_a(T, conf)``), si la tiene.
        Si no se da, se usa ``ikine_LM`` partiendo de la muestra anterior.

    Devuelve q, qd, qdd (N, 6).
    """
    N = len(poses)
    q = np.zeros((N, robot.n))
    q_ant = q0
    for k, T in enumerate(poses):
        if conf is not None and hasattr(robot, 'ikine_a'):
            q[k] = robot.ikine_a(T, conf)
        else:
            sol = robot.ikine_LM(T, q0=q_ant, tol=1e-12)
            if not sol.success:
                raise ValueError(f'ikine_LM no converge en la muestra {k}')
            q[k] = sol.q
        q_ant = q[k]
    q = np.unwrap(q, axis=0)                           # sin saltos de 2 pi

    qd = np.zeros_like(q)
    qdd = np.zeros_like(q)
    for k in range(N):
        J = robot.jacob0(q[k])
        qd[k] = np.linalg.solve(J, np.r_[v[k], w[k]])
        Jd = robot.jacob0_dot(q[k], qd[k])
        qdd[k] = np.linalg.solve(J, np.r_[a[k], gam[k]] - Jd @ qd[k])
    return q, qd, qdd
