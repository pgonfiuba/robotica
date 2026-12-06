"""
Cinemática y dinámica simbólicas de un robot serie (Euler-Lagrange), y factorización de la dinámica
en un regresor lineal en los parámetros.

Ver: 05_dinamica/1.dinamica_simbolica.ipynb (cinemática y dinámica) y
     06_control_posicion/6.control_adaptativo.ipynb (regresor).
"""
import sympy as sp


def fkine_simbolica(DH):
    """
    Cinemática directa con parámetros DH estándar (ternas distales).

    Parámetros
    ----------
    DH : dict {i: {...}}. Para cada eslabón: 'a', 'd', 'alpha', 'theta' (constantes o simbólicos) y
        'tipo' ('r' rotacional o 'p' prismática). Lo que no se especifica queda como símbolo.

    Devuelve
    --------
    A : lista con las matrices homogéneas A_i (de la terna i-1 a la i)
    W : lista con las matrices homogéneas acumuladas (de la base a la terna i)
    q : variables articulares simbólicas
    """
    n = len(DH)
    q = sp.symbols(f'q1:{n + 1}', real=True)
    A, W = [], []
    for i in range(n):
        theta = DH[i].get('theta', sp.symbols(f'theta{i + 1}', real=True))
        d = DH[i].get('d', sp.symbols(f'd{i + 1}', real=True))
        a = DH[i].get('a', sp.symbols(f'a{i + 1}', real=True))
        alpha = DH[i].get('alpha', sp.symbols(f'alpha{i + 1}', real=True))
        if DH[i].get('tipo') == 'r':          # rotacional: theta = q_i
            theta = q[i]
        elif DH[i].get('tipo') == 'p':        # prismática: d = q_i
            d = q[i]

        Ai = sp.Matrix([
            [sp.cos(theta), -sp.sin(theta) * sp.cos(alpha),  sp.sin(theta) * sp.sin(alpha), a * sp.cos(theta)],
            [sp.sin(theta),  sp.cos(theta) * sp.cos(alpha), -sp.cos(theta) * sp.sin(alpha), a * sp.sin(theta)],
            [0,              sp.sin(alpha),                  sp.cos(alpha),                  d],
            [0,              0,                              0,                              1]])
        Ai = sp.nsimplify(sp.simplify(Ai), tolerance=1e-12)
        A.append(Ai)
        W.append(Ai if i == 0 else sp.simplify(W[-1] * Ai))
    return A, W, q


def inv_homogenea(T):
    """Inversa de una matriz homogénea: [R^T, -R^T p; 0, 1]."""
    R, p = T[:3, :3], T[:3, 3]
    T_inv = sp.eye(4)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ p
    return T_inv


def matriz_entre_ternas(A, i, j):
    """
    Transformación homogénea entre las ternas i y j a partir de la lista de matrices A
    (A[0] = A_1; la terna 0 es la base).
    """
    i, j = i - 1, j - 1
    if i == j:
        return sp.eye(4)
    indices = list(range(i, j + 1)) if i < j else list(range(j, i + 1))
    Aij = sp.eye(4)
    for k in indices[1:]:
        Aij = Aij @ A[k]
    if i < j:
        Aij = inv_homogenea(Aij)
    return sp.simplify(Aij)


def jacobiano_simbolico(DH, A, oJv, pJv, pJw):
    """
    Jacobiano geométrico simbólico (6 x n).

    oJv : terna cuyo origen se usa para la velocidad lineal
    pJv, pJw : ternas en las que se proyectan la velocidad lineal y la angular
    """
    J = sp.zeros(6, len(DH))
    for iq in range(len(DH)):
        rotacional = (DH[iq].get('tipo') == 'r')
        Aojv = matriz_entre_ternas(A, oJv, iq)
        Apjv = matriz_entre_ternas(A, pJv, iq)
        Apjw = matriz_entre_ternas(A, pJw, iq)
        p = Aojv[:3, 3]
        for ic in range(3):
            if rotacional:
                J[ic, iq] = sp.simplify(p.cross(Apjv[:3, ic])[2])
                J[ic + 3, iq] = sp.simplify(Apjw[:3, ic][2])
            else:
                J[ic, iq] = sp.simplify(Apjw[:3, ic][2])
                J[ic + 3, iq] = 0
    return J


def skew(v):
    """Matriz antisimétrica de un vector de 3 componentes: skew(v) @ w = v x w."""
    v = sp.Matrix(v)
    return sp.Matrix([[0, -v[2], v[1]],
                      [v[2], 0, -v[0]],
                      [-v[1], v[0], 0]])


def valor_o_simbolo(params, clave, i, defecto=None):
    """Valor de un parámetro, o un símbolo con su nombre y el número de eslabón si no se especificó."""
    if clave in params:
        return params[clave]
    if defecto is not None:
        return defecto
    return sp.symbols(f'{clave}{i + 1}', real=True)


def dinamica_lagrange(DH, A, W, q, g, parametros, metodo='robotica'):
    """
    Ecuaciones del movimiento de un robot serie por Euler-Lagrange:

        tau = M(q) qdd + C(q, qd) qd + G(q) + F(qd)

    Parámetros
    ----------
    DH, A, W, q : de ``fkine_simbolica``.
    g : vector de gravedad (sympy.Matrix de 3 x 1), por ejemplo sp.Matrix([0, -9.8, 0]).
    parametros : dict {i: {...}} con los parámetros de cada eslabón, respecto del ORIGEN de su terna DH:
        'm' masa; 'mxg', 'myg', 'mzg' momentos de primer orden (masa por coordenada del centro de masa);
        'Ioxx', 'Ioyy', 'Iozz', 'Ioxy', 'Ioxz', 'Ioyz' momentos y productos de inercia.
        Lo que no se especifica queda como símbolo (m1, mxg1, Iozz1, ...).
        Motor de la junta (opcional; si no se especifica, no hay motor): 'Jm' inercia del rotor,
        'B' rozamiento viscoso, 'Tc' rozamiento de Coulomb (del lado del motor) y 'G' reducción.
    metodo : 'traza' o 'robotica', para el cálculo de M.

    Devuelve M, C, G, F, qd, qdd (qd y qdd son los símbolos de velocidad y aceleración).
    Con los momentos de primer orden como parámetros, la dinámica es lineal en los parámetros.
    """
    n = len(q)
    qd = sp.symbols(f'qd1:{n + 1}', real=True)
    qdd = sp.symbols(f'qdd1:{n + 1}', real=True)

    # Matrices de pseudoinercia, tensores de inercia y momentos de primer orden
    pseudo, inercias, momentos, masas = [], [], [], []
    for i in range(n):
        p = parametros[i]
        Ioxx, Ioyy, Iozz = (valor_o_simbolo(p, c, i) for c in ('Ioxx', 'Ioyy', 'Iozz'))
        Ioxy, Ioxz, Ioyz = (valor_o_simbolo(p, c, i) for c in ('Ioxy', 'Ioxz', 'Ioyz'))
        m = valor_o_simbolo(p, 'm', i)
        mxg, myg, mzg = (valor_o_simbolo(p, c, i) for c in ('mxg', 'myg', 'mzg'))
        pseudo.append(sp.Matrix([
            [(Ioyy + Iozz - Ioxx) / 2, -Ioxy,                    -Ioxz,                    mxg],
            [-Ioxy,                    (Ioxx + Iozz - Ioyy) / 2, -Ioyz,                    myg],
            [-Ioxz,                    -Ioyz,                    (Ioxx + Ioyy - Iozz) / 2, mzg],
            [mxg,                      myg,                      mzg,                      m]]))
        inercias.append(sp.Matrix([[Ioxx, Ioxy, Ioxz],
                                   [Ioxy, Ioyy, Ioyz],
                                   [Ioxz, Ioyz, Iozz]]))
        momentos.append(sp.Matrix([mxg, myg, mzg, m]))
        masas.append(m)

    # --- M ---
    M = sp.zeros(n, n)
    if metodo == 'traza':
        for i in range(n):
            for j in range(n):
                M[i, j] = sp.simplify(sum(sp.trace(sp.diff(W[k], q[i]) * pseudo[k] * sp.diff(W[k], q[j]).T)
                                          for k in range(n)))
    else:
        for i in range(n):
            Ji = jacobiano_simbolico(DH, A, i + 1, i + 1, i + 1)
            Jv = Ji[0:3, 0:i + 1].row_join(sp.zeros(3, n - (i + 1)))
            Jw = Ji[3:6, 0:i + 1].row_join(sp.zeros(3, n - (i + 1)))
            S = skew(momentos[i][0:3])
            M += masas[i] * (Jv.T * Jv) + Jw.T * inercias[i] * Jw - Jv.T * S * Jw + Jw.T * S * Jv
        M = sp.simplify(M)

    # Motores: inercia del rotor reflejada en la diagonal y rozamiento
    M = sp.Matrix(M)
    F = sp.zeros(n, 1)
    for i in range(n):
        p = parametros[i]
        Jm, B, Tc, Gr = (valor_o_simbolo(p, c, i, defecto=d) for c, d in (('Jm', 0), ('B', 0), ('Tc', 0), ('G', 1)))
        M[i, i] += Jm * Gr**2
        F[i] = B * Gr**2 * qd[i] + Tc * Gr * sp.sign(qd[i])

    # --- C (símbolos de Christoffel) ---
    C = sp.zeros(n, n)
    for s in range(n):
        for j in range(n):
            C[s, j] = sp.simplify(sum((sp.diff(M[s, j], q[k]) + sp.diff(M[s, k], q[j]) - sp.diff(M[j, k], q[s]))
                                      / 2 * qd[k] for k in range(n)))

    # --- G ---
    G = sp.zeros(n, 1)
    g_h = sp.Matrix.hstack(g.T, sp.Matrix([0]))         # gravedad en coordenadas homogéneas (vector)
    for s in range(n):
        G[s] = sp.simplify(sum(-g_h.dot(sp.diff(W[k], q[s]) * momentos[k]) for k in range(s, n)))

    return M, C, G, F, qd, qdd


def regresor(M, C, G, F, q, qd, qdd, desconocidos):
    """
    Factoriza la dinámica inversa en una parte lineal en los parámetros desconocidos y una parte conocida:

        tau = M qdd + C qd + G + F = Phi(q, qd, qdd) theta + tau_c(q, qd, qdd)

    Parámetros
    ----------
    M, C, G, F, q, qd, qdd : de ``dinamica_lagrange``, con los parámetros desconocidos como símbolos y el
        resto con su valor numérico.
    desconocidos : lista con los símbolos de los parámetros desconocidos (theta).

    Devuelve dos funciones numéricas, Phi(q, qd, qdd) -> (n, p) y tau_c(q, qd, qdd) -> (n,), y sus
    expresiones simbólicas.

    Ver: 06_control_posicion/6.control_adaptativo.ipynb
    """
    import numpy as np

    qdd_v, qd_v = sp.Matrix(qdd), sp.Matrix(qd)
    tau = M * qdd_v + C * qd_v + G + F
    theta = sp.Matrix(desconocidos)
    Phi = tau.jacobian(theta)
    tau_c = tau.subs({p: 0 for p in desconocidos})
    if (tau - Phi * theta - tau_c).applyfunc(sp.expand) != sp.zeros(*tau.shape):
        raise ValueError('La dinámica no es lineal en los parámetros desconocidos.')
    Phi, tau_c = sp.simplify(Phi), sp.simplify(tau_c)

    Phi_f = sp.lambdify([q, qd, qdd], Phi, 'numpy', cse=True)
    tau_c_f = sp.lambdify([q, qd, qdd], tau_c, 'numpy', cse=True)
    Phi_fun = lambda q_, qd_, qdd_: np.array(Phi_f(q_, qd_, qdd_), dtype=float)
    tau_c_fun = lambda q_, qd_, qdd_: np.array(tau_c_f(q_, qd_, qdd_), dtype=float).ravel()
    return Phi_fun, tau_c_fun, Phi, tau_c


def modelo_juntas_elasticas(M, C, G, q, qd, K, J, B, N):
    """
    Robot con transmisiones elásticas (modelo de Spong): cada motor mueve su eslabón a través de un resorte de
    torsión. Con th la posición de cada rotor vista desde la junta (después del reductor):

        M(q) qdd + C(q, qd) qd + G(q) = K (th - q)        (eslabones)
        J thdd + B thd + K (th - q) = N u                  (motores)

    Parámetros
    ----------
    M, C, G, q, qd : dinámica de los eslabones sin motores, de ``dinamica_lagrange``.
    K : rigidez de cada transmisión [N m/rad].
    J, B : inercia del rotor y rozamiento viscoso, reflejados en la junta (J = Jm N^2, B = Bm N^2).
    N : reducción. La entrada u es el torque de cada motor.

    Devuelve x, f, g: el modelo en variables de estado xd = f(x) + g(x) u, con x = [q, qd, th, thd].

    Ver: 06_control_posicion/7a.linealizacion_exacta_SISO.ipynb
    """
    n = len(q)
    th = sp.Matrix(sp.symbols(f'th1:{n + 1}', real=True))
    thd = sp.Matrix(sp.symbols(f'thd1:{n + 1}', real=True))
    q, qd = sp.Matrix(q), sp.Matrix(qd)
    K, J, B = sp.diag(*K), sp.diag(*J), sp.diag(*B)
    x = sp.Matrix.vstack(q, qd, th, thd)
    tau_resorte = K * (th - q)                            # torque que el resorte aplica a cada eslabón
    f = sp.Matrix.vstack(qd,
                         M.inv() * (tau_resorte - C * qd - G),
                         thd,
                         J.inv() * (-B * thd - tau_resorte))
    g = sp.Matrix.vstack(sp.zeros(3 * n, n), J.inv() * N)
    return x, f, g
