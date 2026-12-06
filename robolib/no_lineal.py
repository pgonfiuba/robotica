"""
Herramientas de geometría diferencial para sistemas no lineales afines a la entrada,

    xd = f(x) + g(x) u        y = h(x)

y linealización exacta por realimentación (derivadas y corchetes de Lie, controlabilidad, involutividad,
grados relativos, matriz de desacoplamiento).

Las derivadas son simbólicas (sympy). Las pruebas de rango y de nulidad se hacen NUMÉRICAMENTE, evaluando las
expresiones en varios puntos al azar del espacio de estados: dan el rango "genérico" (el que vale en casi todo
punto) y evitan simplificar expresiones que, en sistemas de varios grados de libertad, son enormes.

Ver: 06_control_posicion/7a.linealizacion_exacta_SISO.ipynb y 7b.linealizacion_exacta_MIMO.ipynb
"""
import numpy as np
import sympy as sp


# -----------------------------------------------------------------------------
# Derivadas y corchetes de Lie
# -----------------------------------------------------------------------------
def derivada_lie(f, h, x, k=1):
    """
    Derivada de Lie de orden k de la función h (escalar o vector) a lo largo del campo f: L_f^k h.
    L_f h = (dh/dx) f.
    """
    escalar = not isinstance(h, sp.MatrixBase)
    H = sp.Matrix([h]) if escalar else sp.Matrix(h)
    for _ in range(k):
        H = H.jacobian(x) * f
    return H[0] if escalar else H


def corchete_lie(f, g, x):
    """Corchete de Lie de dos campos vectoriales: [f, g] = (dg/dx) f - (df/dx) g."""
    return g.jacobian(x) * f - f.jacobian(x) * g


def corchetes_iterados(f, g, x, k):
    """Lista [g, ad_f g, ad_f^2 g, ..., ad_f^k g], con ad_f g = [f, g]."""
    campos = [sp.Matrix(g)]
    for _ in range(k):
        campos.append(corchete_lie(f, campos[-1], x))
    return campos


def _columna(h):
    """Una salida escalar o un vector de salidas (lista, tupla o matriz) como vector columna."""
    if isinstance(h, sp.MatrixBase):
        return sp.Matrix(h).reshape(len(h), 1)
    if isinstance(h, (list, tuple)):
        return sp.Matrix(list(h))
    return sp.Matrix([h])


# -----------------------------------------------------------------------------
# Evaluación numérica
# -----------------------------------------------------------------------------
def _puntos(x, n_puntos, semilla):
    return np.random.default_rng(semilla).uniform(-1, 1, size=(n_puntos, len(x)))


def _evaluar(expr, x, puntos):
    """Evalúa una expresión (o matriz) simbólica en cada punto: devuelve una lista de arreglos."""
    fun = sp.lambdify([list(x)], expr, 'numpy', cse=True)
    return [np.array(fun(p), dtype=float) for p in puntos]


def _rango(matriz, x, n_puntos=5, semilla=0):
    """Rango genérico: el máximo rango numérico en varios puntos al azar."""
    return max(np.linalg.matrix_rank(m) for m in _evaluar(matriz, x, _puntos(x, n_puntos, semilla)))


def _es_nula(expr, x, n_puntos=5, semilla=0, tol=1e-9):
    valores = _evaluar(expr, x, _puntos(x, n_puntos, semilla))
    return all(np.all(np.abs(v) < tol) for v in valores)


# -----------------------------------------------------------------------------
# Propiedades del sistema
# -----------------------------------------------------------------------------
def es_controlable(x, f, g):
    """
    Controlabilidad (local): el rango de la distribución [g_j, ad_f g_j, ..., ad_f^(n-1) g_j] es n.
    """
    n = len(x)
    g = sp.Matrix(g)
    campos = [c for j in range(g.shape[1]) for c in corchetes_iterados(f, g[:, j], x, n - 1)]
    return _rango(sp.Matrix.hstack(*campos), x) == n


def es_involutiva(campos, x):
    """Una distribución span{campos} es involutiva si el corchete de dos de sus campos queda en ella."""
    D = sp.Matrix.hstack(*campos)
    r = _rango(D, x)
    for i in range(len(campos)):
        for j in range(i + 1, len(campos)):
            if _rango(D.row_join(corchete_lie(campos[i], campos[j], x)), x) > r:
                return False
    return True


def es_linealizable(x, f, g):
    """
    Sistema de una entrada: es linealizable en forma exacta (entrada-estado) si es controlable y la
    distribución {g, ad_f g, ..., ad_f^(n-2) g} es involutiva (teorema de Frobenius).
    """
    g = sp.Matrix(g)
    if g.shape[1] != 1:
        raise ValueError('es_linealizable: solo para sistemas de una entrada')
    n = len(x)
    return es_controlable(x, f, g) and es_involutiva(corchetes_iterados(f, g, x, n - 2), x)


def es_observable(x, f, h):
    """Observabilidad (local): el rango del Jacobiano de [h, L_f h, ..., L_f^(n-1) h] es n."""
    n = len(x)
    h = _columna(h)
    O = sp.Matrix.vstack(*[derivada_lie(f, h, x, k) for k in range(n)])
    return _rango(O.jacobian(x), x) == n


def grados_relativos(x, f, g, h):
    """
    Grado relativo de cada salida h_i: la cantidad de veces que hay que derivarla para que aparezca
    explícitamente alguna entrada (el menor r con L_g L_f^(r-1) h_i distinto de 0).
    """
    n = len(x)
    g = sp.Matrix(g)
    h = _columna(h)
    r = []
    for i in range(h.shape[0]):
        Lfh = h[i]
        for k in range(1, n + 1):
            if not all(_es_nula(sp.Matrix([sp.Matrix([Lfh]).jacobian(x) * g[:, j]]), x) for j in range(g.shape[1])):
                r.append(k)
                break
            Lfh = derivada_lie(f, Lfh, x)
        else:
            r.append(None)                         # la entrada no aparece: grado relativo indefinido
    return r


def matriz_desacoplamiento(x, f, g, h, r=None):
    """
    Matriz de desacoplamiento D y vector b de un sistema con salidas h_i de grados relativos r_i:

        y_i^(r_i) = L_f^(r_i) h_i + sum_j L_gj L_f^(r_i - 1) h_i u_j   =>   y^(r) = b(x) + D(x) u

    Devuelve D, b (simbólicos).
    """
    g = sp.Matrix(g)
    h = _columna(h)
    r = grados_relativos(x, f, g, h) if r is None else r
    D = sp.zeros(h.shape[0], g.shape[1])
    b = sp.zeros(h.shape[0], 1)
    for i in range(h.shape[0]):
        Lfh = derivada_lie(f, h[i], x, r[i] - 1)
        D[i, :] = sp.Matrix([Lfh]).jacobian(x) * g
        b[i] = derivada_lie(f, Lfh, x)
    return D, b


def linealizacion_exacta(x, f, g, h):
    """
    Linealización exacta entrada-salida (y entrada-estado si sum(r) = n) para la salida h.

    Calcula los grados relativos r, el cambio de variables z = T(x) = [h_i, L_f h_i, ..., L_f^(r_i - 1) h_i]
    (las salidas y sus derivadas) y la matriz de desacoplamiento. Con la realimentación

        u = D(x)^-1 (v - b(x))

    cada salida queda como una cadena de r_i integradores: y_i^(r_i) = v_i.

    Devuelve un diccionario con 'r', 'T', 'D', 'b' (simbólicos) y 'T_fun', 'u_fun' (numéricos):
    z = T_fun(x) y u = u_fun(x, v).
    """
    g = sp.Matrix(g)
    h = _columna(h)
    r = grados_relativos(x, f, g, h)
    if None in r:
        raise ValueError(f'alguna salida no tiene grado relativo definido: r = {r}')
    D, b = matriz_desacoplamiento(x, f, g, h, r)
    if _rango(D, x) < h.shape[0]:
        raise ValueError('la matriz de desacoplamiento no es invertible')
    T = sp.Matrix.vstack(*[derivada_lie(f, sp.Matrix([h[i]]), x, k)
                           for i in range(h.shape[0]) for k in range(r[i])])

    T_f = sp.lambdify([list(x)], T, 'numpy', cse=True)
    Db_f = sp.lambdify([list(x)], [D, b], 'numpy', cse=True)

    def T_fun(x_):
        return np.array(T_f(x_), dtype=float).ravel()

    def u_fun(x_, v):
        D_, b_ = Db_f(x_)
        return np.linalg.solve(np.array(D_, dtype=float), np.atleast_1d(v) - np.array(b_, dtype=float).ravel())

    return {'r': r, 'T': T, 'D': D, 'b': b, 'T_fun': T_fun, 'u_fun': u_fun}
