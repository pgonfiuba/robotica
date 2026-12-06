"""Herramientas de linealización exacta (robolib.no_lineal) sobre los robots con juntas elásticas del curso."""
import numpy as np
import pytest
import sympy as sp

from robolib import no_lineal
from robolib.dinamica_simbolica import dinamica_lagrange, fkine_simbolica, modelo_juntas_elasticas
from robolib.modelos import PARAMETROS_DP, parametros_lagrange_dp


def _modelo_elastico(n_ejes, K):
    DH, par = parametros_lagrange_dp(motores=(n_ejes == 2))
    DH, par = {i: DH[i] for i in range(n_ejes)}, {i: par[i] for i in range(n_ejes)}
    for p in par.values():
        for clave in ('Jm', 'B', 'Tc', 'G'):
            p.pop(clave, None)
    A, W, q = fkine_simbolica(DH)
    M, C, G, F, qd, qdd = dinamica_lagrange(DH, A, W, q, sp.Matrix([0, -9.8, 0]), par)
    N = PARAMETROS_DP['G']
    mot = PARAMETROS_DP['motores'][:n_ejes]
    x, f, g = modelo_juntas_elasticas(M, C, G, q, qd, K=K, J=[m['Jm'] * N**2 for m in mot],
                                      B=[m['B'] * N**2 for m in mot], N=N)
    return x, f, g, q


def test_derivada_y_corchete_de_lie():
    x1, x2 = sp.symbols('x1 x2', real=True)
    x = sp.Matrix([x1, x2])
    f = sp.Matrix([x2, -sp.sin(x1)])
    g = sp.Matrix([0, 1])
    assert sp.simplify(no_lineal.derivada_lie(f, x1, x) - x2) == 0
    assert sp.simplify(no_lineal.derivada_lie(f, x1, x, 2) + sp.sin(x1)) == 0
    assert no_lineal.corchete_lie(f, g, x) == sp.Matrix([-1, 0])


def test_pendulo_elastico_siso():
    x, f, g, q = _modelo_elastico(1, [20.0])
    assert no_lineal.es_controlable(x, f, g)
    assert no_lineal.es_linealizable(x, f, g)
    assert no_lineal.es_observable(x, f, q)
    le = no_lineal.linealizacion_exacta(x, f, g, q)
    assert le['r'] == [4]
    _verificar_cadena_de_integradores(x, f, g, le, n_ejes=1)


def test_doble_pendulo_elastico_mimo():
    x, f, g, q = _modelo_elastico(2, [20.0, 5.0])
    le = no_lineal.linealizacion_exacta(x, f, g, q)      # q es una tupla: dos salidas
    assert le['r'] == [4, 4]
    _verificar_cadena_de_integradores(x, f, g, le, n_ejes=2)


def _verificar_cadena_de_integradores(x, f, g, le, n_ejes):
    """Con u = u_fun(x, v), la derivada r-ésima de cada salida es v."""
    f_num, g_num = sp.lambdify([list(x)], f), sp.lambdify([list(x)], g)
    ultimas = sp.Matrix([le['T'][4 * (i + 1) - 1] for i in range(n_ejes)])
    dT = sp.lambdify([list(x)], ultimas.jacobian(x))
    rng = np.random.default_rng(0)
    for _ in range(3):
        xs = rng.uniform(-1, 1, len(x))
        v = rng.normal(size=n_ejes)
        u = le['u_fun'](xs, v)
        xd = np.array(f_num(xs), float).ravel() + np.array(g_num(xs), float) @ u
        np.testing.assert_allclose(np.array(dT(xs), float) @ xd, v, rtol=1e-6, atol=1e-6)


def test_involutividad():
    x1, x2, x3 = sp.symbols('x1 x2 x3', real=True)
    x = sp.Matrix([x1, x2, x3])
    # [[1,0,0], [0,1,x1]] = [0,0,1], que no está en span{[1,0,0], [0,1,x1]}
    assert not no_lineal.es_involutiva([sp.Matrix([1, 0, 0]), sp.Matrix([0, 1, x1])], x)
    # Campos constantes: el corchete es nulo
    assert no_lineal.es_involutiva([sp.Matrix([1, 0, 0]), sp.Matrix([0, 1, 0])], x)
