"""La dinámica simbólica (Euler-Lagrange) y el regresor coinciden con Robotics Toolbox."""
import numpy as np
import pytest
import sympy as sp

from robolib.dinamica_simbolica import dinamica_lagrange, fkine_simbolica, regresor
from robolib.modelos import DoblePendulo, parametros_lagrange_dp

GRAVEDAD = sp.Matrix([0, -9.8, 0])


def _estados(n=5, semilla=1):
    rng = np.random.default_rng(semilla)
    return [rng.normal(size=6) for _ in range(n)]


@pytest.mark.parametrize('motores', [False, True])
@pytest.mark.parametrize('metodo', ['traza', 'robotica'])
def test_lagrange_coincide_con_rtb(motores, metodo):
    DH, par = parametros_lagrange_dp(motores)
    A, W, q = fkine_simbolica(DH)
    M, C, G, F, qd, qdd = dinamica_lagrange(DH, A, W, q, GRAVEDAD, par, metodo=metodo)
    M_f = sp.lambdify([q], M)
    tau_f = sp.lambdify([q, qd, qdd], M * sp.Matrix(qdd) + C * sp.Matrix(qd) + G + F)
    dp = DoblePendulo(motores=motores)
    for x in _estados():
        q_, qd_, qdd_ = x[:2], x[2:4], x[4:]
        np.testing.assert_allclose(np.array(M_f(q_), float), dp.inertia(q_), atol=1e-12)
        np.testing.assert_allclose(np.array(tau_f(q_, qd_, qdd_), float).ravel(), dp.rne(q_, qd_, qdd_),
                                   atol=1e-12)


def test_regresor_masa_eslabon_2():
    DH, par = parametros_lagrange_dp(motores=True)
    m2 = par[1].pop('m')
    A, W, q = fkine_simbolica(DH)
    M, C, G, F, qd, qdd = dinamica_lagrange(DH, A, W, q, GRAVEDAD, par)
    Phi, tau_c, _, _ = regresor(M, C, G, F, q, qd, qdd, [sp.Symbol('m2', real=True)])
    dp = DoblePendulo(motores=True)
    for x in _estados():
        q_, qd_, qdd_ = x[:2], x[2:4], x[4:]
        assert Phi(q_, qd_, qdd_).shape == (2, 1)
        np.testing.assert_allclose(Phi(q_, qd_, qdd_) @ [m2] + tau_c(q_, qd_, qdd_), dp.rne(q_, qd_, qdd_),
                                   atol=1e-12)


def test_regresor_varios_parametros():
    DH, par = parametros_lagrange_dp(motores=True)
    claves = ('m', 'mxg', 'Iozz')
    theta = np.array([par[1].pop(k) for k in claves], dtype=float)
    A, W, q = fkine_simbolica(DH)
    M, C, G, F, qd, qdd = dinamica_lagrange(DH, A, W, q, GRAVEDAD, par)
    simbolos = sp.symbols('m2 mxg2 Iozz2', real=True)
    Phi, tau_c, _, _ = regresor(M, C, G, F, q, qd, qdd, simbolos)
    dp = DoblePendulo(motores=True)
    for x in _estados(semilla=2):
        q_, qd_, qdd_ = x[:2], x[2:4], x[4:]
        np.testing.assert_allclose(Phi(q_, qd_, qdd_) @ theta + tau_c(q_, qd_, qdd_), dp.rne(q_, qd_, qdd_),
                                   atol=1e-12)


def test_regresor_rechaza_parametros_no_lineales():
    # Con el centro de masa (xg) como parámetro, la dinámica tiene productos m * xg: no es lineal en (m, xg).
    DH, par = parametros_lagrange_dp(motores=False)
    m2, xg2 = sp.symbols('m2 xg2', real=True)
    par[1]['m'], par[1]['mxg'] = m2, m2 * xg2
    A, W, q = fkine_simbolica(DH)
    M, C, G, F, qd, qdd = dinamica_lagrange(DH, A, W, q, GRAVEDAD, par)
    with pytest.raises(ValueError):
        regresor(M, C, G, F, q, qd, qdd, [m2, xg2])
