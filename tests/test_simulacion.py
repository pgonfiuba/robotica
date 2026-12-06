"""Pruebas del lazo de control discreto."""
import numpy as np

from robolib.modelos import DoblePendulo, PARAMETROS_DP
from robolib.simulacion import simular_lazo

TS = 1e-3


def _referencia(q_fin, T=0.5):
    t = np.arange(0, T, TS)
    q_ref = np.tile(q_fin, (len(t), 1))
    return t, q_ref


def test_pd_con_gravedad_llega_cerca_de_la_referencia():
    dp = DoblePendulo(motores=True)
    t, q_ref = _referencia([-np.pi/2 + 0.2, 0.1])
    G = np.array([l.G for l in dp.links])

    def control(t, q, qd, q_ref, qd_ref, qdd_ref, estado):
        return 5 * (q_ref - q) - 0.1 * qd + dp.gravload(q) / G

    reg = simular_lazo(dp, control, t, q_ref, q0=[-np.pi/2, 0])
    assert np.abs(reg['q'][-1] - q_ref[-1]).max() < 0.01


def test_saturacion_del_actuador():
    dp = DoblePendulo(motores=True)
    t, q_ref = _referencia([1.0, 1.0], T=0.1)
    u_max = [m['tau_pico'] for m in PARAMETROS_DP['motores']]

    def control(t, q, qd, q_ref, qd_ref, qdd_ref, estado):
        return 1000 * (q_ref - q)

    reg = simular_lazo(dp, control, t, q_ref, q0=[0, 0], u_max=u_max)
    assert np.all(np.abs(reg['tau_m']) <= np.array(u_max) + 1e-12)
    assert np.abs(reg['u']).max() > max(u_max)          # el control pidió más de lo que el motor da


def test_el_estado_persiste_entre_muestras():
    dp = DoblePendulo(motores=True)
    t, q_ref = _referencia([-np.pi/2, 0], T=0.02)
    llamadas = []

    def control(t, q, qd, q_ref, qd_ref, qdd_ref, estado):
        estado['n'] = estado.get('n', 0) + 1
        llamadas.append(estado['n'])
        return np.zeros(2)

    simular_lazo(dp, control, t, q_ref)
    assert llamadas == list(range(1, len(t) + 1))
    llamadas.clear()
    simular_lazo(dp, control, t, q_ref)                 # cada simulación arranca con un estado nuevo
    assert llamadas[0] == 1
