"""Pruebas del modelo del doble péndulo."""
import numpy as np
import pytest
import spatialmath as sm

from robolib.modelos import DoblePendulo, PARAMETROS_DP, eslabones_dp


def _iguales(e1, e2):
    return e1['m'] == e2['m'] and e1['x_cm'] == e2['x_cm'] and np.allclose(e1['I'], e2['I'])


def test_eslabon_de_aluminio():
    """Barra maciza de aluminio 20x20 mm, 0.22 m de largo total."""
    e = eslabones_dp(motores=False)
    assert e[0]['m'] == pytest.approx(2700 * 0.02**2 * 0.22)
    assert e[0]['x_cm'] == pytest.approx(0.1)
    assert e[0]['I'][2] == pytest.approx(e[0]['m'] * (0.22**2 + 0.02**2) / 12)
    assert _iguales(e[0], e[1])


def test_motor2_sobre_eslabon1():
    """Con motores, el eslabón 1 suma la masa del motor 2 en su extremo; el 2 no cambia."""
    sin, con = eslabones_dp(False), eslabones_dp(True)
    m_mot = PARAMETROS_DP['motor2_montaje']['m']
    assert con[0]['m'] == pytest.approx(sin[0]['m'] + m_mot)
    assert sin[0]['x_cm'] < con[0]['x_cm'] < PARAMETROS_DP['a']
    assert con[0]['I'][2] > sin[0]['I'][2]
    assert _iguales(con[1], sin[1])


def test_inercias_fisicamente_posibles():
    """Desigualdad triangular de los momentos principales (la exige MuJoCo)."""
    for motores in (False, True):
        for e in eslabones_dp(motores):
            Ixx, Iyy, Izz = e['I']
            assert Ixx + Iyy >= Izz and Iyy + Izz >= Ixx and Ixx + Izz >= Iyy


def test_motores_en_la_dinamica():
    """Con motores, M(q) suma Jm*G^2 en la diagonal respecto de la misma masa sin rotores."""
    dp = DoblePendulo(motores=True)
    q = np.array([0.3, 1.1])
    M = dp.inertia(q)
    sin_rotor = DoblePendulo(motores=True)
    for link in sin_rotor.links:
        link.Jm = 0
    G = PARAMETROS_DP['G']
    Jm = [m['Jm'] for m in PARAMETROS_DP['motores']]
    assert np.allclose(np.diag(M - sin_rotor.inertia(q)), np.array(Jm) * G**2)


def test_sin_motores_no_tiene_actuadores():
    dp = DoblePendulo(motores=False)
    for link in dp.links:
        assert link.Jm == 0 and link.B == 0


@pytest.mark.parametrize('codo', [+1, -1])
def test_ikine_a_inversa_de_fkine(codo):
    dp = DoblePendulo()
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = rng.uniform(-np.pi, np.pi, 2)
        q[1] = codo * abs(q[1]) if abs(q[1]) > 1e-3 else codo * 0.5
        T = dp.fkine(q)
        q_ik = dp.ikine_a(T, codo=codo)
        assert np.allclose(dp.fkine(q_ik).t, T.t, atol=1e-9)
        assert np.sign(q_ik[1]) == codo


def test_ikine_a_acepta_tupla():
    dp = DoblePendulo()
    q = dp.ikine_a((0.25, 0.1))
    assert np.allclose(dp.fkine(q).t[:2], [0.25, 0.1])


def test_ikine_a_fuera_de_alcance():
    with pytest.raises(ValueError, match='no es alcanzable'):
        DoblePendulo().ikine_a(sm.SE3(0.5, 0, 0))


def test_ikine_a_origen():
    assert np.allclose(DoblePendulo().ikine_a((0, 0)), [0, np.pi])
