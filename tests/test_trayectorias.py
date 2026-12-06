"""Pruebas de los perfiles de tramo y la interpolación multi-segmento."""
import numpy as np
import pytest

from robolib.trayectorias import tramo_trapezoidal, tramo_Sprofile, interp_joint

PUNTOS = np.deg2rad([[0, 0], [90, 45], [0, -45], [0, 0]])
TACC, TS = 0.1, 1e-3


@pytest.mark.parametrize('tramo', [tramo_trapezoidal,
                                   lambda *a: tramo_Sprofile(*a, orden=4),
                                   lambda *a: tramo_Sprofile(*a, orden=6)])
def test_interp_joint_se_detiene_en_el_ultimo_punto(tramo):
    t, q, qd, qdd = interp_joint(PUNTOS, [1, 0, 0], vmax=np.deg2rad(150), tacc=TACC, Ts=TS, tramo=tramo)
    assert np.allclose(q[0], PUNTOS[0], atol=1e-3)
    assert np.allclose(q[-1], PUNTOS[-1], atol=1e-9)
    assert np.allclose(qd[-1], 0, atol=1e-9)
    assert np.all(np.diff(t) > 0)


@pytest.mark.parametrize('tramo', [tramo_trapezoidal, lambda *a: tramo_Sprofile(*a, orden=4)])
def test_velocidad_es_la_derivada_de_la_posicion(tramo):
    t, q, qd, qdd = interp_joint(PUNTOS, [1, 0.5, 0.5], tacc=TACC, Ts=TS, tramo=tramo)
    assert np.abs(np.gradient(q, TS, axis=0)[1:-1] - qd[1:-1]).max() < 0.05
    assert np.abs(np.diff(qd, axis=0)).max() < 0.05      # velocidad continua


def test_respeta_vmax():
    vmax = np.deg2rad(50)
    t, q, qd, qdd = interp_joint(PUNTOS, [0.1, 0.1, 0.1], vmax=vmax, tacc=TACC, Ts=TS)
    assert np.abs(qd).max() <= vmax + 1e-9


def test_Sprofile_tiene_aceleracion_continua_y_trapezoidal_no():
    def salto_max(tramo):
        _, _, _, qdd = interp_joint(PUNTOS, [1, 1, 1], tacc=TACC, Ts=TS, tramo=tramo)
        return np.abs(np.diff(qdd, axis=0)).max()
    assert salto_max(lambda *a: tramo_Sprofile(*a, orden=4)) < 0.1 * salto_max(tramo_trapezoidal)


def test_tramo_escalar():
    q, qd, qdd = tramo_Sprofile(0.0, 0.0, 1.0, 2.0, 1.0, 0.1)
    assert np.isscalar(q) or np.ndim(q) == 0


def test_Sprofile_orden_invalido():
    with pytest.raises(ValueError):
        tramo_Sprofile(0.0, 0, 1, 2, 1, 0.1, orden=3)
