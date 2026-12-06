"""myCobot 320: cinemática inversa, modelo de MuJoCo, interpolación cartesiana y apoyo del TP."""
import numpy as np
import pytest
import spatialmath as sm

from robolib.modelos import MyCobot320
from robolib.trayectorias import cartesiano_a_joint, interp_cartesiano

mujoco = pytest.importorskip('mujoco')
from robolib import tp_mycobot as tp  # noqa: E402

ROBOT = MyCobot320()


def test_ikine_analitica():
    rng = np.random.default_rng(0)
    casos = 0
    for _ in range(100):
        q = rng.uniform(-1, 1, 6) * np.deg2rad([170, 120, 148, 120, 169, 180])
        conf = ROBOT.configuracion(q)
        if 0 in conf:
            continue
        T = ROBOT.fkine(q)
        qs = ROBOT.ikine_a(T, conf)
        np.testing.assert_allclose(ROBOT.fkine(qs).A, T.A, atol=1e-10)
        assert np.array_equal(ROBOT.configuracion(qs), conf)
        casos += 1
    assert casos > 50
    with pytest.raises(ValueError):
        ROBOT.ikine_a(sm.SE3(1.0, 0, 0.2))


def _estado_mujoco(archivo, q, qd):
    m = mujoco.MjModel.from_xml_path(archivo)
    d = mujoco.MjData(m)
    d.qpos[:], d.qvel[:] = q, qd
    mujoco.mj_forward(m, d)
    M = np.zeros((6, 6))
    mujoco.mj_fullM(m, d, M)
    return d, M


def test_modelo_mujoco_nominal_igual_a_rtb():
    rng = np.random.default_rng(1)
    for _ in range(3):
        q, qd = rng.uniform(-1, 1, 6), rng.uniform(-1, 1, 6)
        d, M = _estado_mujoco(tp.archivo_modelo(planta=False), q, qd)
        T = ROBOT.fkine(q)
        np.testing.assert_allclose(d.site('extremo').xpos, T.t, atol=1e-12)
        np.testing.assert_allclose(d.site('extremo').xmat.reshape(3, 3), T.R, atol=1e-12)
        np.testing.assert_allclose(M, ROBOT.inertia(q), rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(d.qfrc_bias - d.qfrc_passive, ROBOT.rne(q, qd, np.zeros(6)), atol=1e-9)


def test_planta_difiere_del_nominal():
    q, qd = np.array([0.1, 0.3, -0.8, 0.5, 0.2, 0.1]), np.zeros(6)
    d, M = _estado_mujoco(tp.archivo_modelo(planta=True), q, qd)
    np.testing.assert_allclose(d.site('extremo').xpos, ROBOT.fkine(q).t, atol=1e-12)   # misma cinemática
    assert np.abs(M - ROBOT.inertia(q)).max() > 1e-3                                    # otra dinámica
    assert np.abs(d.qfrc_bias - ROBOT.gravload(q)).max() > 1e-2


def test_interpolacion_cartesiana():
    abajo = sm.SE3.Rx(np.pi)
    poses = [sm.SE3(0.10, 0.20, 0.10) * abajo, sm.SE3(0.10, 0.20, 0.20) * abajo * sm.SE3.Rz(0.5),
             sm.SE3(0.25, 0.20, 0.20) * abajo]
    t, tray, v, w, a, gam = interp_cartesiano(poses, [0.5, 0.6], tacc=0.15)
    np.testing.assert_allclose(tray[-1].A, poses[-1].A, atol=1e-12)        # termina en la última pose
    q, qd, qdd = cartesiano_a_joint(ROBOT, tray, v, w, a, gam, conf=(-1, 1, -1))
    for k in range(0, len(t), 97):
        np.testing.assert_allclose(ROBOT.fkine(q[k]).A, tray[k].A, atol=1e-10)
    Ts = t[1] - t[0]
    np.testing.assert_allclose(np.gradient(q, Ts, axis=0)[2:-2], qd[2:-2], atol=1e-3)
    np.testing.assert_allclose(np.gradient(qd, Ts, axis=0)[2:-2], qdd[2:-2], atol=0.05)


def test_encoder():
    sensor = tp.encoder(Ts=1e-3, bits=12)
    res = 2 * np.pi / 4096
    q1, qd1 = sensor(np.full(6, 0.1), np.zeros(6))
    np.testing.assert_allclose(q1 / res, np.round(q1 / res))
    assert np.all(np.abs(q1 - 0.1) <= res / 2)
    np.testing.assert_allclose(qd1, 0)
    q2, qd2 = sensor(np.full(6, 0.1 + 3 * res), np.zeros(6))
    np.testing.assert_allclose(qd2, 3 * res / 1e-3, rtol=1e-9)
