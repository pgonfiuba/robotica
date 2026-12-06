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


DP_MOTORES_XML = """
<mujoco>
  <option timestep="1e-4" gravity="0 -9.8 0" integrator="RK4"/>
  <default><joint type="hinge" axis="0 0 1"/></default>
  <worldbody>
    <body name="link1">
      <joint name="q1" armature="0.0014" damping="0.005"/>
      <inertial pos="0.1 0 0" mass="0.2376" diaginertia="1.584e-05 9.6624e-04 9.6624e-04"/>
      <body name="motor2" pos="0.2 0 0">
        <inertial pos="0 0 0" mass="0.25" diaginertia="8.47656e-05 8.47656e-05 1.95313e-05"/>
      </body>
      <body name="link2" pos="0.2 0 0">
        <joint name="q2" armature="0.00011" damping="0.0005"/>
        <inertial pos="0.1 0 0" mass="0.2376" diaginertia="1.584e-05 9.6624e-04 9.6624e-04"/>
        <site name="extremo" pos="0.2 0 0"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor joint="q1" gear="10" ctrlrange="-1 1"/>
    <motor joint="q2" gear="10" ctrlrange="-0.25 0.25"/>
  </actuator>
</mujoco>
"""


def test_mujoco_coincide_con_rtb():
    """El modelo con motores en MuJoCo y DoblePendulo(motores=True) dan la misma dinámica."""
    import mujoco
    from robolib.simulacion import simular_mujoco
    model = mujoco.MjModel.from_xml_string(DP_MOTORES_XML)
    data = mujoco.MjData(model)
    dp = DoblePendulo(motores=True)
    q, qd = np.array([0.3, -1.1]), np.array([0.7, 0.2])
    data.qpos[:], data.qvel[:] = q, qd
    mujoco.mj_forward(model, data)
    M = np.zeros((2, 2))
    mujoco.mj_fullM(model, data, M)
    assert np.allclose(M, dp.inertia(q), atol=1e-12)
    assert np.allclose(data.qfrc_bias, dp.coriolis(q, qd) @ qd + dp.gravload(q), atol=1e-12)
    assert np.allclose(data.qfrc_passive, dp.friction(qd), atol=1e-12)

    # Lazo cerrado con PD + gravedad: converge y respeta la saturación de los motores
    G = np.array([l.G for l in dp.links])
    t, q_ref = _referencia([-np.pi/2 + 0.2, 0.1])
    reg = simular_mujoco(model, lambda t, q, qd, qr, qdr, qddr, e: 5 * (qr - q) - 0.1 * qd + dp.gravload(q) / G,
                         t, q_ref, q0=[-np.pi/2, 0])
    assert np.abs(reg['q'][-1] - q_ref[-1]).max() < 0.01
    assert np.all(np.abs(reg['tau_m']) <= np.array([1, 0.25]) + 1e-12)
