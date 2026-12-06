"""
Genera el modelo de MuJoCo del myCobot 320 (mycobot320.xml) a partir de robolib.modelos.

    python generar.py           # los MJCF, desde PARAMETROS_MYCOBOT y SERVOS_MYCOBOT

Genera dos modelos:
    mycobot320.xml  el robot NOMINAL: los mismos parámetros que robolib.modelos.MyCobot320;
    planta.xml      la planta del TP de control: el mismo robot con parámetros que difieren de los nominales
                    (como un robot real respecto de su modelo), generados al azar con una semilla fija.

Cada cuerpo de MuJoCo tiene la terna DH i-1 girada por la junta i (el origen sobre el eje de la junta): así el
modelo tiene la misma cinemática y la misma dinámica que robolib.modelos.MyCobot320.

Las mallas (mallas/*.stl) y las propiedades de masa de PARAMETROS_MYCOBOT se obtuvieron, una vez, de las mallas
COLLADA del URDF del robot (TP/mycobot_320_m5_2022 en el commit 2e4de76 del repositorio):
    - el URDF tiene la base girada 180° alrededor de z respecto de la terna base DH;
    - cada malla se expresó en la terna de su cuerpo y se simplificó (la de la base se rehízo por vóxeles);
    - masa: los servos (hoja de datos) en el eje de su junta, sobre el eslabón anterior; el resto de la masa total
      (3.3 kg) con densidad uniforme sobre la envolvente convexa de cada malla.
"""
from pathlib import Path

import numpy as np
import spatialmath as sm

from robolib.modelos import PARAMETROS_MYCOBOT, SERVOS_MYCOBOT

AQUI = Path(__file__).parent
COLORES = ['0.12 0.47 0.71', '1.0 0.5 0.05', '0.17 0.63 0.17', '0.84 0.15 0.16', '0.58 0.4 0.74', '0.55 0.34 0.29']


def _L(d, a, alpha):
    """Transformación fija de un eslabón DH: Tz(d) Tx(a) Rx(alpha)."""
    return sm.SE3.Tz(d) * sm.SE3.Tx(a) * sm.SE3.Rx(alpha)


def _pos_quat(T):
    q = sm.UnitQuaternion(T.R)
    num = lambda v: ' '.join(f'{x:.6g}' for x in v)
    return num(T.t), num(np.r_[q.s, q.v])


def _perturbar(p, servos, semilla):
    """Copia de los parámetros con diferencias al azar: masas, centros de masa, inercias y motores."""
    import copy
    rng = np.random.default_rng(semilla)
    p, servos = copy.deepcopy(p), copy.deepcopy(servos)
    for e in p['eslabones']:
        f = rng.uniform(0.85, 1.15)
        e['m'] = e['m'] * f
        e['r'] = tuple(np.array(e['r']) + rng.uniform(-0.005, 0.005, 3))
        e['I'] = tuple(np.array(e['I']) * f * rng.uniform(0.9, 1.1))
    for s in servos.values():
        s['Jm'] = s['Jm'] * rng.uniform(0.7, 1.3)
        s['B'] = s['B'] * rng.uniform(0.5, 1.5)
    return p, servos


def generar_mjcf(archivo=AQUI / 'mycobot320.xml', semilla=None):
    """MJCF del robot nominal o, con una semilla, de una planta con parámetros distintos de los nominales."""
    p, SERVOS = PARAMETROS_MYCOBOT, SERVOS_MYCOBOT
    if semilla is not None:
        p, SERVOS = _perturbar(p, SERVOS, semilla)
    dh, qlim = p['DH'], p['qlim']
    cuerpos, actuadores = [], []
    for i in range(6):
        d, a, alpha, offset = dh[i]
        sv = SERVOS[p['servos'][i]]
        e = p['eslabones'][i]
        # Cuerpo i (relativo al anterior): L_(i-1) Rz(offset_i)
        T_rel = (_L(*dh[i - 1][:3]) if i > 0 else sm.SE3()) * sm.SE3.Rz(offset)
        pos, quat = _pos_quat(T_rel)
        # Inercia: del centro de masa en la terna DH i a la terna del cuerpo i
        L = _L(d, a, alpha)
        cm = np.ravel(L * np.array(e['r']))
        Ixx, Iyy, Izz, Ixy, Iyz, Ixz = e['I']
        I = np.array([[Ixx, Ixy, Ixz], [Ixy, Iyy, Iyz], [Ixz, Iyz, Izz]])
        Ic = L.R @ I @ L.R.T
        full = f'{Ic[0, 0]:.6g} {Ic[1, 1]:.6g} {Ic[2, 2]:.6g} {Ic[0, 1]:.6g} {Ic[0, 2]:.6g} {Ic[1, 2]:.6g}'
        lo, hi = np.deg2rad(qlim[i])
        armature, damping = sv['Jm'] * sv['N']**2, sv['B']
        sitio = ''
        if i == 5:
            spos, squat = _pos_quat(L)
            sitio = f'\n{"  " * (i + 3)}<site name="extremo" pos="{spos}" quat="{squat}" size="0.008" rgba="0.2 0.2 0.2 1"/>'
        cuerpos.append((
            f'{"  " * (i + 2)}<body name="link{i + 1}" pos="{pos}" quat="{quat}">\n'
            f'{"  " * (i + 3)}<!-- Servo {p["servos"][i]}: N = {sv["N"]}, armature = Jm N^2 (Jm estimada), '
            f'damping = B (de la hoja de datos) -->\n'
            f'{"  " * (i + 3)}<joint name="q{i + 1}" range="{lo:.5f} {hi:.5f}" armature="{armature:.8g}" '
            f'damping="{damping:.4g}"/>\n'
            f'{"  " * (i + 3)}<inertial pos="{cm[0]:.6g} {cm[1]:.6g} {cm[2]:.6g}" mass="{e["m"]:.6g}" '
            f'fullinertia="{full}"/>\n'
            f'{"  " * (i + 3)}<geom name="link{i + 1}" mesh="link{i + 1}" material="eje{i + 1}"/>{sitio}'))
        actuadores.append(f'    <motor name="motor{i + 1}" joint="q{i + 1}" gear="{sv["N"]}" '
                          f'ctrlrange="{-sv["tau_pico"] / sv["N"]:.5g} {sv["tau_pico"] / sv["N"]:.5g}"/>'
                          f'   <!-- {p["servos"][i]}: torque pico {sv["tau_pico"]} N m a la salida -->')

    descripcion = ('Robot NOMINAL: los mismos parámetros que robolib.modelos.MyCobot320.' if semilla is None else
                   'PLANTA del TP de control: sus parámetros difieren de los nominales, como los de un robot real.')
    cadena = '\n'.join(cuerpos) + '\n' + '\n'.join(f'{"  " * (i + 2)}</body>' for i in reversed(range(6)))
    materiales = '\n'.join(f'    <material name="eje{i + 1}" rgba="{c} 1" specular="0.3"/>' for i, c in enumerate(COLORES))
    mallas = '\n'.join(f'    <mesh name="{n}" file="{n}.stl"/>' for n in ['base'] + [f'link{i}' for i in range(1, 7)])

    xml = f'''<mujoco model="mycobot320">
  <!-- =====================================================================
       myCobot 320 (Elephant Robotics). ARCHIVO GENERADO por generar.py a partir de robolib.modelos:
       no editar a mano. Unidades SI. Ángulos en radianes.
       {descripcion}
       Cada cuerpo tiene la terna DH i-1 girada por la junta i: q = 0 es la misma postura que en el robot real
       y en robolib.modelos.MyCobot320.
       Actuadores: la entrada (data.ctrl) es el TORQUE DEL MOTOR de cada servo; gear = reducción N.
       ===================================================================== -->
  <compiler angle="radian" meshdir="mallas" autolimits="true"/>
  <option timestep="1e-4" gravity="0 0 -9.8" integrator="RK4"/>

  <visual>
    <global offwidth="800" offheight="800"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5" specular="0 0 0"/>
  </visual>
  <asset>
    <texture name="cielo" type="skybox" builtin="gradient" rgb1="0.75 0.85 0.95" rgb2="0.98 0.98 1"
             width="256" height="256"/>
    <texture name="piso" type="2d" builtin="checker" rgb1="0.82 0.82 0.82" rgb2="0.9 0.9 0.9"
             width="300" height="300"/>
    <material name="piso" texture="piso" texrepeat="10 10"/>
    <material name="base" rgba="0.3 0.3 0.3 1"/>
{materiales}
{mallas}
  </asset>

  <default>
    <joint type="hinge" axis="0 0 1"/>
    <geom type="mesh" contype="0" conaffinity="0"/>
  </default>

  <worldbody>
    <light directional="true" pos="0.5 -0.5 1.5" dir="-0.3 0.3 -1" diffuse="0.5 0.5 0.5"/>
    <geom name="piso" type="plane" size="0.6 0.6 0.01" material="piso"/>
    <camera name="frente" pos="0.75 -0.6 0.5" xyaxes="0.62 0.785 0 -0.3 0.24 0.92"/>
    <camera name="lateral" pos="0.15 -0.85 0.28" xyaxes="1 0 0 0 0 1"/>
    <geom name="base" mesh="base" material="base"/>
{cadena}
  </worldbody>

  <actuator>
{chr(10).join(actuadores)}
  </actuator>
</mujoco>
'''
    Path(archivo).write_text(xml)
    return archivo


if __name__ == '__main__':
    print('Escrito:', generar_mjcf())
    print('Escrito:', generar_mjcf(AQUI / 'planta.xml', semilla=2027))
