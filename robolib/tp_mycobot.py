"""
Apoyo para el TP de control del myCobot 320: la planta, la rutina estándar, los sensores y la evaluación.

Ver: TP/2_control_mycobot
"""
from importlib.resources import files

import numpy as np
import spatialmath as sm

from .modelos import MyCobot320, PARAMETROS_MYCOBOT, SERVOS_MYCOBOT
from .trayectorias import cartesiano_a_joint, interp_cartesiano

# Cotas de error de posición del extremo
COTA_MOVIMIENTO = 2e-3      # [m] durante toda la rutina
COTA_ESPERA = 1e-3          # [m] mientras la referencia está detenida
CONFIGURACION = (-1, 1, -1)  # hombro, codo, muñeca durante la rutina


def archivo_modelo(planta=True):
    """
    Ruta del modelo de MuJoCo. planta=True: la planta del TP (parámetros que difieren de los nominales, como en
    un robot real). planta=False: el robot nominal, con los parámetros de robolib.modelos.MyCobot320.
    """
    return str(files('robolib') / 'modelos_mujoco' / 'mycobot320' / ('planta.xml' if planta else 'mycobot320.xml'))


def puntos_rutina():
    """Las cuatro poses de la rutina (herramienta hacia abajo): A abajo, A arriba, B arriba, B abajo."""
    robot = MyCobot320()
    abajo = sm.SE3.Rx(np.pi)
    q6 = robot.ikine_a(sm.SE3(0.10, 0.20, 0.10) * abajo, CONFIGURACION)[5]
    abajo = abajo * sm.SE3.Rz(-q6)                    # herramienta girada para que q6 = 0 en A
    y, x_A, x_B, z_b, z_a = 0.20, 0.10, 0.25, 0.10, 0.20
    return {'A_b': sm.SE3(x_A, y, z_b) * abajo, 'A_a': sm.SE3(x_A, y, z_a) * abajo,
            'B_a': sm.SE3(x_B, y, z_a) * abajo, 'B_b': sm.SE3(x_B, y, z_b) * abajo}


def rutina_estandar(escala=1.0, ciclos=2, Ts=1e-3):
    """
    Rutina de pick-and-place sin objeto: desde A abajo, subir en Z, desplazarse en X hasta B, bajar, esperar, subir,
    volver a A, bajar y esperar. Se repite ``ciclos`` veces.

    escala : factor de tiempo. 1: tiempos estándar (tramos verticales de 0.4 s, horizontales de 0.5 s, esperas de
        0.5 s; ciclo de 3.75 s). Menor que 1: más rápida.

    Devuelve un diccionario con t, poses, p_ref (posición del extremo), v_ref, q_ref, qd_ref, qdd_ref, espera
    (máscara de las muestras con la referencia detenida) y t_ciclo.
    """
    P = puntos_rutina()
    T_vert, T_horiz, T_espera, tacc = 0.4 * escala, 0.5 * escala, 0.5 * escala, 0.15 * escala
    poses, Td = [P['A_b']], []
    for _ in range(ciclos):
        for nombre, T in (('A_a', T_vert), ('B_a', T_horiz), ('B_b', T_vert), ('B_b', T_espera),
                          ('B_a', T_vert), ('A_a', T_horiz), ('A_b', T_vert), ('A_b', T_espera)):
            poses.append(P[nombre])
            Td.append(T)
    t, tray, v, w, a, gam = interp_cartesiano(poses, Td, tacc=tacc, Ts=Ts)
    q, qd, qdd = cartesiano_a_joint(MyCobot320(), tray, v, w, a, gam, conf=CONFIGURACION)
    return {'t': t, 'poses': tray, 'p_ref': np.array([T.t for T in tray]), 'v_ref': v,
            'q_ref': q, 'qd_ref': qd, 'qdd_ref': qdd,
            'espera': np.linalg.norm(v, axis=1) < 1e-9, 't_ciclo': t[-1] / ciclos}


def encoder(Ts=1e-3, bits=12):
    """
    Sensor de los servos: encoder magnético de ``bits`` bits por vuelta (12 bits: 0.088°) a la salida del reductor.
    La velocidad se estima por diferencias de la posición medida. Devuelve la función sensor(q, qd) de
    simular_mujoco.
    """
    resolucion = 2 * np.pi / 2**bits
    previa = {}

    def sensor(q, qd):
        q_med = np.round(q / resolucion) * resolucion
        qd_med = np.zeros_like(q) if 'q' not in previa else (q_med - previa['q']) / Ts
        previa['q'] = q_med
        return q_med, qd_med

    return sensor


def evaluar(rutina, reg, mostrar=True):
    """
    Métricas del TP para una simulación de la rutina (``reg`` de simular_mujoco):

    - error de posición del extremo (con la posición REAL de las juntas) durante toda la rutina y durante las
      esperas, frente a las cotas COTA_MOVIMIENTO y COTA_ESPERA;
    - tiempo de ciclo;
    - velocidad máxima de las juntas y del extremo en la referencia, frente a los límites del robot;
    - saturación de los motores (fracción del tiempo en el torque pico) y torque eficaz frente al nominal de cada
      servo (calentamiento).
    """
    robot = MyCobot320()
    servos = [SERVOS_MYCOBOT[s] for s in PARAMETROS_MYCOBOT['servos']]
    N = np.array([s['N'] for s in servos])
    p = np.array([T.t for T in robot.fkine(reg['q'])])
    e = np.linalg.norm(rutina['p_ref'] - p, axis=1)
    tau = reg['tau_m'] * N                             # torque a la salida de cada servo
    m = {
        'e_max': e.max(),
        'e_espera_max': e[rutina['espera']].max(),
        't_ciclo': rutina['t_ciclo'],
        'qd_max': np.abs(rutina['qd_ref']).max(),
        'v_max': np.linalg.norm(rutina['v_ref'], axis=1).max(),
        'saturacion': np.mean(np.abs(reg['u']) > np.array([s['tau_pico'] for s in servos]) / N, axis=0),
        'tau_eficaz': np.sqrt((tau**2).mean(axis=0)) / np.array([s['tau_nom'] for s in servos]),
        'e': e,
    }
    m['cumple'] = bool(m['e_max'] <= COTA_MOVIMIENTO and m['e_espera_max'] <= COTA_ESPERA
                       and m['qd_max'] <= PARAMETROS_MYCOBOT['velocidad_max']
                       and m['v_max'] <= PARAMETROS_MYCOBOT['velocidad_extremo_max']
                       and np.all(m['tau_eficaz'] <= 1) and np.all(m['saturacion'] == 0))
    if mostrar:
        ok = lambda c: 'sí' if c else 'NO'
        print(f"Error del extremo, máximo:          {1e3 * m['e_max']:7.2f} mm   (cota {1e3 * COTA_MOVIMIENTO} mm)  "
              f"{ok(m['e_max'] <= COTA_MOVIMIENTO)}")
        print(f"Error del extremo, en las esperas:  {1e3 * m['e_espera_max']:7.2f} mm   (cota {1e3 * COTA_ESPERA} mm)  "
              f"{ok(m['e_espera_max'] <= COTA_ESPERA)}")
        print(f"Velocidad máxima de las juntas:     {np.rad2deg(m['qd_max']):7.1f} °/s  "
              f"(límite {np.rad2deg(PARAMETROS_MYCOBOT['velocidad_max']):.0f} °/s)")
        print(f"Velocidad máxima del extremo:       {m['v_max']:7.2f} m/s  "
              f"(límite {PARAMETROS_MYCOBOT['velocidad_extremo_max']} m/s)")
        print(f"Saturación de los motores [%]:      {np.round(100 * m['saturacion'], 1)}")
        print(f"Torque eficaz / nominal:            {np.round(m['tau_eficaz'], 2)}")
        print(f"Tiempo de ciclo:                    {m['t_ciclo']:7.2f} s")
        print(f"¿Cumple?                            {ok(m['cumple'])}")
    return m
