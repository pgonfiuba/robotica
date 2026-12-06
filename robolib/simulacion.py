"""
Simulación del lazo de control discreto con la dinámica de Robotics Toolbox.

Ver: 06_control_posicion/1.control_PD.ipynb
"""
import numpy as np
from scipy.integrate import solve_ivp


def simular_lazo(robot, control, t, q_ref, qd_ref=None, qdd_ref=None, *, u_max=None,
                 q0=None, qd0=None, rtol=1e-8, atol=1e-10):
    """
    Lazo de control discreto: en cada instante t[k] se mide el estado, se calcula la acción de control y
    se la mantiene constante durante Ts = t[1] - t[0] mientras se integra la dinámica del robot.

    Parámetros
    ----------
    robot : rtb.DHRobot con sus motores (Jm, B, G): la dinámica incluye la inercia de los rotores y el
        rozamiento de los motores.
    control : función u = control(t, q, qd, q_ref, qd_ref, qdd_ref, estado) que devuelve el torque de
        cada motor. ``estado`` es un diccionario, vacío al empezar, donde el controlador puede guardar
        lo que tenga que recordar entre muestras.
    t : (K,) instantes de muestreo [s], equiespaciados.
    q_ref, qd_ref, qdd_ref : (K, n) referencia en cada instante (qd_ref y qdd_ref, opcionales).
    u_max : torque máximo de cada motor [N m] (saturación del actuador). None: sin límite.
    q0, qd0 : estado inicial. Por defecto, el de la referencia en t[0] (qd0 nula si no hay qd_ref).

    Devuelve un diccionario con t, q, qd, u (torque pedido por el control) y tau_m (torque que
    efectivamente entrega el motor, saturado).
    """
    t = np.asarray(t, dtype=float)
    Ts = t[1] - t[0]
    n = robot.n
    G = np.array([link.G for link in robot.links], dtype=float)     # reducciones
    q_ref = np.atleast_2d(q_ref)
    qd_ref = np.zeros_like(q_ref) if qd_ref is None else np.atleast_2d(qd_ref)
    qdd_ref = np.zeros_like(q_ref) if qdd_ref is None else np.atleast_2d(qdd_ref)

    q = np.array(q_ref[0] if q0 is None else q0, dtype=float)
    qd = np.array(qd_ref[0] if qd0 is None else qd0, dtype=float)
    estado = {}
    K = len(t)
    reg = {clave: np.zeros((K, n)) for clave in ('q', 'qd', 'u', 'tau_m')}

    for k in range(K):
        # 1) Medición
        reg['q'][k], reg['qd'][k] = q, qd
        # 2) Ley de control
        u = np.asarray(control(t[k], q, qd, q_ref[k], qd_ref[k], qdd_ref[k], estado), dtype=float)
        # 3) Actuador: el motor entrega como máximo u_max
        tau_m = u if u_max is None else np.clip(u, -np.asarray(u_max), np.asarray(u_max))
        reg['u'][k], reg['tau_m'][k] = u, tau_m
        # 4) Planta: se integra la dinámica durante Ts con el torque constante (en la junta: G u)
        sol = solve_ivp(lambda _, x: np.r_[x[n:], robot.accel(x[:n], x[n:], G * tau_m)],
                        [0, Ts], np.r_[q, qd], rtol=rtol, atol=atol)
        q, qd = sol.y[:n, -1], sol.y[n:, -1]

    reg['t'] = t
    return reg


def simular_mujoco(model, control, t, q_ref, qd_ref=None, qdd_ref=None, *, q0=None, qd0=None, juntas=None,
                   sensor=None, perturbacion=None, entorno=None, en_vivo=False, camara=None):
    """
    Lazo de control discreto con MuJoCo. En cada instante t[k] se mide el estado del robot, se calcula la
    acción de control y se la aplica (constante) mientras MuJoCo integra Ts = t[1] - t[0].

    Parámetros
    ----------
    model : mujoco.MjModel. Por defecto se miden las primeras ``model.nu`` coordenadas (las juntas del robot,
        un actuador por junta); si la escena tiene otros cuerpos libres, sus coordenadas van después.
    control : función u = control(t, q, qd, q_ref, qd_ref, qdd_ref, estado), con u el torque de cada motor
        (la entrada de los actuadores, data.ctrl). ``estado`` empieza vacío en cada simulación.
    q0, qd0 : posición y velocidad inicial de las juntas medidas (por defecto, las de la referencia en t[0]).
    juntas : nombres de las juntas que se miden, si no son las primeras model.nu (por ejemplo, las del
        eslabón y las del motor en un robot con juntas elásticas). En ese caso hay que dar q0.
    sensor : función (q, qd) -> (q_med, qd_med), opcional: lo que miden los sensores a partir del estado real
        (por ejemplo, un encoder que cuantiza la posición y una velocidad estimada por diferencias). El
        controlador recibe la medición; el registro guarda el estado real (q, qd) y la medición (q_med, qd_med).
    perturbacion : función f(t) -> [Fx, Fy, Fz] [N], fuerza aplicada en el sitio 'extremo' (opcional).
    entorno : función f(t, model, data), opcional, que se llama al empezar cada período: lo que hace el
        entorno sin que el controlador lo sepa (por ejemplo, activar la restricción que suelda un objeto a
        la pinza).
    en_vivo : si es True, abre el visor de MuJoCo y simula en tiempo real (no funciona en Colab). Cerrando
        la ventana se termina la simulación.
    camara : nombre de la cámara del modelo con la que arranca el visor (por defecto, la cámara libre).

    Devuelve un diccionario con t, q, qd, u (torque pedido), tau_m (torque que entrega cada motor, ya
    saturado por ctrlrange), F (perturbación) y qpos (todas las coordenadas, para los videos).

    Ver: 06_control_posicion/5a.control_PD_mujoco_ideal.ipynb
    """
    import time
    import mujoco
    if en_vivo:
        import mujoco.viewer

    t = np.asarray(t, dtype=float)
    Ts = t[1] - t[0]
    n_sub = round(Ts / model.opt.timestep)               # pasos de física por período de control
    assert abs(n_sub * model.opt.timestep - Ts) < 1e-12, 'Ts debe ser múltiplo de timestep'
    n = model.nu
    if juntas is None:
        i_q = i_v = np.arange(n)
    else:
        i_q = np.array([model.jnt_qposadr[model.joint(j).id] for j in juntas])
        i_v = np.array([model.jnt_dofadr[model.joint(j).id] for j in juntas])
    q_ref = np.atleast_2d(q_ref)
    qd_ref = np.zeros_like(q_ref) if qd_ref is None else np.atleast_2d(qd_ref)
    qdd_ref = np.zeros_like(q_ref) if qdd_ref is None else np.atleast_2d(qdd_ref)
    id_sitio = model.site('extremo').id
    id_cuerpo = model.site_bodyid[id_sitio]

    data = mujoco.MjData(model)
    data.qpos[i_q] = q_ref[0] if q0 is None else q0
    data.qvel[i_v] = (qd_ref[0] if juntas is None else 0) if qd0 is None else qd0
    mujoco.mj_forward(model, data)
    estado = {}
    viewer = None
    if en_vivo:                                         # el visor muestra el MISMO data que se simula
        viewer = mujoco.viewer.launch_passive(model, data)
        if camara is not None:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = model.camera(camara).id

    K = len(t)
    reg = {clave: np.zeros((K, len(i_q))) for clave in ('q', 'qd', 'q_med', 'qd_med')}
    reg.update({clave: np.zeros((K, n)) for clave in ('u', 'tau_m')})
    reg['F'] = np.zeros((K, 3))
    reg['qpos'] = np.zeros((K, model.nq))
    t_real0 = time.perf_counter()

    try:
        for k in range(K):
            if entorno is not None:
                entorno(t[k], model, data)
            # 1) Medición
            reg['q'][k], reg['qd'][k] = data.qpos[i_q], data.qvel[i_v]
            reg['qpos'][k] = data.qpos
            if sensor is None:
                q_med, qd_med = reg['q'][k].copy(), reg['qd'][k].copy()
            else:
                q_med, qd_med = sensor(reg['q'][k].copy(), reg['qd'][k].copy())
            reg['q_med'][k], reg['qd_med'][k] = q_med, qd_med
            # 2) Ley de control
            u = control(t[k], q_med, qd_med, q_ref[k], qd_ref[k], qdd_ref[k], estado)
            reg['u'][k] = u
            # 3) Actuación (constante durante Ts) y perturbación
            data.ctrl[:] = u
            data.qfrc_applied[:] = 0
            if perturbacion is not None:
                reg['F'][k] = perturbacion(t[k])
                mujoco.mj_applyFT(model, data, reg['F'][k], np.zeros(3), data.site_xpos[id_sitio],
                                  id_cuerpo, data.qfrc_applied)
            mujoco.mj_step(model, data, nstep=n_sub)
            reg['tau_m'][k] = data.actuator_force          # torque que entregó cada motor

            # Visor: sincroniza y espera para ir en tiempo real
            if viewer is not None:
                viewer.sync()
                espera = t_real0 + t[k] + Ts - time.perf_counter()
                if espera > 0:
                    time.sleep(espera)
                if not viewer.is_running():
                    reg = {clave: valor[:k + 1] for clave, valor in reg.items()}
                    t = t[:k + 1]
                    break
    finally:
        if viewer is not None:
            viewer.close()

    reg['t'] = t
    return reg
