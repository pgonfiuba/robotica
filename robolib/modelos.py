"""
Modelos de los robots que se usan a lo largo del curso.

Cada robot tiene una única definición, usada por todas las notebooks.
Unidades SI; ángulos en radianes; parámetros de Denavit-Hartenberg estándar.
"""
import math

import numpy as np
import roboticstoolbox as rtb
import spatialmath as sm

# =============================================================================
# Doble péndulo (robot plano 2R)
# =============================================================================
#
# Eslabones: barras macizas de aluminio de sección cuadrada.
# Motores: genéricos, con valores típicos de catálogo (sin marca ni modelo).
# Ver CONVENCIONES.md, sección 3.

PARAMETROS_DP = {
    # Geometría de cada eslabón (los dos son iguales)
    'a': 0.2,          # distancia entre ejes [m]
    'w': 0.02,         # lado de la sección cuadrada [m]
    'rho': 2700.0,     # densidad del aluminio [kg/m^3]
    # Transmisión (igual en ambos ejes)
    'G': 10,
    # Motores, valores del lado del motor
    'motores': [
        {'Jm': 1.4e-5,     # inercia del rotor [kg m^2]
         'B': 5e-5,        # rozamiento viscoso [N m s/rad]
         'tau_nom': 0.18,  # torque nominal (continuo) [N m]
         'tau_pico': 1.0},  # torque pico [N m]
        {'Jm': 1.1e-6,
         'B': 5e-6,
         'tau_nom': 0.03,
         'tau_pico': 0.25},
    ],
    # Motor 2 + reductor, montado en el extremo del eslabón 1 (cilindro sobre el eje 2)
    'motor2_montaje': {
        'm': 0.25,         # masa [kg]
        'r': 0.0125,       # radio [m]
        'h': 0.06,         # largo [m]
    },
}


def _inercia_barra(m, largo, w):
    """Inercia de una barra prismática de sección cuadrada respecto de su centro de masa.
    Eje x a lo largo de la barra. Devuelve (Ixx, Iyy, Izz)."""
    Ixx = m * (w**2 + w**2) / 12
    Iyy = Izz = m * (largo**2 + w**2) / 12
    return np.array([Ixx, Iyy, Izz])


def _inercia_cilindro(m, r, h):
    """Inercia de un cilindro macizo de eje z respecto de su centro de masa. Devuelve (Ixx, Iyy, Izz)."""
    Ixx = Iyy = m * (3 * r**2 + h**2) / 12
    Izz = m * r**2 / 2
    return np.array([Ixx, Iyy, Izz])


def eslabones_dp(motores=False):
    """
    Masa, centro de masa e inercia de los eslabones del doble péndulo.

    Los centros de masa se miden desde la junta de cada eslabón, a lo largo del eslabón.
    Con ``motores=True``, el eslabón 1 incluye al motor 2 montado en su extremo
    (teorema de Steiner para combinar las inercias).

    Devuelve una lista de dos diccionarios con 'm' [kg], 'x_cm' [m] e 'I' = (Ixx, Iyy, Izz) [kg m^2].
    """
    p = PARAMETROS_DP
    a, w = p['a'], p['w']
    largo = a + w                          # la barra sobresale w/2 de cada eje
    m = p['rho'] * w * w * largo
    barra = {'m': m, 'x_cm': a / 2, 'I': _inercia_barra(m, largo, w)}
    eslabones = [dict(barra), dict(barra)]

    if motores:
        mot = p['motor2_montaje']
        m_t = barra['m'] + mot['m']
        x_cm = (barra['m'] * barra['x_cm'] + mot['m'] * a) / m_t
        d_b = barra['x_cm'] - x_cm               # distancia de cada parte al nuevo CM (sobre x)
        d_m = a - x_cm
        steiner = lambda m_i, d: m_i * d**2 * np.array([0, 1, 1])   # traslación sobre x
        I = (barra['I'] + steiner(barra['m'], d_b)
             + _inercia_cilindro(mot['m'], mot['r'], mot['h']) + steiner(mot['m'], d_m))
        eslabones[0] = {'m': m_t, 'x_cm': x_cm, 'I': I}
    return eslabones


def parametros_lagrange_dp(motores=False):
    """
    Parámetros del doble péndulo para ``robolib.dinamica_simbolica``: ternas DH distales, momentos de
    primer orden y de inercia respecto del ORIGEN de la terna de cada eslabón (en su extremo).

    Devuelve (DH, parametros), dos diccionarios {i: {...}}.

    Ver: 05_dinamica/1.dinamica_simbolica.ipynb
    """
    p = PARAMETROS_DP
    a = p['a']
    DH = {i: {'a': a, 'alpha': 0, 'd': 0, 'tipo': 'r'} for i in range(2)}
    parametros = {}
    for i, e in enumerate(eslabones_dp(motores)):
        m = e['m']
        xg = e['x_cm'] - a                       # centro de masa en la terna DH (en el extremo del eslabón)
        Ixx, Iyy, Izz = e['I']                   # respecto del centro de masa
        parametros[i] = {'m': m, 'mxg': m * xg, 'myg': 0, 'mzg': 0,
                         'Ioxx': Ixx,                         # Steiner: traslación sobre x
                         'Ioyy': Iyy + m * xg**2,
                         'Iozz': Izz + m * xg**2,
                         'Ioxy': 0, 'Ioxz': 0, 'Ioyz': 0}
        if motores:
            mot = p['motores'][i]
            parametros[i].update({'Jm': mot['Jm'], 'B': mot['B'], 'Tc': 0, 'G': p['G']})
    return DH, parametros


class DoblePendulo(rtb.DHRobot):
    """
    Doble péndulo: robot plano 2R que se mueve en el plano XY, con la gravedad en -Y.

    Parámetros
    ----------
    motores : bool
        False: péndulo libre, solo los eslabones.
        True: suma los motores (inercia del rotor ``Jm``, rozamiento ``B``, reducción ``G``)
        y la masa del motor 2 sobre el extremo del eslabón 1.

    Los valores están en ``PARAMETROS_DP``. Ver CONVENCIONES.md, sección 3.
    """

    def __init__(self, motores=False):
        p = PARAMETROS_DP
        links = []
        for i, e in enumerate(eslabones_dp(motores)):
            kw = {}
            if motores:
                mot = p['motores'][i]
                kw = {'Jm': mot['Jm'], 'B': mot['B'], 'G': p['G']}
            links.append(rtb.RevoluteDH(
                a=p['a'], alpha=0,
                m=e['m'],
                r=np.array([e['x_cm'] - p['a'], 0, 0]),   # CM en la terna DH (en el extremo)
                I=np.r_[e['I'], 0, 0, 0],                  # Ixx Iyy Izz Ixy Iyz Ixz
                **kw))
        nombre = 'DoblePendulo (con motores)' if motores else 'DoblePendulo'
        super().__init__(links, name=nombre, gravity=np.array([0, -9.8, 0]))
        self.motores = motores

    def ikine_a(self, T, codo=+1):
        """
        Cinemática inversa analítica.

        Parámetros
        ----------
        T : SE3 o (x, y)
            Posición deseada del extremo (de un SE3 se usa solo la traslación x, y).
        codo : +1 o -1
            Elige entre las dos soluciones (signo de q2).

        Devuelve
        --------
        q : ndarray (2,)

        Lanza ``ValueError`` si el punto está fuera del alcance.
        En el origen hay infinitas soluciones: se devuelve q = (0, pi).

        Ver: 03_cinematica_velocidades/singularidades_dp.ipynb
        """
        if isinstance(T, sm.SE3):
            x, y = T.t[0], T.t[1]
        else:
            x, y = T[0], T[1]
        a1, a2 = self.links[0].a, self.links[1].a
        r2 = x**2 + y**2

        if r2 > (a1 + a2)**2 + 1e-12 or r2 < (a1 - a2)**2 - 1e-12:
            raise ValueError(f'el punto ({x:.4f}, {y:.4f}) no es alcanzable')
        if r2 < 1e-12:
            return np.array([0.0, math.pi])

        c2 = (r2 - a1**2 - a2**2) / (2 * a1 * a2)
        c2 = min(1.0, max(-1.0, c2))
        s2 = (1 if codo >= 0 else -1) * math.sqrt(1 - c2**2)
        q2 = math.atan2(s2, c2)
        q1 = math.atan2(y, x) - math.atan2(a2 * s2, a1 + a2 * c2)
        return np.array([q1, q2])


# =============================================================================
# SCARA
# =============================================================================
class Scara(rtb.DHRobot):
    """
    Robot SCARA: dos juntas de rotación en el plano XY, una prismática en z y
    una de rotación para la orientación de la herramienta.

    Parámetros
    ----------
    a1, a2 : largos de los eslabones [m]
    carrera : recorrido de la junta prismática [m]

    Ver: 02_cinematica_posicion/1.cinematica_SCARA.ipynb
    """

    def __init__(self, a1=0.2, a2=0.2, carrera=0.5):
        super().__init__([
            rtb.RevoluteDH(a=a1, qlim=[-np.pi, np.pi]),
            rtb.RevoluteDH(a=a2, qlim=[-np.pi, np.pi]),
            rtb.PrismaticDH(qlim=[0.0, carrera]),
            rtb.RevoluteDH(qlim=[-np.pi, np.pi]),
        ], name='SCARA')

    def configuracion(self, q):
        """Configuración del codo: signo de sin(q2) (+1 o -1)."""
        return 1 if np.sin(q[1]) >= 0 else -1

    def ikine_a(self, T, conf=+1, q1_actual=0.0):
        """
        Cinemática inversa analítica.

        Parámetros
        ----------
        T : SE3 o matriz homogénea 4x4. Pose deseada de la terna 4.
        conf : +1 o -1. Configuración del codo (signo de q2).
        q1_actual : valor de q1 si el punto está sobre el eje de la junta 1 (singularidad).

        Devuelve q (4,). Lanza ``ValueError`` si el punto no es alcanzable.

        Ver: 02_cinematica_posicion/1.cinematica_SCARA.ipynb
        """
        A = T.A if isinstance(T, sm.SE3) else np.asarray(T)
        a1, a2 = self.links[0].a, self.links[1].a
        px, py, pz = A[:3, 3]
        r2 = px**2 + py**2
        if r2 > (a1 + a2)**2 + 1e-12 or r2 < (a1 - a2)**2 - 1e-12:
            raise ValueError(f'el punto ({px:.4f}, {py:.4f}) no es alcanzable')

        q = np.zeros(4)
        c2 = np.clip((r2 - a1**2 - a2**2) / (2 * a1 * a2), -1.0, 1.0)
        s2 = (1 if conf >= 0 else -1) * np.sqrt(1 - c2**2)
        q[1] = np.arctan2(s2, c2)
        if r2 < 1e-12:
            q[0] = q1_actual
        else:
            q[0] = np.arctan2(py, px) - np.arctan2(a2 * s2, a1 + a2 * c2)
        q[2] = pz
        q[3] = np.arctan2(A[1, 0], A[0, 0]) - q[0] - q[1]
        rot = [0, 1, 3]                                  # juntas de rotación
        q[rot] = np.angle(np.exp(1j * q[rot]))           # en (-pi, pi]
        return q


# =============================================================================
# ABB IRB140
# =============================================================================
class IRB140(rtb.DHRobot):
    """
    Robot industrial ABB IRB140 (6 juntas de rotación, muñeca esférica).

    Parámetros
    ----------
    ternas : 'clase' o 'robot'
        'clase': asignación de ternas vista en clase, desde el hombro (terna 0) hasta el
            centro de la muñeca (terna 6), sin offsets.
            Ver: 02_cinematica_posicion/2.cinematica_IRB140.ipynb
        'robot': las mismas ternas más la altura de la base (d1 = 0.352 m), la brida
            (d6 = 0.065 m) y los offsets de q2 y q3, de modo que q = 0 y las poses
            coinciden con las del robot real.
            Ver: 02_cinematica_posicion/3.cinematica_IRB140_rtb.ipynb
    """

    def __init__(self, ternas='clase'):
        if ternas == 'clase':
            d1, d6, off2, off3 = 0.0, 0.0, 0.0, 0.0
        elif ternas == 'robot':
            d1, d6, off2, off3 = 0.352, 0.065, -np.pi / 2, np.pi
        else:
            raise ValueError("ternas debe ser 'clase' o 'robot'")
        super().__init__([
            rtb.RevoluteDH(alpha=-np.pi / 2, a=0.070, d=d1),
            rtb.RevoluteDH(a=0.360, offset=off2),
            rtb.RevoluteDH(alpha=np.pi / 2, offset=off3),
            rtb.RevoluteDH(d=0.380, alpha=-np.pi / 2),
            rtb.RevoluteDH(alpha=np.pi / 2),
            rtb.RevoluteDH(d=d6),
        ], name=f'IRB140 ({ternas})')
        self.ternas = ternas

    def configuracion(self, q):
        """Vector de configuración [hombro, codo, muñeca], cada uno +1 o -1."""
        th = np.asarray(q) + self.offset                  # ángulos de las ternas de clase
        L = self.links
        g = np.array([
            L[3].d * np.sin(th[1] + th[2]) + L[1].a * np.cos(th[1]) + L[0].a,
            np.cos(th[2]),
            np.sin(th[4]),
        ])
        return np.where(g >= 0, 1, -1)

    def ikine_a(self, T, conf=(1, -1, 1), q1_actual=0.0, q4_actual=0.0):
        """
        Cinemática inversa analítica (desacople entre posición de la muñeca y orientación).

        Parámetros
        ----------
        T : SE3 o matriz homogénea 4x4. Pose deseada de la terna 6.
        conf : (hombro, codo, muñeca), cada uno +1 o -1.
        q1_actual, q4_actual : valores que se usan en las singularidades de hombro
            (muñeca sobre el eje z0) y de muñeca (q5 = 0).

        Devuelve q (6,). Lanza ``ValueError`` si el punto no es alcanzable.

        Ver: 02_cinematica_posicion/2.cinematica_IRB140.ipynb
        """
        L = self.links
        A = T.A if isinstance(T, sm.SE3) else np.asarray(T)
        # Llevo la pose a las ternas de clase: quito la base (d1) y la brida (d6)
        A = sm.SE3(0, 0, -L[0].d).A @ A @ sm.SE3(0, 0, -L[5].d).A
        px, py, pz = A[:3, 3]
        a1, a2, d4 = L[0].a, L[1].a, L[3].d
        th = np.zeros(6)

        # Posición de la muñeca: q1, q2, q3
        if np.hypot(px, py) < 1e-9:
            th[0] = q1_actual + self.offset[0]
        else:
            th[0] = np.arctan2(conf[0] * py, conf[0] * px)
        rho = px * np.cos(th[0]) + py * np.sin(th[0]) - a1
        s3 = (rho**2 + pz**2 - a2**2 - d4**2) / (2 * a2 * d4)
        if abs(s3) > 1 + 1e-12:
            raise ValueError(f'el punto ({px:.4f}, {py:.4f}, {pz:.4f}) no es alcanzable')
        s3 = np.clip(s3, -1.0, 1.0)
        th[2] = np.arctan2(s3, conf[1] * np.sqrt(1 - s3**2))
        s2 = rho * d4 * np.cos(th[2]) - (d4 * np.sin(th[2]) + a2) * pz
        c2 = rho * (d4 * np.sin(th[2]) + a2) + d4 * np.cos(th[2]) * pz
        th[1] = np.arctan2(s2, c2)

        # Orientación: R_63 = R_30^T R_60
        R_30 = np.eye(3)
        for i in range(3):
            R_30 = R_30 @ sm.SE3.Rz(th[i]).R @ sm.SE3.Rx(L[i].alpha).R
        R_63 = R_30.T @ A[:3, :3]
        c5 = np.clip(R_63[2, 2], -1.0, 1.0)
        th[4] = np.arctan2(conf[2] * np.sqrt(1 - c5**2), c5)
        if np.hypot(R_63[0, 2], R_63[1, 2]) < 1e-9:
            # Singularidad de muñeca: solo queda determinada q4 + q6
            th[3] = q4_actual + self.offset[3]
            th[5] = np.arctan2(R_63[1, 0], R_63[0, 0]) - th[3]
        else:
            th[3] = np.arctan2(conf[2] * R_63[1, 2], conf[2] * R_63[0, 2])
            th[5] = np.arctan2(conf[2] * R_63[2, 1], -conf[2] * R_63[2, 0])

        return np.angle(np.exp(1j * (th - self.offset)))     # en (-pi, pi]


# =============================================================================
# myCobot 320 (Elephant Robotics), robot colaborativo de 6 ejes
# =============================================================================
#
# Cinemática: parámetros DH del robot real (q = 0 y las poses coinciden con las del controlador del robot).
# Dinámica: la masa total del catálogo (3.3 kg) repartida entre los servos (en su posición, sobre el eje de cada
# junta) y la estructura (densidad uniforme sobre la envolvente convexa de la malla de cada eslabón). Los valores
# se calcularon con robolib/modelos_mujoco/mycobot320/generar.py.

# Servos Feetech (hojas de datos del fabricante, a 24 V; torques y velocidades a la salida del reductor).
# La inercia del rotor no figura en las hojas: es una ESTIMACIÓN (rotor cilíndrico de acero según el tamaño
# del servo). El rozamiento viscoso se estimó de la corriente sin carga: B = Kt (I0 - I_reposo) / w0.
SERVOS_MYCOBOT = {
    'SM8524BL': {'N': 254, 'tau_pico': 8.336, 'tau_nom': 2.452, 'w_max': np.deg2rad(390), 'Kt': 2.452,
                 'R': 3.4, 'm': 0.215, 'Jm': 7.8e-7, 'B': 0.0774,
                 'url': 'https://www.feetechrc.com/24v-85-kgcm-serial-rs485-bus-steering-gear'},
    'SM120BL': {'N': 232, 'tau_pico': 11.768, 'tau_nom': 3.138, 'w_max': np.deg2rad(300), 'Kt': 2.942,
                'R': 2.8, 'm': 0.485, 'Jm': 3.1e-6, 'B': 0.0899,
                'url': 'https://www.feetechrc.com/24v-120kgcm-modbus-rtu%E8%88%B5%E6%9C%BA'},
    'SM45BL': {'N': 353, 'tau_pico': 4.413, 'tau_nom': 1.471, 'w_max': np.deg2rad(420), 'Kt': 1.863,
               'R': 7.0, 'm': 0.100, 'Jm': 1.15e-7, 'B': 0.0356,
               'url': 'https://www.feetechrc.com/24v-45kgcm-rs485%E4%B8%B2%E5%8F%A3%E6%80%BB%E7%BA%BF%E8%88%B5%E6%9C%BA.html'},
}

PARAMETROS_MYCOBOT = {
    # DH estándar: (d, a, alpha, offset) [m, rad] y límites articulares [°]
    'DH': [(0.1739, 0.0, -np.pi / 2, 0.0),
           (0.0, 0.135, 0.0, -np.pi / 2),
           (0.0, 0.120, 0.0, 0.0),
           (0.08878, 0.0, np.pi / 2, np.pi / 2),
           (0.095, 0.0, -np.pi / 2, 0.0),
           (0.0655, 0.0, 0.0, 0.0)],
    'qlim': [(-170, 170), (-120, 120), (-148, 148), (-120, 135), (-169, 169), (-180, 180)],
    'servos': ['SM8524BL', 'SM120BL', 'SM8524BL', 'SM8524BL', 'SM45BL', 'SM45BL'],
    # Eslabones: masa [kg], centro de masa en la terna DH del eslabón [m] e inercia respecto del centro de masa,
    # en la misma terna: (Ixx, Iyy, Izz, Ixy, Iyz, Ixz) [kg m^2]
    'eslabones': [
        {'m': 0.7973, 'r': (2e-05, 0.00766, 0.06046),
         'I': (1.5964e-3, 1.353e-3, 4.768e-4, -1.8188e-7, 3.2722e-4, 6.7635e-7)},
        {'m': 0.6784, 'r': (-0.04463, 0.00021, 0.05038),
         'I': (1.2278e-3, 3.0124e-3, 2.1276e-3, 2.9699e-6, -3.3376e-6, 7.9847e-4)},
        {'m': 0.5551, 'r': (-0.03781, 0.00017, 0.03938),
         'I': (1.1139e-3, 2.2916e-3, 1.3749e-3, 2.3065e-6, 3.0187e-6, -6.6704e-4)},
        {'m': 0.2231, 'r': (-1e-05, -0.00678, 0.05001),
         'I': (4.8195e-4, 4.5133e-4, 8.5528e-5, -1.7826e-8, -6.9975e-5, -1.0716e-7)},
        {'m': 0.2592, 'r': (-2e-05, 0.00585, 0.02694),
         'I': (4.2569e-4, 3.92e-4, 1.0836e-4, 2.0245e-8, 4.0353e-5, -1.427e-7)},
        {'m': 0.0219, 'r': (0.0001, -0.00021, -0.00172),
         'I': (5.2612e-6, 5.2608e-6, 9.1901e-6, 0.0, 0.0, 0.0)},
    ],
    'masa_total': 3.3,              # [kg], catálogo
    # Límites de movimiento del robot (hoja de datos del myCobot 320)
    'velocidad_max': np.deg2rad(180),   # de cada junta [rad/s]
    'velocidad_extremo_max': 0.7,       # [m/s]
}


class MyCobot320(rtb.DHRobot):
    """
    Robot colaborativo myCobot 320 de Elephant Robotics: 6 juntas de rotación, accionadas por servos Feetech con
    reductores de 232:1 a 353:1. Gravedad en -Z.

    Parámetros
    ----------
    motores : bool
        True: suma la inercia de los rotores (Jm), su rozamiento viscoso y la reducción (G) de cada servo.

    Los valores están en ``PARAMETROS_MYCOBOT`` y ``SERVOS_MYCOBOT``; el modelo de MuJoCo es
    robolib/modelos_mujoco/mycobot320/mycobot320.xml, con la misma cinemática y la misma dinámica.
    La cinemática inversa analítica es la de la materia (``ikine_a``).
    """

    def __init__(self, motores=True):
        p = PARAMETROS_MYCOBOT
        links = []
        for (d, a, alpha, offset), qlim, e, s in zip(p['DH'], p['qlim'], p['eslabones'], p['servos']):
            sv = SERVOS_MYCOBOT[s]
            extra = dict(Jm=sv['Jm'], B=sv['B'] / sv['N']**2, G=sv['N']) if motores else {}
            links.append(rtb.RevoluteDH(d=d, a=a, alpha=alpha, offset=offset, qlim=np.deg2rad(qlim),
                                        m=e['m'], r=e['r'], I=e['I'], **extra))
        super().__init__(links, name='myCobot 320', gravity=[0, 0, -9.8])

    def configuracion(self, q):
        """
        Configuración (hombro, codo, muñeca) de q, cada una +1 o -1:
        hombro: lado del extremo respecto de la terna 1; codo: signo de q3; muñeca: signo de q5.
        Acepta q de (6,) o (N, 6).
        """
        q = np.asarray(q, dtype=float)
        una = q.ndim == 1
        Q = np.atleast_2d(q)
        conf = []
        for qk in Q:
            A = self.fkine_all(qk)
            p16_x = (np.linalg.inv(A[1].A) @ A[6].A)[0, -1]
            conf.append([-np.sign(p16_x), np.sign(qk[2]), np.sign(qk[4])])
        conf = np.array(conf, dtype=int)
        return conf[0] if una else conf

    def ikine_a(self, T, conf=(1, 1, 1)):
        """
        Cinemática inversa analítica.

        Parámetros
        ----------
        T : SE3 o matriz homogénea 4x4. Pose deseada de la terna 6 (brida).
        conf : (hombro, codo, muñeca), cada una +1 o -1 (ver ``configuracion``).

        Devuelve q (6,), en [-pi, pi). Lanza ``ValueError`` si la pose no es alcanzable.
        """
        T = T.A if isinstance(T, sm.SE3) else np.asarray(T)
        c1, c2, c3 = conf
        px, py, pz = T[:3, 3]
        nx, ny, nz = T[:3, 0]
        sx, sy, sz = T[:3, 1]
        ax, ay, az = T[:3, 2]
        a2, a3 = self.links[1].a, self.links[2].a
        d1, d4, d5, d6 = self.links[0].d, self.links[3].d, self.links[4].d, self.links[5].d

        # q1: indeterminación del hombro
        discr = (px - ax * d6)**2 + (py - ay * d6)**2 - d4**2
        if discr < 0:
            raise ValueError('pose no alcanzable (hombro)')
        q1 = np.arctan2(d4, c1 * np.sqrt(discr)) - np.arctan2(py - ay * d6, ax * d6 - px)
        s1, co1 = np.sin(q1), np.cos(q1)
        # q5: indeterminación de la muñeca; q6
        q5 = np.arctan2(c3 * np.sqrt((ny * co1 - nx * s1)**2 + (sy * co1 - sx * s1)**2), ay * co1 - ax * s1)
        q6 = np.arctan2(-c3 * (sy * co1 - sx * s1), c3 * (ny * co1 - nx * s1))
        # q2 + q3 + q4
        th234 = np.arctan2(az * c3, -c3 * (ax * co1 + ay * s1))
        A = px * co1 - d5 * np.sin(th234) + py * s1 + d6 * np.cos(th234) * np.sin(q5)
        B = d1 - pz + d5 * np.cos(th234) + d6 * np.sin(q5) * np.sin(th234)
        # q3: indeterminación del codo
        c3_ = (A**2 + B**2 - a2**2 - a3**2) / (2 * a2 * a3)
        if abs(c3_) > 1:
            raise ValueError('pose no alcanzable (fuera del alcance del brazo)')
        q3 = np.arctan2(c2 * np.sqrt(1 - c3_**2), c3_)
        den = a2**2 + a3**2 + 2 * a2 * a3 * np.cos(q3)
        s2 = (B * a2 + B * a3 * np.cos(q3) - A * a3 * np.sin(q3)) / den
        cc2 = (A * a2 + A * a3 * np.cos(q3) + B * a3 * np.sin(q3)) / den
        q2 = np.arctan2(s2, cc2)
        q4 = th234 - q2 - q3
        q = np.array([q1, q2, q3, q4, q5, q6]) - self.offset
        return (q + np.pi) % (2 * np.pi) - np.pi
