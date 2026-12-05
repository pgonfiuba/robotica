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
