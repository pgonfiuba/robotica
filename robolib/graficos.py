"""
Estilo y figuras estándar del curso.

Convenciones (ver CONVENCIONES.md, sección 6):
- un color por eje, el mismo en todas las figuras;
- referencia en línea de trazos, del mismo color que la variable real;
- ángulos en grados en los gráficos; unidades entre corchetes en las etiquetas.
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

_ESTILO = Path(__file__).with_name('robolib.mplstyle')

#: Color de cada eje (eje 1, eje 2, ...). Coincide con el ciclo de colores del estilo.
COLORES = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']


def usar_estilo():
    """Aplica el estilo de gráficos del curso a todas las figuras siguientes."""
    plt.style.use(str(_ESTILO))


# -----------------------------------------------------------------------------
# Unidades
# -----------------------------------------------------------------------------
def _unidades(n, robot=None):
    """
    Factor de conversión y unidades de cada eje para graficar.
    Juntas de rotación: grados. Juntas prismáticas: metros.
    Devuelve una lista de diccionarios con 'factor', 'q', 'qd' y 'tau'.
    """
    unidades = []
    for i in range(n):
        prismatica = robot is not None and robot.links[i].isprismatic
        if prismatica:
            unidades.append({'factor': 1.0, 'q': 'm', 'qd': 'm/s', 'qdd': 'm/s²', 'tau': 'N'})
        else:
            unidades.append({'factor': 180 / np.pi, 'q': '°', 'qd': '°/s', 'qdd': '°/s²', 'tau': 'N m'})
    return unidades


def _etiqueta_eje(simbolo, unidades, clave):
    """Etiqueta del eje vertical: un símbolo y sus unidades (si todas las juntas usan las mismas)."""
    u = {d[clave] for d in unidades}
    return f'{simbolo} [{u.pop()}]' if len(u) == 1 else simbolo


# -----------------------------------------------------------------------------
# Figuras
# -----------------------------------------------------------------------------
def graficar_evolucion(t, q, qd=None, tau=None, *, qdd=None, ref=None, tau_entregado=None,
                       robot=None, titulo=''):
    """
    Evolución temporal de las variables articulares: un subgráfico para q y,
    si se pasan, otros para qd, qdd y tau.

    Parámetros
    ----------
    t : (N,) tiempo [s]
    q, qd : (N, n) posiciones y velocidades articulares [rad, rad/s o m, m/s]
    qdd : (N, n), opcional. Aceleraciones articulares [rad/s² o m/s²]
    tau : (N, n) esfuerzos (torques o fuerzas) pedidos por el controlador
    ref : dict, opcional
        Referencia, en línea de trazos: {'q': ..., 'qd': ..., 'qdd': ..., 't': ...}.
        Si no tiene 't', se usa el mismo ``t``.
    tau_entregado : (N, n), opcional
        Esfuerzo que efectivamente entrega el actuador (por ejemplo, saturado).
        Se dibuja punteado solo donde difiere de ``tau``.
    robot : rtb.Robot, opcional
        Para elegir las unidades de cada eje (rotación: grados; prismática: metros).

    Devuelve la figura.
    """
    q = np.atleast_2d(q)
    n = q.shape[1]
    un = _unidades(n, robot)
    ref = ref or {}
    t_ref = ref.get('t', t)

    filas = [('q', q, ref.get('q'))]
    if qd is not None:
        filas.append(('qd', np.atleast_2d(qd), ref.get('qd')))
    if qdd is not None:
        filas.append(('qdd', np.atleast_2d(qdd), ref.get('qdd')))
    if tau is not None:
        filas.append(('tau', np.atleast_2d(tau), None))

    fig, axs = plt.subplots(len(filas), 1, sharex=True, squeeze=False,
                            figsize=(9, 2.3 * len(filas) + 0.6))
    axs = axs[:, 0]
    simbolos = {'q': r'$q$', 'qd': r'$\dot{q}$', 'qdd': r'$\ddot{q}$', 'tau': r'$\tau$'}

    for ax, (clave, datos, datos_ref) in zip(axs, filas):
        for i in range(n):
            f = un[i]['factor'] if clave != 'tau' else 1.0
            c = COLORES[i % len(COLORES)]
            ax.plot(t, datos[:, i] * f, color=c, label=f'{simbolos[clave]}$_{i+1}$')
            if datos_ref is not None:
                ax.plot(t_ref, np.atleast_2d(datos_ref)[:, i] * f, '--', color=c,
                        label=f'{simbolos[clave]}$_{i+1}^{{ref}}$')
            if clave == 'tau' and tau_entregado is not None:
                te = np.atleast_2d(tau_entregado)[:, i]
                if not np.allclose(te, datos[:, i]):
                    ax.plot(t, te, ':', color=c, lw=2, label=f'{simbolos[clave]}$_{i+1}$ entregado')
        ax.set_ylabel(_etiqueta_eje(simbolos[clave], un, clave))
        ax.legend(loc='center left', bbox_to_anchor=(1.01, 0.5))
    axs[-1].set_xlabel('t [s]')
    if titulo:
        axs[0].set_title(titulo)
    return fig


def graficar_error(t, q, q_ref, *, robot=None, titulo=''):
    """
    Error de seguimiento articular e = q_ref - q (mismas muestras que ``t``).
    Devuelve la figura.
    """
    q, q_ref = np.atleast_2d(q), np.atleast_2d(q_ref)
    n = q.shape[1]
    un = _unidades(n, robot)
    fig, ax = plt.subplots(figsize=(9, 3))
    for i in range(n):
        ax.plot(t, (q_ref[:, i] - q[:, i]) * un[i]['factor'], color=COLORES[i % len(COLORES)],
                label=f'$e_{i+1}$')
    ax.set_xlabel('t [s]')
    ax.set_ylabel(_etiqueta_eje(r'$e$', un, 'q'))
    ax.legend()
    if titulo:
        ax.set_title(titulo)
    return fig


def graficar_trayectoria_xy(robot, q, q_ref=None, *, t=None, titulo=''):
    """
    Camino del extremo del robot en el plano XY y, si se pasan ``q_ref`` y ``t``
    (con las mismas muestras que ``q``), el error cartesiano en función del tiempo.
    Devuelve la figura.
    """
    P = np.atleast_2d(robot.fkine(q).t)
    P_ref = np.atleast_2d(robot.fkine(q_ref).t) if q_ref is not None else None
    con_error = P_ref is not None and t is not None and len(P_ref) == len(P)

    if con_error:
        fig, (ax, ax_e) = plt.subplots(1, 2, figsize=(10, 4), width_ratios=[1, 1.6])
    else:
        fig, ax = plt.subplots(figsize=(5, 5))
    if P_ref is not None:
        ax.plot(P_ref[:, 0], P_ref[:, 1], 'k--', lw=1, label='referencia')
    ax.plot(P[:, 0], P[:, 1], color=COLORES[0], label='realizada')
    ax.plot(P[0, 0], P[0, 1], 'o', color=COLORES[0], ms=5)
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_aspect('equal', adjustable='datalim')
    ax.legend()
    if titulo:
        ax.set_title(titulo)

    if con_error:
        e = 1000 * np.linalg.norm(P_ref[:, :2] - P[:, :2], axis=1)
        ax_e.plot(t, e, color=COLORES[0])
        ax_e.set_xlabel('t [s]')
        ax_e.set_ylabel('error cartesiano [mm]')
    return fig
