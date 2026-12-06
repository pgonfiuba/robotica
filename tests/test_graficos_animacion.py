"""Pruebas de humo de gráficos y animaciones: se generan sin errores y con lo esperado."""
import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
import spatialmath as sm
import roboticstoolbox as rtb

from robolib import graficos, animacion
from robolib.modelos import DoblePendulo


def _datos(N=300, Ts=0.01):
    t = np.arange(N) * Ts
    q = np.c_[np.sin(t), np.cos(t)]
    return t, q, np.gradient(q, Ts, axis=0)


def test_estilo():
    graficos.usar_estilo()
    assert plt.rcParams['axes.grid']


def test_graficar_evolucion_completo():
    t, q, qd = _datos()
    fig = graficos.graficar_evolucion(t, q, qd, 0.1 * q, ref={'q': q + 0.01, 'qd': qd},
                                      tau_entregado=np.clip(0.1 * q, -0.05, 0.05),
                                      robot=DoblePendulo(), titulo='prueba')
    assert len(fig.axes) == 3
    assert fig.axes[0].get_ylabel() == r'$q$ [°]'
    plt.close(fig)


def test_unidades_prismaticas():
    scara = rtb.DHRobot([rtb.RevoluteDH(a=0.2), rtb.PrismaticDH()])
    t, q, _ = _datos()
    fig = graficos.graficar_evolucion(t, q, robot=scara)
    assert fig.axes[0].get_ylabel() == r'$q$'            # unidades mezcladas: sin unidad común
    plt.close(fig)


def test_graficar_error_y_trayectoria():
    t, q, _ = _datos()
    dp = DoblePendulo()
    plt.close(graficos.graficar_error(t, q, q + 0.01, robot=dp))
    fig = graficos.graficar_trayectoria_xy(dp, q, q + 0.01, t=t)
    assert len(fig.axes) == 2
    plt.close(fig)


def test_animar_robot_y_puntos():
    t, q, _ = _datos(N=100)
    dp = DoblePendulo()
    html = animacion.animar_robot(dp, q, 0.01, q_ref=q, fps=10,
                                  curva_extra=lambda qk: dp.fkine(qk).t[:2] + 0.05 * np.c_[[1, 0], [0, 1]].T)
    assert '<video' in html.data or 'animation' in html.data.lower()
    P = np.zeros((100, 3, 2))
    P[:, 1, 0] = 0.2
    P[:, 2, 0] = 0.4
    animacion.animar_puntos(P, 0.01, fps=10, fondo=lambda ax: ax.axvline(0.3))


def test_animar_ternas():
    R = [sm.SO3.Rz(a).A for a in np.linspace(0, 1, 20)]
    animacion.animar_ternas(np.array(R), 0.05, fps=10, fondo=lambda ax: ax.plot([0, 0], [0, 0], [-1, 1]))
    T = sm.SE3([sm.SE3.Trans(a, 0, 0) * sm.SE3.Rx(a) for a in np.linspace(0, 1, 20)])
    animacion.animar_ternas(T, 0.05, estela=True, fps=10)


def test_animar_varios():
    t, q, _ = _datos(N=100)
    html = animacion.animar_varios(DoblePendulo(), [q, q + 0.1], 0.01, etiquetas=['a', 'b'], fps=10)
    assert '<video' in html.data or 'animation' in html.data.lower()

