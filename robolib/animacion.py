"""
Animaciones para las notebooks: robots planos, ternas en 3D y videos de MuJoCo.

Todas las funciones devuelven un objeto HTML que la notebook muestra si es la última
línea de la celda. Si hay ``ffmpeg`` se genera un video MP4 (liviano); si no, una
animación HTML con controles. Con ``guardar='archivo.mp4'`` además se guarda en disco.
"""
import shutil

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from IPython.display import HTML

from .graficos import COLORES


# -----------------------------------------------------------------------------
# Utilidades comunes
# -----------------------------------------------------------------------------
def _paso_muestras(Ts, fps):
    """Cada cuántas muestras se toma un cuadro para reproducir en tiempo real a ~fps."""
    paso = max(1, round(1 / (fps * Ts)))
    return paso, 1 / (paso * Ts)         # paso y fps efectivos


def _a_html(anim, fig, fps, guardar=None):
    """Convierte la animación en HTML (video si hay ffmpeg) y, opcionalmente, la guarda."""
    try:
        if guardar:
            anim.save(guardar, fps=fps)
        if shutil.which('ffmpeg'):
            html = anim.to_html5_video()
        else:
            html = anim.to_jshtml(fps=fps)
    finally:
        plt.close(fig)                    # evita que la figura se muestre dos veces
    return HTML(html)


def _limites(P, margen=0.1):
    """Límites cuadrados (misma escala en x e y) que contienen a todos los puntos."""
    P = P.reshape(-1, P.shape[-1])
    lo, hi = np.nanmin(P, axis=0), np.nanmax(P, axis=0)
    centro, semi = (lo + hi) / 2, (hi - lo).max() / 2
    semi = semi * (1 + margen) + 1e-9
    return centro - semi, centro + semi


# -----------------------------------------------------------------------------
# Robots planos
# -----------------------------------------------------------------------------
def animar_puntos(P, Ts, *, P_ref=None, estela=True, fps=30, fondo=None, curva_extra=None,
                  titulo='', guardar=None):
    """
    Anima una cadena plana dada por las posiciones de sus juntas.

    Parámetros
    ----------
    P : (N, n_puntos, 2)
        Para cada muestra, posiciones x, y de la base, las juntas y el extremo, en orden.
    Ts : float
        Período de muestreo de P [s]. La animación se reproduce en tiempo real.
    P_ref : (M, 2), opcional
        Camino de referencia del extremo (línea de trazos).
    estela : bool
        Dibuja el camino recorrido por el extremo.
    fondo : función ax -> None, opcional
        Dibuja elementos fijos (por ejemplo, una pared de contacto).
    curva_extra : función k -> (M, 2), opcional
        Curva que se redibuja en cada cuadro a partir del índice de la muestra
        (por ejemplo, la elipse de manipulabilidad).
    """
    P = np.asarray(P)[..., :2]
    paso, fps_ef = _paso_muestras(Ts, fps)
    cuadros = np.arange(0, len(P), paso)
    todos = [P.reshape(-1, 2)]
    if P_ref is not None:
        todos.append(np.asarray(P_ref)[:, :2])
    if curva_extra is not None:                      # la curva extra también tiene que entrar
        todos += [np.asarray(curva_extra(k))[:, :2] for k in cuadros]
    lo, hi = _limites(np.concatenate(todos))

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect('equal')
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    if titulo:
        ax.set_title(titulo)
    if fondo is not None:
        fondo(ax)
    if P_ref is not None:
        ax.plot(P_ref[:, 0], P_ref[:, 1], 'k--', lw=1, alpha=0.6, label='referencia')
    (linea_estela,) = ax.plot([], [], color=COLORES[0], lw=1, alpha=0.7, label='extremo')
    (extra,) = ax.plot([], [], color=COLORES[2], lw=1.5)
    (cadena,) = ax.plot([], [], 'o-', color='0.25', lw=4, ms=7, mfc='white', mew=2)
    texto = ax.text(0.02, 0.96, '', transform=ax.transAxes, va='top')
    if P_ref is not None or estela:
        ax.legend(loc='upper right')

    def actualizar(k):
        cadena.set_data(P[k, :, 0], P[k, :, 1])
        if estela:
            linea_estela.set_data(P[:k + 1, -1, 0], P[:k + 1, -1, 1])
        if curva_extra is not None:
            C = np.asarray(curva_extra(k))
            extra.set_data(C[:, 0], C[:, 1])
        texto.set_text(f't = {k * Ts:.2f} s')
        return cadena, linea_estela, extra, texto

    anim = FuncAnimation(fig, actualizar, frames=cuadros, interval=1000 / fps_ef, blit=True)
    return _a_html(anim, fig, fps_ef, guardar)


def animar_robot(robot, q, Ts, *, q_ref=None, estela=True, fps=30, fondo=None, curva_extra=None,
                 titulo='', guardar=None):
    """
    Anima un robot plano (2R, 3R, SCARA visto desde arriba) a partir de su evolución articular.

    Parámetros
    ----------
    robot : rtb.DHRobot
    q : (N, n) evolución articular, muestreada cada Ts [s]
    q_ref : (M, n), opcional. Referencia: se dibuja el camino del extremo en línea de trazos.
    curva_extra : función q -> (M, 2), opcional. Curva que se redibuja en cada cuadro a partir
        de la configuración del robot (por ejemplo, la elipse de manipulabilidad).
    Resto de los parámetros: ver ``animar_puntos``.
    """
    q = np.atleast_2d(q)
    paso, _ = _paso_muestras(Ts, fps)
    # La cadena completa solo hace falta en las muestras que se dibujan;
    # el extremo, en todas (para la estela).
    P = np.full((len(q), robot.n + 1, 2), np.nan)
    for k in range(0, len(q), paso):
        P[k] = robot.fkine_all(q[k]).t[:, :2]
    P[:, -1] = np.atleast_2d(robot.fkine(q).t)[:, :2]
    P_ref = None if q_ref is None else np.atleast_2d(robot.fkine(q_ref).t)[:, :2]
    extra = None if curva_extra is None else (lambda k: curva_extra(q[k]))
    return animar_puntos(P, Ts, P_ref=P_ref, estela=estela, fps=fps, fondo=fondo,
                         curva_extra=extra, titulo=titulo, guardar=guardar)


# -----------------------------------------------------------------------------
# Ternas en 3D
# -----------------------------------------------------------------------------
def animar_ternas(T, Ts, *, estela=False, fps=30, escala=None, fondo=None, titulo='', guardar=None):
    """
    Anima una terna (sistema de referencia) que se mueve en el espacio.

    Parámetros
    ----------
    T : secuencia de SE3, SE3 con varios valores, o arreglo (N, 3, 3) de matrices de rotación
        Con rotaciones solas, la terna gira alrededor del origen.
    Ts : float. Tiempo entre muestras [s].
    estela : bool. Dibuja el camino recorrido por el origen de la terna.
    escala : largo de los ejes dibujados [m]. Por defecto, 1 para rotaciones y
        un 20 % del tamaño del recorrido para poses.
    fondo : función ax -> None, opcional
        Dibuja elementos fijos (por ejemplo, el eje de una rotación).

    Se dibuja también la terna fija {0} en el origen (gris). Ejes: x rojo, y verde, z azul.
    """
    if hasattr(T, 'A'):                       # SE3 de spatialmath
        A = np.asarray(T.A)
        A = A[None] if A.ndim == 2 else A
        R, p = A[:, :3, :3], A[:, :3, 3]
    elif hasattr(T[0], 'A'):                  # lista de SE3
        A = np.array([Ti.A for Ti in T])
        R, p = A[:, :3, :3], A[:, :3, 3]
    else:                                     # matrices de rotación
        R = np.asarray(T)
        p = np.zeros((len(R), 3))

    if escala is None:
        extension = np.ptp(p, axis=0).max()
        escala = 1.0 if extension < 1e-9 else 0.2 * extension
    paso, fps_ef = _paso_muestras(Ts, fps)
    cuadros = np.arange(0, len(R), paso)

    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(projection='3d')
    centro = (p.min(0) + p.max(0)) / 2
    semi = max(np.ptp(p, axis=0).max() / 2 + escala, escala) * 1.1
    for set_lim, c in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), centro):
        set_lim(c - semi, c + semi)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')
    if titulo:
        ax.set_title(titulo)

    if fondo is not None:
        fondo(ax)
    colores_ejes = ['r', 'g', 'b']
    for j in range(3):                         # terna fija {0}
        e = np.eye(3)[j] * escala
        ax.plot([0, e[0]], [0, e[1]], [0, e[2]], color='0.6', lw=1)
    ejes = [ax.plot([], [], [], color=c, lw=2.5)[0] for c in colores_ejes]
    (camino,) = ax.plot([], [], [], color='0.3', lw=1)

    def actualizar(k):
        for j, eje in enumerate(ejes):
            fin = p[k] + R[k][:, j] * escala
            eje.set_data_3d([p[k, 0], fin[0]], [p[k, 1], fin[1]], [p[k, 2], fin[2]])
        if estela:
            camino.set_data_3d(p[:k + 1, 0], p[:k + 1, 1], p[:k + 1, 2])
        return (*ejes, camino)

    anim = FuncAnimation(fig, actualizar, frames=cuadros, interval=1000 / fps_ef)
    return _a_html(anim, fig, fps_ef, guardar)


# -----------------------------------------------------------------------------
# MuJoCo
# -----------------------------------------------------------------------------
def video_mujoco(model, q, Ts, *, camara=None, fps=30, alto=480, ancho=480, guardar=None):
    """
    Video de un modelo de MuJoCo a partir de la evolución de sus coordenadas (qpos).

    Parámetros
    ----------
    model : mujoco.MjModel
    q : (N, nq) evolución de qpos, muestreada cada Ts [s]
    camara : nombre de una cámara del modelo (por defecto, la cámara libre)
    """
    import mujoco                              # se importa recién acá (ver robolib.entorno)

    q = np.atleast_2d(q)
    paso, fps_ef = _paso_muestras(Ts, fps)
    d = mujoco.MjData(model)
    imagenes = []
    with mujoco.Renderer(model, alto, ancho) as renderer:
        for qk in q[::paso]:
            d.qpos[:] = qk
            mujoco.mj_forward(model, d)
            if camara is None:
                renderer.update_scene(d)
            else:
                renderer.update_scene(d, camera=camara)
            imagenes.append(renderer.render())

    fig = plt.figure(figsize=(ancho / 100, alto / 100), dpi=100)
    fig.set_layout_engine('none')                # la imagen ocupa toda la figura: sin constrained_layout
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis('off')
    imagen = ax.imshow(imagenes[0])

    def actualizar(k):
        imagen.set_data(imagenes[k])
        return (imagen,)

    anim = FuncAnimation(fig, actualizar, frames=len(imagenes), interval=1000 / fps_ef, blit=True)
    return _a_html(anim, fig, fps_ef, guardar)


# -----------------------------------------------------------------------------
# Varios robots planos superpuestos
# -----------------------------------------------------------------------------
def animar_varios(robot, qs, Ts, *, etiquetas=None, estela=True, fps=30, titulo='', guardar=None):
    """
    Anima varias evoluciones del mismo robot plano en el mismo dibujo (por ejemplo, para
    comparar simulaciones que parten de condiciones iniciales distintas).

    Parámetros
    ----------
    robot : rtb.DHRobot
    qs : lista de arreglos (N, n), todas con el mismo período de muestreo Ts [s]
    etiquetas : lista de nombres para la leyenda (opcional)
    """
    qs = [np.atleast_2d(q) for q in qs]
    N = min(len(q) for q in qs)
    paso, fps_ef = _paso_muestras(Ts, fps)
    cuadros = np.arange(0, N, paso)
    # Posiciones de las juntas en los cuadros que se dibujan y del extremo en todas las muestras
    P = [np.array([robot.fkine_all(q[k]).t[:, :2] for k in cuadros]) for q in qs]
    extremos = [np.atleast_2d(robot.fkine(q[:N]).t)[:, :2] for q in qs]
    lo, hi = _limites(np.concatenate([p.reshape(-1, 2) for p in P]))

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect('equal')
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    if titulo:
        ax.set_title(titulo)
    etiquetas = etiquetas or [None] * len(qs)
    cadenas, estelas = [], []
    for i, et in enumerate(etiquetas):
        c = COLORES[i % len(COLORES)]
        estelas.append(ax.plot([], [], color=c, lw=1, alpha=0.6)[0])
        cadenas.append(ax.plot([], [], 'o-', color=c, lw=4, ms=7, mfc='white', mew=2, label=et)[0])
    texto = ax.text(0.02, 0.96, '', transform=ax.transAxes, va='top')
    if any(etiquetas):
        ax.legend(loc='upper right')

    def actualizar(j):
        k = cuadros[j]
        for P_i, ext, cadena, linea in zip(P, extremos, cadenas, estelas):
            cadena.set_data(P_i[j, :, 0], P_i[j, :, 1])
            if estela:
                linea.set_data(ext[:k + 1, 0], ext[:k + 1, 1])
        texto.set_text(f't = {k * Ts:.2f} s')
        return (*cadenas, *estelas, texto)

    anim = FuncAnimation(fig, actualizar, frames=len(cuadros), interval=1000 / fps_ef, blit=True)
    return _a_html(anim, fig, fps_ef, guardar)
