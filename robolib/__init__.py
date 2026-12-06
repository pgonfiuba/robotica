"""
robolib: biblioteca de apoyo para las notebooks de Robótica.

Criterio (ver CONVENCIONES.md): cada tema se escribe completo en la notebook donde se
enseña; en las notebooks posteriores se importa de acá. Lo que nunca es tema (gráficos,
animaciones, configuración del entorno) vive siempre acá.

Módulos:
    entorno     detección de Colab y configuración (se aplica al importar robolib)
    modelos     robots del curso (DoblePendulo, Scara, IRB140, MyCobot320)
    graficos    estilo y figuras estándar
    animacion   animaciones de robots planos, ternas 3D y videos de MuJoCo
    trayectorias  perfiles de tramo e interpolación multi-segmento (tema 4)
    simulacion  lazo de control discreto con Robotics Toolbox y con MuJoCo (tema 6)
    dinamica_simbolica  cinemática y dinámica simbólicas por Euler-Lagrange (tema 5) y regresor (tema 6)
    no_lineal   derivadas y corchetes de Lie, grado relativo y linealización exacta (tema 6)
    tp_mycobot  apoyo del TP de control del myCobot 320 (planta, rutina, sensores, evaluación)
"""
from . import entorno

entorno.configurar()

__version__ = '2027.0.dev0'
