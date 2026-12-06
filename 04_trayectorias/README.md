# 4. Trayectorias

Generación de trayectorias que pasan por puntos de paso, en el espacio articular y en el cartesiano. Cada
tramo se interpola con un perfil de velocidad trapezoidal o con un perfil S (polinomios de orden par, con
aceleración continua).

| Notebook | Contenido | |
|---|---|---|
| [1. Trayectorias joint](1.movimiento_joint.ipynb) | Perfil de un tramo (trapezoidal y S), interpolación multi-segmento, comparación con `jtraj`, `mtraj` y `mstraj` de Robotics Toolbox, versión para tiempo real | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgonfiuba/robotica/blob/2027/04_trayectorias/1.movimiento_joint.ipynb) |
| [2. Trayectorias cartesianas](2.movimiento_cartesiano.ipynb) | Interpolación de posición y orientación (vector de rotación relativo al punto de paso), velocidades y aceleraciones cartesianas, animación de la terna | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgonfiuba/robotica/blob/2027/04_trayectorias/2.movimiento_cartesiano.ipynb) |

Los perfiles de tramo y el interpolador multi-segmento escritos en la primera notebook están disponibles en
`robolib.trayectorias` (`tramo_trapezoidal`, `tramo_Sprofile`, `interp_joint`) para los temas siguientes.

Todas las magnitudes están en unidades SI (ver [CONVENCIONES.md](../CONVENCIONES.md)).
