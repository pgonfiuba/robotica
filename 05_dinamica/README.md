# 5. Dinámica

Las ecuaciones del movimiento de un robot y tres formas de simularlo, de menor a mayor nivel: integrando
las ecuaciones a mano, con Robotics Toolbox y con un simulador de física (MuJoCo). Todo con el doble péndulo
del curso **sin motores**; los motores se agregan en Control de posición.

| Notebook | Contenido | |
|---|---|---|
| [1. Dinámica simbólica](1.dinamica_simbolica.ipynb) | Euler-Lagrange simbólico para un robot serie (M, C, g), parámetros respecto del origen de la terna, verificación contra Robotics Toolbox, simulación integrando las ecuaciones con rozamiento variable, péndulo sobre un carro | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgonfiuba/robotica/blob/2027/05_dinamica/1.dinamica_simbolica.ipynb) |
| [2. Dinámica con Robotics Toolbox](2.dinamica_rtb.ipynb) | Dinámica inversa (`rne`, M, C, g) y directa (`fdyn`), equilibrio estático con compensación de gravedad, sensibilidad a las condiciones iniciales (caos) | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgonfiuba/robotica/blob/2027/05_dinamica/2.dinamica_rtb.ipynb) |
| [3. Dinámica con MuJoCo](3.dinamica_mujoco.ipynb) | El modelo en MJCF, verificación contra Robotics Toolbox, límite de predicción de un sistema caótico, una escena con contactos: el péndulo voltea un bloque de madera | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgonfiuba/robotica/blob/2027/05_dinamica/3.dinamica_mujoco.ipynb) |

Los tres modelos del péndulo (Lagrange, Robotics Toolbox y MuJoCo) dan la misma matriz de inercia y los mismos
términos de Coriolis y gravedad: cada notebook lo verifica.

Todas las magnitudes están en unidades SI (ver [CONVENCIONES.md](../CONVENCIONES.md)).
