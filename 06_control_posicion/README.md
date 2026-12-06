# 6. Control de posición

Control de posición del doble péndulo del curso **con motores** (motores genéricos con reducción N = 10): la
acción de control es el torque de cada motor, el controlador es discreto (Ts = 1 ms) y la saturación de los
motores la aplica la planta. Primero con la dinámica de Robotics Toolbox y después con MuJoCo como planta.

| Notebook | Contenido | |
|---|---|---|
| [1. Control PD](1.control_PD.ipynb) | Ganancias por eje con un modelo de segundo orden, lazo de control discreto (`simular_lazo`), seguimiento de una trayectoria articular, efecto de la saturación, control continuo frente a discreto | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgonfiuba/robotica/blob/2027/06_control_posicion/1.control_PD.ipynb) |
| [4a. Control por modo deslizante: teoría](4a.SMC_teoria_general.ipynb) | La idea del SMC sobre un sistema masa–resorte: superficie de deslizamiento, fase de alcance y de deslizamiento, interpretación geométrica, *chattering* | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgonfiuba/robotica/blob/2027/06_control_posicion/4a.SMC_teoria_general.ipynb) |
| [4b. Control por modo deslizante en robótica](4b.SMC_robotica.ipynb) | SMC sobre el doble péndulo con motores: regulación con conmutación discontinua y suavizada, seguimiento de trayectorias con incertidumbre en el modelo, comparación con PD + prealimentación | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgonfiuba/robotica/blob/2027/06_control_posicion/4b.SMC_robotica.ipynb) |
| [5a. Control PD en MuJoCo: modelo ideal](5a.control_PD_mujoco_ideal.ipynb) | El péndulo con motores en MJCF (`armature`, `damping`, `motor`), verificación contra Robotics Toolbox, lazo discreto con MuJoCo como planta (`simular_mujoco`), perturbaciones programadas, visor en vivo | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgonfiuba/robotica/blob/2027/06_control_posicion/5a.control_PD_mujoco_ideal.ipynb) |
| [5b. Control PD en MuJoCo: modelo real](5b.control_PD_mujoco_real.ipynb) | El mismo controlador sobre un péndulo "real" (masas, rozamiento seco, carga útil y límites distintos de los nominales), saturación de los motores (`ctrlrange`) y *windup* | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgonfiuba/robotica/blob/2027/06_control_posicion/5b.control_PD_mujoco_real.ipynb) |
| [6. Control adaptativo](6.control_adaptativo.ipynb) | Tomar y dejar un objeto de masa desconocida: escena en MuJoCo con agarre (`weld`), dinámica lineal en los parámetros y regresor (`robolib.dinamica_simbolica`), torque computado, ley de adaptación por Lyapunov, proyección de parámetros, velocidad de adaptación y excitación | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgonfiuba/robotica/blob/2027/06_control_posicion/6.control_adaptativo.ipynb) |
| [7a. Linealización exacta (SISO)](7a.linealizacion_exacta_SISO.ipynb) | Péndulo con junta elástica (Spong 10.3.4) en MuJoCo (rotor y eslabón unidos por un tendón con rigidez): el torque computado rígido vibra; derivadas y corchetes de Lie, controlabilidad, involutividad, grado relativo, forma normal, lazo interno no lineal y lazo externo lineal | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgonfiuba/robotica/blob/2027/06_control_posicion/7a.linealizacion_exacta_SISO.ipynb) |
| [7b. Linealización exacta (MIMO)](7b.linealizacion_exacta_MIMO.ipynb) | Doble péndulo con juntas elásticas: grados relativos, matriz de desacoplamiento, linealización y desacoplamiento de los ejes | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgonfiuba/robotica/blob/2027/06_control_posicion/7b.linealizacion_exacta_MIMO.ipynb) |

La numeración deja lugar para las notebooks previstas: **2.** PID y **3.** PD con prealimentación y torque
computado (la linealización exacta del robot rígido), que hoy se usa en la 4b y la 6. Las herramientas de geometría
diferencial de 7a y 7b están en `robolib.no_lineal`.

El modelo ideal de MuJoCo (5a) da la misma matriz de inercia, los mismos términos de Coriolis y gravedad y el
mismo rozamiento que `DoblePendulo(motores=True)` de `robolib.modelos`: la notebook lo verifica. El modelo real (5b)
marca con el comentario `REAL` cada diferencia respecto del ideal.

Todas las magnitudes están en unidades SI (ver [CONVENCIONES.md](../CONVENCIONES.md)).
