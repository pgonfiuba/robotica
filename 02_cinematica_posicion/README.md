# 2. Cinemática de posición

Cinemática directa e inversa de dos robots: un SCARA y el robot industrial ABB IRB140. La cinemática
directa se arma con la convención de Denavit-Hartenberg; la inversa se resuelve en forma analítica (con
sus múltiples soluciones, elegidas con un vector de configuración) y se compara con métodos numéricos.

| Notebook | Contenido | |
|---|---|---|
| [1. SCARA](1.cinematica_SCARA.ipynb) | `fkine_scara` e `ikine_scara` desde cero, cinemática inversa numérica por optimización y por qué no siempre recupera el **q** buscado, el mismo robot en Robotics Toolbox | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgonfiuba/robotica/blob/2027/02_cinematica_posicion/1.cinematica_SCARA.ipynb) |
| [2. IRB140](2.cinematica_IRB140.ipynb) | `fkine_irb140` e `ikine_irb140` desde cero con las ternas de clase: desacople posición–orientación, vector de configuración y singularidades | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgonfiuba/robotica/blob/2027/02_cinematica_posicion/2.cinematica_IRB140.ipynb) |
| [3. IRB140 con Robotics Toolbox](3.cinematica_IRB140_rtb.ipynb) | El modelo que trae la biblioteca frente al robot real; modelo de clase con base, brida y offsets; cinemática inversa numérica (`ikine_LM`) frente a la analítica | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgonfiuba/robotica/blob/2027/02_cinematica_posicion/3.cinematica_IRB140_rtb.ipynb) |
| [4. Ejercicios de parcial](4.ejercicios_parcial.ipynb) | Orientación relativa entre eslabones, posición de la muñeca, singularidad de hombro, efecto de un error en los parámetros DH | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgonfiuba/robotica/blob/2027/02_cinematica_posicion/4.ejercicios_parcial.ipynb) |

## Modelos del IRB140

En este tema aparecen dos asignaciones de ternas del IRB140, que después están disponibles en
`robolib.modelos.IRB140`:

- **ternas de clase** (`IRB140(ternas='clase')`): desde el hombro hasta el centro de la muñeca, sin offsets.
  Es la que se usa para resolver la cinemática a mano y en los ejercicios.
- **robot** (`IRB140(ternas='robot')`): las mismas ternas más la altura de la base ($d_1$ = 0.352 m), la
  brida ($d_6$ = 0.065 m) y los offsets de $q_2$ y $q_3$; coincide con las poses del robot real.

Todas las magnitudes están en unidades SI (ver [CONVENCIONES.md](../CONVENCIONES.md)).
