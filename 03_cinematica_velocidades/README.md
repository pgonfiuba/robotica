# 3. Cinemática de velocidades

El Jacobiano: cómo se calcula, en qué terna conviene proyectarlo para poder leerlo, y qué dice sobre el
robot. Singularidades (internas y externas, de brazo, codo y muñeca), destreza, elipse de manipulabilidad y
aprovechamiento de la redundancia.

| Notebook | Contenido | |
|---|---|---|
| [1. Singularidades del doble péndulo](1.singularidades_dp.ipynb) | Jacobiano de un robot 2R, singularidades interna y externa, movimientos cerca de ellas, mapa de destreza y elipse de manipulabilidad | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgonfiuba/robotica/blob/2027/03_cinematica_velocidades/1.singularidades_dp.ipynb) |
| [2. Jacobiano simbólico](2.jacobiano_simbolico.ipynb) | Cálculo simbólico del Jacobiano con Denavit-Hartenberg en ternas arbitrarias; singularidades del SCARA y del IRB140 | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgonfiuba/robotica/blob/2027/03_cinematica_velocidades/2.jacobiano_simbolico.ipynb) |
| [3. Singularidades del IRB140](3.singularidades_IRB140.ipynb) | Jacobiano numérico, proyección en distintas ternas, singularidades de muñeca, brazo y codo, movimientos en línea recta cerca de ellas | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgonfiuba/robotica/blob/2027/03_cinematica_velocidades/3.singularidades_IRB140.ipynb) |
| [4. Redundancia en un robot plano 3R](4.redundancia_plano_3R.ipynb) | Pseudoinversa y espacio nulo del Jacobiano: mínima velocidad, máxima manipulabilidad y alejamiento de los límites articulares | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgonfiuba/robotica/blob/2027/03_cinematica_velocidades/4.redundancia_plano_3R.ipynb) |

Los robots son los del curso (`robolib.modelos`): el doble péndulo de 0.2 m por eslabón, el SCARA y el IRB140
(ternas de clase para el análisis simbólico; modelo del robot real para el numérico). El 3R suma al doble
péndulo un tercer eslabón de 0.1 m.

Todas las magnitudes están en unidades SI (ver [CONVENCIONES.md](../CONVENCIONES.md)).
