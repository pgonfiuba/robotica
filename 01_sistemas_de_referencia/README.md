# 1. Sistemas de referencia

Representación de la orientación y de la posición de un cuerpo en el espacio: matrices de rotación,
ángulos de Euler, vector-ángulo, cuaterniones y transformaciones homogéneas.

Las dos primeras notebooks implementan desde cero cada representación, con sus problemas directo
(`dir_`) e inverso (`inv_`) y sus singularidades. Las dos últimas resuelven ejercicios con
[Spatial Math](https://github.com/bdaiinstitute/spatialmath-python), la biblioteca que se usa en el
resto del curso.

| Notebook | Contenido | |
|---|---|---|
| [1. Ángulos de Euler](1.angulos_de_euler.ipynb) | Ángulos ZYZ: problema directo e inverso, las dos soluciones y las singularidades en θ = 0 y θ = π | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgonfiuba/robotica/blob/2027/01_sistemas_de_referencia/1.angulos_de_euler.ipynb) |
| [2. Vector-ángulo y cuaterniones](2.vector_angulo_cuaterniones.ipynb) | Fórmula de Rodrigues, recuperación del eje y el ángulo (caso θ = π), cuaterniones | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgonfiuba/robotica/blob/2027/01_sistemas_de_referencia/2.vector_angulo_cuaterniones.ipynb) |
| [3. Ejercicios de la Tira 0](3.ejercicios_tira0.ipynb) | Cuaterniones, composición de rotaciones y transformaciones homogéneas con `spatialmath` | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgonfiuba/robotica/blob/2027/01_sistemas_de_referencia/3.ejercicios_tira0.ipynb) |
| [4. Ejercicios de parcial](4.ejercicios_parcial.ipynb) | Ternas encadenadas, herramientas montadas en la brida, matrices que no son de rotación, convención RPY | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgonfiuba/robotica/blob/2027/01_sistemas_de_referencia/4.ejercicios_parcial.ipynb) |

**Convenciones**: los ejes de las ternas se dibujan x en rojo, y en verde y z en azul; en gris, la terna fija.
Todas las magnitudes están en unidades SI (ver [CONVENCIONES.md](../CONVENCIONES.md)).
