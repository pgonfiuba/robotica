# 7. Control de fuerzas

Tareas en las que el robot tiene que **tocar** su entorno: el extremo del doble péndulo del curso (**con motores**)
se apoya contra una superficie elástica, la empuja con una fuerza dada y se desliza sobre ella. Se comparan el
control de posición, el de rigidez y el control de fuerza híbrido (posición a lo largo de la superficie, fuerza en la
dirección normal).

| Notebook | Contenido | |
|---|---|---|
| [1. Control de fuerza en una tarea con contacto](1.control_fuerza_contacto.ipynb) | Contacto modelado a mano (resorte y amortiguador), lazo discreto con sensor de fuerza, control de posición contra superficies de distinta rigidez, control de rigidez cartesiana, control de fuerza híbrido con lazo integral, el impacto | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgonfiuba/robotica/blob/2027/07_control_fuerzas/1.control_fuerza_contacto.ipynb) |
| [2. Control de fuerza con MuJoCo](2.control_fuerza_mujoco.ipynb) | Cómo se modela un contacto en MJCF (`contype`/`conaffinity`, `condim`, `solref`, sensor `touch`), techo sobre resortes, el mismo lazo con MuJoCo como planta, en tiempo real en el visor interactivo, inspección de los contactos (`data.contact`, `mj_contactForce`) | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgonfiuba/robotica/blob/2027/07_control_fuerzas/2.control_fuerza_mujoco.ipynb) |

En las dos notebooks la superficie tiene la misma rigidez (k = 200 N/m, para que la deformación se vea) y los
controladores son los mismos: los resultados coinciden.

El controlador recibe, además del estado del robot, la **fuerza medida** en el extremo:
`u = control(t, q, qd, F, q_ref, qd_ref, p_ref, estado)`, con `p_ref` la referencia de posición del extremo. El lazo
se escribe a la vista en cada notebook.

Todas las magnitudes están en unidades SI (ver [CONVENCIONES.md](../CONVENCIONES.md)).
