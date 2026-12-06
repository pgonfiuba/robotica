# Robótica

Notebooks de la materia Robótica: sistemas de referencia, cinemática, trayectorias,
dinámica y control de manipuladores, con
[Robotics Toolbox for Python](https://github.com/petercorke/robotics-toolbox-python)
y [MuJoCo](https://mujoco.org).

> **Rama `2027`: reorganización en curso.** El curso vigente está en `main`.

## Contenido

| Tema | Carpeta |
|---|---|
| 1. Sistemas de referencia | [`01_sistemas_de_referencia`](01_sistemas_de_referencia) |
| 2. Cinemática de posición | [`02_cinematica_posicion`](02_cinematica_posicion) |
| 3. Cinemática de velocidades | [`03_cinematica_velocidades`](03_cinematica_velocidades) |
| 4. Trayectorias | [`04_trayectorias`](04_trayectorias) |
| 5. Dinámica | [`05_dinamica`](05_dinamica) |
| 6. Control de posición | [`06_control_posicion`](06_control_posicion) |
| 7. Control de fuerzas | [`07_control_fuerzas`](07_control_fuerzas) |
| Trabajos prácticos integradores | [`TP`](TP) |

## Cómo usar las notebooks

### En Google Colab

Abrir la notebook desde GitHub en Colab y ejecutar las celdas en orden. La primera celda
instala todo lo necesario.

### En una computadora propia

Con [conda](https://docs.conda.io/projects/miniconda/), desde la raíz del repositorio:

```bash
conda env create -f environment.yml
conda activate robotica2
jupyter lab
```

Sin conda (Python 3.11 o posterior, y `ffmpeg` instalado en el sistema):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

> Si en la computadora está instalado ROS 2, crear el entorno y abrir Jupyter en una terminal
> **sin** `source /opt/ros/.../setup.bash`: los paquetes de Python de ROS interfieren con los del entorno.

## `robolib`

Biblioteca de apoyo que comparten las notebooks: los modelos de los robots del curso,
el estilo de los gráficos y las animaciones. Cada tema se escribe completo en la notebook
donde se enseña y recién después se usa desde `robolib`.

## Para colaborar

Ver [CONVENCIONES.md](CONVENCIONES.md). En cada *pull request*, GitHub ejecuta las pruebas
de `robolib` y todas las notebooks.
