"""
Detección y configuración del entorno de ejecución (Colab o local).

Se ejecuta automáticamente al importar ``robolib``; no hace falta llamarlo a mano.
"""
import os
import sys

#: True si la notebook corre en Google Colab.
EN_COLAB = 'google.colab' in sys.modules


def configurar():
    """
    Ajusta el entorno para que las notebooks funcionen igual en Colab y en local.

    - En Colab no hay pantalla: MuJoCo debe renderizar con EGL. La variable
      ``MUJOCO_GL`` tiene que estar definida *antes* de importar ``mujoco``.
    """
    if EN_COLAB:
        if 'mujoco' in sys.modules and os.environ.get('MUJOCO_GL') != 'egl':
            print('Aviso: mujoco se importó antes que robolib; '
                  'reiniciar el entorno de ejecución si fallan los videos.')
        os.environ.setdefault('MUJOCO_GL', 'egl')
