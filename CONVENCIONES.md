# Convenciones del repositorio

Este documento fija las decisiones de organización, código y estilo del repositorio.
Toda notebook nueva o modificada debe respetarlas. Si una convención no sirve, se cambia
acá primero y después en el código.

> Estado: **borrador de la reorganización 2027**. Los puntos marcados como _Pendiente_
> todavía no están decididos.

---

## 1. Ramas y versiones

- `main`: el curso **vigente**. No se reorganiza mientras haya alumnos trabajando sobre él;
  solo recibe correcciones puntuales.
- `2027`: la reorganización. Cada tema se trabaja en una rama propia que sale de `2027`
  y vuelve a ella por *pull request*.
- Al empezar cada curso se crea una **etiqueta** (`v2027.1`, `v2027.2`, ...). Las notebooks
  instalan `robolib` fijado a esa etiqueta, de modo que los cambios posteriores del repositorio
  no rompan lo que los alumnos están usando.

## 2. Criterio para `robolib`: se escribe donde se enseña, se importa después

- En la notebook donde un concepto **es el tema**, el código se escribe completo y a la vista
  (el interpolador trapezoidal en Trayectorias, el Jacobiano en Velocidades, el lazo de control
  en Control de Posición).
- En las notebooks **posteriores**, ese mismo código se importa de `robolib`.
- Cada función de `robolib` indica en su docstring en qué notebook se explica
  (`Ver: 04_trayectorias/movimiento_joint.ipynb`). La biblioteca no contiene nada que no se haya
  visto antes en el curso.
- Lo que **nunca es tema** (animaciones, estilo de gráficos, configuración del entorno) vive
  siempre en `robolib`.

### Módulos previstos

| Módulo | Contenido |
|---|---|
| `robolib.modelos` | Doble péndulo, SCARA, IRB140 y myCobot 320: una única definición de cada uno, con su cinemática inversa analítica. Los modelos de MuJoCo que se comparten están en `robolib/modelos_mujoco/` |
| `robolib.graficos` | Estilo único de matplotlib y figuras estándar (evolución articular, error, trayectoria cartesiana) |
| `robolib.animacion` | Animación de robots planos y de ternas 3D con matplotlib; video de MuJoCo |
| `robolib.trayectorias` | Interpoladores ya enseñados (trapezoidal, perfil S) |
| `robolib.simulacion` | Lazo de control discreto ya enseñado (rtb y MuJoCo) |
| `robolib.dinamica_simbolica` | Cinemática y dinámica simbólicas por Euler-Lagrange (tema 5) y su factorización en un regresor lineal en los parámetros (control adaptativo) |
| `robolib.no_lineal` | Geometría diferencial para sistemas no lineales afines a la entrada: derivadas y corchetes de Lie, controlabilidad, involutividad, grado relativo, matriz de desacoplamiento y linealización exacta |
| `robolib.tp_mycobot` | Apoyo del TP de control del myCobot 320: planta de MuJoCo, rutina estándar, encoders y evaluación |
| `robolib.entorno` | Detección de Colab y configuración (por ejemplo, `MUJOCO_GL=egl`) |

## 3. Modelos

Cada robot tiene **una sola definición** en `robolib.modelos`, usada por todas las notebooks.
Nada de redefinirlo con otros valores en una notebook.

### Doble péndulo

- Mismas dimensiones y parámetros en todo el curso, con valores **realistas** desde el principio.
- Dos configuraciones:
  - **sin motores**: solo los eslabones (péndulo libre, dinámica, cinemática);
  - **con motores**: suma los efectos de los actuadores seleccionados de catálogo
    (inercia del rotor `Jm`, rozamiento `B`/`Tc`, reducción `G`) y la **masa del motor 2
    montado en el extremo del eslabón 1**.
- Las notebooks de dinámica y control dicen explícitamente qué configuración usan.
- **Eslabones**: barras macizas de aluminio (ρ = 2700 kg/m³) de sección cuadrada 20 × 20 mm,
  distancia entre ejes `a1 = a2 = 0.2 m` (largo total 0.22 m). Resulta, para cada eslabón,
  `m = 0.2376 kg`, centro de masa a 0.1 m de la junta e `Izz = m·(L² + w²)/12 = 9.66e-4 kg·m²`.
- **Reducción baja** (`G = 10` en ambos ejes), para que el acoplamiento dinámico entre ejes
  se note y el control tenga trabajo que hacer.
- **Motores genéricos**, con valores típicos de catálogo pero sin marca ni modelo: la selección
  de motores reales es parte del trabajo de los alumnos.

| Parámetro (lado del motor) | Motor 1 (en la base) | Motor 2 (sobre el eslabón 1) |
|---|---|---|
| Inercia del rotor `Jm` | 1.4e-5 kg·m² | 1.1e-6 kg·m² |
| Rozamiento viscoso `B` | 5e-5 N·m·s/rad | 5e-6 N·m·s/rad |
| Torque nominal (continuo) | 0.18 N·m | 0.03 N·m |
| Torque pico | 1.0 N·m | 0.25 N·m |
| Masa motor + reductor | (no afecta: va fijo) | 0.25 kg, cilindro de r = 12.5 mm sobre el eje 2 |

- Con motores, el eslabón 1 incluye al motor 2: `m1 = 0.4876 kg`, centro de masa a 0.1513 m
  de la junta 1, `Izz1 = 2.20e-3 kg·m²`. El eslabón 2 no cambia.
- Verificación (dinámica inversa sobre la trayectoria de `1.control_PD`): torque máximo de motor
  0.17 / 0.03 N·m y valor eficaz 0.12 / 0.02 N·m, dentro de los valores nominales.
  `M11` varía entre 0.018 y 0.037 kg·m² según `q2`, y `Jm·G²` representa solo un 4–8 % de esa
  inercia: el acoplamiento y la no linealidad pesan.

### SCARA e IRB140

- Se unifican al trabajar cada tema, según lo que necesite ese contexto. Definiciones actuales:
  `cinematica_SCARA`, `ejercicios_parcial`, `cinematica_IRB140_RTB`, `singularidades_IRB140`,
  `jacobiano_simbolico`.

## 4. Convenciones de modelado y simulación

- **Unidades SI** en todo el código. Nada de milímetros multiplicados por `1e-3`.
- **Ángulos**: radianes en el código; **grados** en gráficos y textos para el alumno.
- **DH estándar** (convención de rtb `RevoluteDH`/`PrismaticDH`).
- **Robots planos**: el movimiento ocurre en el plano XY y la gravedad va en −Y
  (`gravity=[0, -9.8, 0]`). En MuJoCo, la terna mundo coincide con la terna base DH.
- **Control**: la acción de control `u` es el **torque del motor**; a la junta llega `G·u`.
  La saturación es una propiedad del motor (la aplica el simulador), no del controlador.
- **Control discreto**: período `Ts = 1 ms`, `u` constante entre muestras. El controlador es una
  **función** `u = control(t, q, qd, q_ref, qd_ref, qdd_ref, estado)`, evaluada una vez por muestra.
  `estado` es un diccionario que el simulador crea vacío al empezar cada simulación: el controlador
  guarda ahí lo que tenga que recordar entre muestras (la integral del PID, un filtro, ...), igual que el
  interpolador en tiempo real del tema 04.
- **Control de fuerza** (tema 07): el controlador recibe además la fuerza medida y la referencia de posición del
  extremo: `u = control(t, q, qd, F, q_ref, qd_ref, p_ref, estado)`.

## 5. Notebooks

### Estructura

1. **Título** y una **introducción breve** (2 a 4 líneas: qué se hace y para qué).
   Sin secciones de "Objetivos", "Competencias" ni otra información pensada para el docente:
   eso va, si hace falta, en el README del tema.
2. **Configuración**: una única celda, igual en todas las notebooks (instalación en Colab,
   imports, estilo de gráficos).
3. **Desarrollo** en secciones, con la **teoría intercalada** con el código, donde se usa.
4. **Para explorar** (opcional): preguntas y variaciones para el alumno.

### Nombres

- Archivos con número de orden dentro del tema: `1.control_PD.ipynb`, `4a.SMC_teoria.ipynb`.
- Textos, comentarios, funciones y variables en **castellano**. Se conservan los símbolos
  habituales de la materia (`q`, `qd`, `qdd`, `tau`, `Kp`, `Kd`, `J`, `M`, `C`, `G`).
- Funciones con verbo en infinitivo: `graficar_evolucion`, `animar_robot`, `simular_lazo`.

### Celda de configuración

```python
# Configuración (no modificar)
import sys
if 'google.colab' in sys.modules:
    %pip install -q "robolib @ git+https://github.com/pgonfiuba/robotica@v2027.1"

import numpy as np
import matplotlib.pyplot as plt
import roboticstoolbox as rtb
import spatialmath as sm
from robolib import graficos, animacion
graficos.usar_estilo()
```

- Al importar `robolib` se configura el entorno (por ejemplo, MuJoCo en Colab): por eso
  `robolib` se importa **antes** que `mujoco`.
- Mientras la reorganización está en desarrollo, se instala desde la rama (`@2027`) en lugar
  de la etiqueta.

### Notación matemática (celdas markdown)

- **Vectores**: minúscula en negrita, sin flecha: `$\mathbf{p}$`, `$\mathbf{k}$`, `$\mathbf{q}$`.
  Los ejes de las ternas son versores: `$\mathbf{x}_1$`, `$\mathbf{z}_0$`.
- **Matrices**: mayúscula: `$R$`, `$A^1_0$`, `$M(\mathbf{q})$`.
- **Transpuesta**: `^\top` (`$R^\top$`, `$[3,4,5]^\top$`).
- **Escalares**: cursiva normal (`$\theta$`, `$q_1$`).
- Los cuaterniones se escriben `$Q$`.

## 6. Gráficos

- Un único estilo (`graficos.usar_estilo()`): tamaños, fuentes, grilla, colores.
- **Un color por eje**, el mismo en todas las figuras del curso (eje 1, eje 2, ...).
- **Referencia en línea de trazos** del mismo color que la variable real.
- Etiquetas con unidades entre corchetes: `q [°]`, `τ [N m]`, `t [s]`.
- Figuras estándar de `robolib.graficos` para lo que se repite: evolución articular
  (q, q̇, τ en función de t), error de seguimiento, trayectoria del extremo en XY.

## 7. Animaciones

- Una sola implementación en `robolib.animacion`, basada en `matplotlib.animation`.
- Salida en video HTML5 si hay `ffmpeg`; si no, animación HTML interactiva (`to_jshtml`).
  Funciona igual en Colab y en local.
- Las simulaciones en MuJoCo se muestran con `animacion.video_mujoco`.
- En los modelos de MuJoCo, cada eslabón se dibuja con **el color de su eje** en los gráficos
  (`graficos.COLORES`: eslabón 1 azul, eslabón 2 naranja, ...), para que se distingan del fondo y se
  asocien con las curvas.

## 8. Entorno e instalación

- `environment.yml` (conda-forge, Python 3.12) y `requirements.txt` en la raíz.
- Las notebooks no dependen de rutas relativas ni de `sys.path`: todo lo compartido se
  importa de `robolib` instalado.
- Las notebooks deben funcionar en **Colab** sin pasos manuales (sin reiniciar el kernel,
  sin subir archivos).
- MuJoCo en Colab necesita `MUJOCO_GL=egl` antes de importarlo (lo resuelve `robolib.entorno`).

## 9. Calidad

- Un *workflow* de GitHub Actions ejecuta todas las notebooks en cada *pull request*.
  Una notebook que no corre de principio a fin no se integra.
- Las notebooks se guardan **con sus resultados**, para poder leerlas directamente en GitHub.
  Antes de cada commit se ejecutan completas, de principio a fin, para que las salidas sean
  consistentes. Las animaciones deben tener un tamaño razonable (pocos MB por notebook).

## 10. Estructura de carpetas

Sin acentos ni espacios (facilitan rutas, URLs de Colab y uso desde la terminal), con número
de orden y un `README.md` por tema:

```
01_sistemas_de_referencia/
02_cinematica_posicion/
03_cinematica_velocidades/
04_trayectorias/
05_dinamica/
06_control_posicion/
07_control_fuerzas/
robolib/
```
