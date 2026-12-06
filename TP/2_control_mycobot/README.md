# TP 2: control del myCobot 320

Diseñar el control de posición de un robot colaborativo de 6 ejes, el myCobot 320 de Elephant Robotics, sobre
una simulación en MuJoCo. El punto de partida es la notebook
[1. Simulación base](1.simulacion_base.ipynb)
([![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgonfiuba/robotica/blob/2027/TP/2_control_mycobot/1.simulacion_base.ipynb)):
la planta, la rutina estándar, los sensores, un controlador PD sin ajustar y las métricas.

## El problema

El robot repite una rutina de *pick-and-place* (sin objeto) con la herramienta hacia abajo: sube 10 cm en $z$,
se desplaza 15 cm en $x$, baja, espera y vuelve. Con el PD de la notebook base, el extremo se aparta casi 2 cm de la
trayectoria.

**Etapa 1.** Con los tiempos estándar (`tp.rutina_estandar(escala=1)`, ciclo de 3.75 s), diseñar un controlador
que cumpla **todas** las condiciones:

| Condición | Valor |
|---|---|
| Error de posición del extremo durante toda la rutina | < 2 mm |
| Error de posición del extremo mientras la referencia está detenida | < 1 mm |
| Saturación de los motores | nunca |
| Torque eficaz de cada servo | menor que su torque nominal |

**Etapa 2.** Reducir el tiempo de ciclo (`escala < 1`) sin dejar de cumplir las condiciones anteriores ni superar
los límites del robot: 180 °/s en cada junta y 0.7 m/s en el extremo. El resultado es el menor tiempo de ciclo
logrado.

`tp.evaluar(rutina, reg)` calcula todas las métricas y dice si se cumplen.

## Reglas

- La planta (`tp.archivo_modelo()`) y los sensores (`tp.encoder()`) no se modifican.
- El controlador es una función `u = control(t, q, qd, q_ref, qd_ref, qdd_ref, estado)` que se ejecuta cada
  $T_s$ = 1 ms y devuelve el **torque de cada motor** (antes del reductor). Solo puede usar las mediciones
  (posición de los encoders y la velocidad estimada que entrega `tp.encoder()`), la referencia y lo que guarde en
  `estado`.
- El modelo del robot que puede usar el controlador es el **nominal**, `robolib.modelos.MyCobot320`. La planta
  difiere de él, como un robot real de su modelo.
- Las poses de la rutina no se cambian; sí la forma de recorrerlas (perfiles de tramo, tiempos de cada tramo),
  siempre dentro de los límites de velocidad del robot.

## El robot

Cinemática: parámetros DH del robot real y cinemática inversa analítica (`MyCobot320.ikine_a`). Dinámica: masa
total de catálogo (3.3 kg), repartida entre los servos y la estructura. Servos Feetech de la serie BL (24 V,
brushless, encoder magnético de 12 bits). Datos de las hojas de datos del fabricante, a la salida del reductor:

| Ejes | Servo | Reducción | Torque de bloqueo | Torque nominal | Velocidad sin carga | Kt | Masa | Hoja de datos |
|---|---|---|---|---|---|---|---|---|
| 1, 3, 4 | SM8524BL | 254:1 | 85 kg·cm (8.34 N·m) | 25 kg·cm (2.45 N·m) | 65 RPM | 25 kg·cm/A | 215 g | [feetechrc.com](https://www.feetechrc.com/24v-85-kgcm-serial-rs485-bus-steering-gear) |
| 2 | SM120BL | 232:1 | 120 kg·cm (11.77 N·m) | 32 kg·cm (3.14 N·m) | 50 RPM | 30 kg·cm/A | 485 g | [feetechrc.com](https://www.feetechrc.com/24v-120kgcm-modbus-rtu%E8%88%B5%E6%9C%BA) |
| 5, 6 | SM45BL | 353:1 | 45 kg·cm (4.41 N·m) | 15 kg·cm (1.47 N·m) | 70 RPM | 19 kg·cm/A | 100 g | [feetechrc.com](https://www.feetechrc.com/24v-45kgcm-rs485%E4%B8%B2%E5%8F%A3%E6%80%BB%E7%BA%BF%E8%88%B5%E6%9C%BA.html) |

- El torque de bloqueo es el **pico** que puede dar cada motor (la simulación lo satura ahí).
- El rozamiento viscoso se estimó de la corriente sin carga, $B = K_t\,(I_0 - I_{reposo})/\omega_0$.
- La inercia del rotor **no** figura en las hojas de datos: es una estimación.
- Límites del robot (hoja de datos del myCobot 320): 180 °/s por junta, 0.7 m/s en el extremo.

Todos los valores están en `robolib.modelos` (`PARAMETROS_MYCOBOT`, `SERVOS_MYCOBOT`).

## Modelo nominal (el de `MyCobot320`)

Para reproducir el modelo, en Robotics Toolbox u otra herramienta. Todo en unidades SI.

**Cinemática** (DH estándar):

| Eje | d [m] | a [m] | α [rad] | offset [rad] | límites [°] |
|---|---|---|---|---|---|
| 1 | 0.1739 | 0.0 | -π/2 | 0 | -170 a 170 |
| 2 | 0.0 | 0.135 | 0 | -π/2 | -120 a 120 |
| 3 | 0.0 | 0.12 | 0 | 0 | -148 a 148 |
| 4 | 0.08878 | 0.0 | π/2 | π/2 | -120 a 135 |
| 5 | 0.095 | 0.0 | -π/2 | 0 | -169 a 169 |
| 6 | 0.0655 | 0.0 | 0 | 0 | -180 a 180 |

**Eslabones**: masa, centro de masa $\mathbf{r}$ en la terna DH del eslabón y momentos de inercia respecto del centro de masa, en los ejes de esa terna:

| Eslabón | m [kg] | r [m] | Ixx | Iyy | Izz | Ixy | Iyz | Ixz [kg m²] |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.7973 | (2e-05, 0.00766, 0.06046) | 0.001596 | 0.001353 | 0.0004768 | -1.819e-07 | 0.0003272 | 6.763e-07 |
| 2 | 0.6784 | (-0.04463, 0.00021, 0.05038) | 0.001228 | 0.003012 | 0.002128 | 2.97e-06 | -3.338e-06 | 0.0007985 |
| 3 | 0.5551 | (-0.03781, 0.00017, 0.03938) | 0.001114 | 0.002292 | 0.001375 | 2.306e-06 | 3.019e-06 | -0.000667 |
| 4 | 0.2231 | (-1e-05, -0.00678, 0.05001) | 0.0004819 | 0.0004513 | 8.553e-05 | -1.783e-08 | -6.997e-05 | -1.072e-07 |
| 5 | 0.2592 | (-2e-05, 0.00585, 0.02694) | 0.0004257 | 0.000392 | 0.0001084 | 2.025e-08 | 4.035e-05 | -1.427e-07 |
| 6 | 0.0219 | (0.0001, -0.00021, -0.00172) | 5.261e-06 | 5.261e-06 | 9.19e-06 | 0 | 0 | 0 |

**Motores**: inercia del rotor $J_m$ (del lado del motor, estimada), rozamiento viscoso $B$ a la salida del reductor y reducción $N$. Con la convención de Robotics Toolbox (`Jm`, `B` del lado del motor, `G`):

| Eje | Servo | N | Jm [kg m²] | B a la salida [N m s/rad] | B del lado del motor = B / N² | torque pico del motor = bloqueo / N [N m] |
|---|---|---|---|---|---|---|
| 1 | SM8524BL | 254 | 7.8e-07 | 0.0774 | 1.200e-06 | 0.03282 |
| 2 | SM120BL | 232 | 3.1e-06 | 0.0899 | 1.670e-06 | 0.05072 |
| 3 | SM8524BL | 254 | 7.8e-07 | 0.0774 | 1.200e-06 | 0.03282 |
| 4 | SM8524BL | 254 | 7.8e-07 | 0.0774 | 1.200e-06 | 0.03282 |
| 5 | SM45BL | 353 | 1.15e-07 | 0.0356 | 2.857e-07 | 0.0125 |
| 6 | SM45BL | 353 | 1.15e-07 | 0.0356 | 2.857e-07 | 0.0125 |

Gravedad: $-9.8$ m/s² en $-z$ de la terna base.

