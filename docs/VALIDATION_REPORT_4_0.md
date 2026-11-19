# Informe de validación LOTTERY 4.0 (solo números medidos)

Entorno: sandbox CPU, Python 3.13, N=1500 sorteos (Chispazo; Tris para «sesgo por posición»; Melate para «cambio de reglas»), B=200, α=0.05.
Detección = algún estadístico primario sobrevive a BH (descubrimiento) o el detector específico del escenario se activa.

## Suite de pruebas
335 pruebas, **OK**, 12 omitidas (rutas opcionales). Incluye 36 pruebas nuevas de 4.0 (config, Holm, MC adaptativo, integridad, atribución, físico,
clasificación, escenarios, integración y UI).

## Los 13 escenarios (10 réplicas c/u, semilla 20260101)
| Escenario | Esperado | Detecciones | Tasa | IC95 (Clopper-Pearson) |
|---|---|---|---|---|
| Uniforme | NO_DETECTAR | 2/10 | 0.20 | (0.025, 0.556) |
| Sesgo leve de una bola (2×) | DETECTAR | 10/10 | 1.0 | (0.692, 1.0) |
| Sesgo fuerte de una bola (6×) | DETECTAR | 10/10 | 1.0 | (0.692, 1.0) |
| Sesgo por posición | DETECTAR | 10/10 | 1.0 | (0.692, 1.0) |
| Dependencia entre pares | DETECTAR | 10/10 | 1.0 | (0.692, 1.0) |
| Cambio de régimen | DETECTAR | 10/10 | 1.0 | (0.692, 1.0) |
| Cambio de máquina (coincide con época) | NO_IDENTIFICABLE | 10/10 | 1.0 | (0.692, 1.0) |
| Cambio de conjunto (bloques alternos) | DETECTAR | 10/10 | 1.0 | (0.692, 1.0) |
| Alteración de orden (con orden real) | DETECTAR | 10/10 | 1.0 | (0.692, 1.0) |
| Datos duplicados | DETECTAR | 10/10 | 1.0 | (0.692, 1.0) |
| Datos faltantes | DETECTAR | 10/10 | 1.0 | (0.692, 1.0) |
| Cambio histórico de reglas | DETECTAR | 10/10 | 1.0 | (0.692, 1.0) |
| Anomalías puramente aleatorias | NO_DETECTAR | 0/10 | 0.0 | (0.0, 0.308) |

Con 10 réplicas los IC son anchos (un 10/10 solo garantiza potencia ≥ 0.69 con 95 %). Para precisar los falsos positivos se repitieron
los dos escenarios nulos con 40 réplicas (semilla 777): **uniforme 0/40** (IC 0–0.088) y **anomalías aleatorias 4/40 = 0.10** (IC 0.028–0.237).
Agregando todas las réplicas nulas (10+10+40+40 = 100): **6 falsos positivos → 0.06**, compatible con el α nominal de 0.05, aunque el IC sigue
siendo amplio (el 2/10 inicial en «uniforme» fue ruido de muestreo, no reproducido con 40 réplicas). Recomendación: usar `--escenarios_4_0 --reps_escenarios 40` o más antes de citar un FP.

## Atribución
* Factor `dia_semana` sobre datos con sesgo global (sin efecto de día): 3.7 % de p<0.05 en 300 réplicas (B=99) → calibrado.
* Máquina coincidente con la época: declarada NO_IDENTIFICABLE en 10/10 réplicas del escenario; nunca atribuida.

## Qué NO está validado
Potencia por tamaño de efecto fino (solo 2× y 6× en un juego), juegos distintos de Chispazo en la mayoría de escenarios, rutas con librerías
opcionales, y todo lo que depende de datos físicos reales (no se aportaron; los módulos correspondientes quedan PENDIENTE_DE_INSTRUMENTACION).
