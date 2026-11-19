# Benchmarks medidos (LOTTERY 3.0)

Generados con `python benchmark_3_0.py` (JSON crudo: `docs/benchmark_3_0.json`). Entorno: Linux, Python 3.13, **2 CPUs, sin torch ni GPU**, solo numpy/scipy.
En tu RTX 4060 Ti los tiempos del nulo físico bajarán (`nulo_fisico` usa CUDA si `dispositivo: auto`), pero **esas cifras no se midieron aquí**.

## Tiempos por módulo (segundos, B=100)
| Módulo | Chispazo N=1500 | Melate N=1200 |
|---|---|---|
| Motor de hipótesis (CRT/familia 490+ hipótesis, 6 etapas) | 0.31 | 0.56 |
| Scan Kulldorff MaxT | 0.50 | 0.70 |
| EVT (GPD, índice extremal, GEV) | 6.32 | 6.43 |
| Ising / máxima entropía (campo medio) | 0.28 | 0.74 |
| Fisher-Rao | 0.13 | 0.14 |
| Wavelets y ciclos | 0.38 | 0.34 |
| TDA H0/H1 (nativo) | 2.43 | 2.32 |
| KernelCPD (nativo) | 0.79 | 1.09 |
| Bayes jerárquico (T=400) | 0.09 | 0.11 |
| **Orquestador completo (B=100)** | **11.9** | **13.4** |

Con B=300 (por defecto) el orquestador tardó ≈36 s en Chispazo N=1500 (medida aparte, con estabilidad entre mitades activa).

## Calibración bajo el nulo (control negativo del motor de hipótesis, α=0.05, B=100)
| Juego | N | Réplicas | Tasa FWER | Exploratoria pendiente |
|---|---|---|---|---|
| Chispazo | 1200 | 120 | **5.0 %** (6/120) | 1.7 % |
| Tris | 1500 | 40 | 0.0 % | 0.0 % |
| Melate | 1200 | 40 | 5.0 % (2/40) | 2.5 % |

## Potencia del motor (Chispazo N=1500, 20 réplicas por escenario, detección FWER)
| Sesgo sembrado | Detección |
|---|---|
| 1 número × 1.5 | 90 % |
| 1 número × 2.0 | 100 % |
| 2 números × 2.2 | 100 % |

Un sesgo menor que ×1.5 sobre un solo número con N=1500 no es fiable de detectar: ver el MDE que reporta cada corrida.

## Ventaja fuera de muestra (walk-forward anidado, 3 bloques, bits/sorteo; IC95 estacionario)
| Escenario | Modelo | IG marginal [IC95] | IG conjunta sin reemplazo [IC95] |
|---|---|---|---|
| Nulo uniforme | EWMA | −0.0062 [−0.0114, −0.0012] | −0.0063 [−0.0115, −0.0012] |
| Nulo uniforme | GNN_SAGE | −0.0052 [−0.0108, +0.0004] | −0.0052 [−0.0108, +0.0004] |
| Par (1,2) en 30 % de sorteos | EWMA | +0.450 [0.393, 0.515] | +0.443 [0.386, 0.507] |
| Par (1,2) en 30 % de sorteos | GNN_SAGE | +0.562 [0.469, 0.667] | +0.539 [0.446, 0.643] |

Lectura: bajo el nulo ningún modelo gana (EWMA incluso pierde significativamente por sobreajuste); con una estructura real que coocurre la GNN supera a EWMA porque usa el grafo de pares. La versión torch/CUDA de la GNN **no** se midió.
