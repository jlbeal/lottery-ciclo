# Validación científica (solo hechos medidos)

## 1. Correcciones obligatorias
| Requisito | Verificación |
|---|---|
| Verosimilitud conjunta sin reemplazo | La probabilidad suma 1.0000000 sobre las C(28,5)=98 280 combinaciones; con p uniforme vale −log C(K,n) exacto (Melate); ganancia conjunta 0 para el uniforme; positiva/negativa para modelos que concentran/evitan lo sorteado (pruebas unitarias). |
| NIST/Dieharder calibrados vs nulo físico | `p_final` del NIST es el p calibrado contra el simulador nulo exacto; la asintótica queda en `p_conservador`. Suite completa sin regresiones. *Dieharder (`dieharder_py.py`) ya comparaba contra el nulo calibrado; no se modificó.* |
| Efecto + potencia + estabilidad | Cada fila de `hallazgos` y del motor incluye efecto (odds ratio, KL, exceso relativo o z), potencia/MDE, `estable_mitades` y `p_min_posible`. |

## 2. Hallazgos metodológicos propios (importantes)
1. **FWER inflado** (35-72 %) al estandarizar columnas con momentos estimados antes del maxT → sustituido.
2. **minP por rangos empíricos degenerado**: p_ajustado≈0.96 con z=172 cuando el nº de hipótesis (≈490) supera a B. → pivote analítico común con máximo simulado. Resultado: control negativo 5.0 % y detección del 90-100 % en los sesgos sembrados.
3. **Resolución Monte Carlo**: con B pequeño ningún método puede rechazar tras BH (p mínimo=1/(B+1)). Se agregó `limitacion_resolucion` y una advertencia explícita; por eso el modo "Rápido" solo explora.

## 3. Validación de cada módulo contra señales inyectadas (todas con prueba unitaria)
| Módulo | Nulo | Con señal |
|---|---|---|
| CRT EWMA|frecuencia | p>0.02 en iid | p<0.05 con dependencia temporal real (60 % de repetición) |
| Scan MaxT | ≤5/24 rechazos (nominal 5 %) | detecta ventana local ×4 y localiza la salida |
| EVT | θ(iid)>0.6 | θ(AR 0.9)<0.5; ξ GPD de Pareto(3) ≈ 1/3 ±0.12 |
| Ising | |z|<4 | par acoplado → z>5, p<0.05 |
| Fisher-Rao | propiedades métricas (simetría, triangular, π para extremos) | deriva sembrada → p<0.05 |
| KernelCPD | p>0.05 | corte localizado a <80 sorteos del real (600) |
| TDA | círculo → 1 barra H1 larga; W1/bottleneck(self)=0; simetría | nulo: p>0.01 |
| Wavelets | Parseval exacto; periodo 16 detectado | ciclo de 7 sorteos sembrado → p<0.05 |
| GNN | sobre ruido: ganancia <0.01 | con par coocurrente: ganancia >0.05 |
| Monitor online | falsas alarmas <3 por 1000 sorteos | alarmas tras la deriva, ninguna antes |
| Conformal | cobertura media ≥ 88 % (objetivo 90 %) | — |

## 4. Límites honestos
- **Bayes jerárquico**: el factor de Bayes Dirichlet-multinomial es poco sensible a un único número sesgado (con ×1.6 en un número de 28 dio log10 BF = −2.5, favoreciendo al uniforme). Detecta mejor desviaciones repartidas; para un número aislado manda el motor de hipótesis.
- **Conformal marginal**: con p≈0.18 por número el conjunto de predicción resulta {0,1} el 100 % de las veces: la garantía de cobertura se cumple pero **no es informativo**; es consistente con no tener señal.
- **Ising por campo medio** es una aproximación (no máxima verosimilitud exacta); sirve como estadístico calibrado, no como modelo físico. Con cardinalidad fija la magnetización/susceptibilidad son constantes y se omiten por degeneradas.
- **TDA**: H2 solo con `ripser`; la ruta nativa llega a H1 con ≤ ~60 puntos.
- **No probado aquí**: rutas de torch/CUDA, PyMC/ArviZ (NUTS, PSIS-LOO), ruptures, river, mapie, ripser, persim, pandera, pyarrow.
- Ningún hallazgo se declara `CONFIRMADA_PROSPECTIVA` sin sorteos posteriores al registro; todas las conclusiones se redactan como *evidencia de desviación respecto al mecanismo nulo bajo estas pruebas y periodos*.
