# Auditoría Técnica de Segunda Generación (LOTTERY 3.0)

Alcance: revisión del proyecto existente (Entregas 1-4) antes de añadir nada, para **no duplicar** y solo completar lo que faltaba.
La carpeta "Github" con 7 zips se revisó contra el código vigente; lo que ya estaba cubierto no se reescribió.

## Hallazgos sobre el código existente (corregidos)

| # | Hallazgo | Corrección | Archivo |
|---|---|---|---|
| 1 | La evaluación predictiva usaba solo pérdidas Bernoulli marginales independientes; en Melate/Chispazo los números de un sorteo **no** son independientes (cardinalidad fija, sin reemplazo). | Verosimilitud conjunta exacta de cardinalidad fija: `P(S)=Π w_i / e_n(w)`, `w=p/(1-p)` (polinomio simétrico elemental) y producto de categóricas para juegos posicionales. Se reporta `IG_conjunta_bits` junto a la marginal. Verificado: suma 1.0 sobre las C(28,5)=98 280 combinaciones. | `modelos_conjunto.py` |
| 2 | `p_final` de NIST comparaba con asintóticas de bits i.i.d., que no describen una lotería sin reemplazo. | `p_final` = p calibrado contra la distribución empírica del simulador nulo físico exacto; se conserva la asintótica como `p_conservador`. | `nist_sp800_22.py` |
| 3 | Hallazgos con p<0.05 sin tamaño de efecto, potencia ni estabilidad. | Todo hallazgo lleva `efecto`, `potencia_aprox` (o MDE en el motor), `estable_mitades` y `p_min_posible`. | `signal_discovery.py` |
| 4 | (Detectado al construir el motor) El maxT/minP con columnas estandarizadas con momentos estimados de las réplicas inflaba el FWER (35-72 % en historiales nulos). | minP de Westfall-Young con pivote analítico común (`-log p` de χ²₁) y máximo simulado con réplicas del nulo exacto. | `signal_discovery.py`, `multiplicidad.py` |
| 5 | (Detectado en las pruebas) El minP por rangos empíricos daba `p_ajustado≈0.96` incluso con z=172 (con m≫B casi toda réplica es el máximo de alguna columna). | Se sustituyó por el pivote analítico; ahora el sesgo sembrado se detecta y el control negativo da 5.0 %. | `signal_discovery.py` |

## Tabla archivo por archivo

| Archivo | Estado antes | Qué se hizo en 3.0 |
|---|---|---|
| `lottery_master.py`, `config.yaml` | existían | **Modificados**: claves `signal_discovery` y `data_engineering` (CFG_DEFECTO == YAML), flags `--signal_discovery`, `--modo_tesis`, `--pipeline_datos`, paso opcional dentro de la auditoría, hash de código ampliado |
| `modelos_conjunto.py` | existía | **Modificado**: verosimilitud conjunta, `IG_conjunta_bits`, `REGISTRO_EXTRA` (modelos opt-in) |
| `nist_sp800_22.py`, `forense_tesis.py` | existían | **Modificados**: p calibrado vs nulo físico |
| `multiplicidad.py` | existía | **Modificado**: `westfall_young_minP` |
| `audit_db.py` | existía | **Modificado**: tablas `hipotesis`, `hipotesis_familias`, `experimentos` y sus funciones |
| `fisica_estadistica.py` | existía | **Modificado**: Ising / máxima entropía por pares (campo medio) calibrado vs nulo |
| `app_ui.py` | existía | **Modificado**: 8.ª pestaña "🔬 Signal Discovery 3.0" |
| `tests/test_lottery.py` | existía | **Ampliado** con 42 pruebas 3.0 |
| `requirements-opcional.txt` | existía | **Ampliado** (ruptures, river, mapie, pymc, arviz, ripser, persim, pandera, pyarrow) |
| `signal_discovery.py` | no existía | **Nuevo**: CRT, scan statistics, motor de hipótesis de 6 etapas, orquestador de las 5 preguntas |
| `evt_avanzado.py` | no existía | **Nuevo**: Hill, GPD, umbral POT adaptativo, declustering, índice extremal, GEV vs GPD |
| `bayes_jerarquico.py` | no existía | **Nuevo**: Beta-Binomial jerárquico nativo + adaptador PyMC/ArviZ |
| `tda_avanzado.py` | no existía | **Nuevo**: H0/H1 nativo, paisajes, entropía, Wasserstein, bottleneck |
| `espectral_wavelet.py` | no existía | **Nuevo**: DWT, CWT Morlet, coherencia, cicloestacionariedad |
| `geometria_info.py` | no existía | **Nuevo**: Fisher, Fisher-Rao, deriva geométrica |
| `cambios_kernel.py` | no existía | **Nuevo**: KernelCPD RBF (ruptures o DP nativa) calibrado |
| `gnn_temporal.py` | no existía | **Nuevo**: GraphSAGE nativo + versión torch/CUDA (sin probar aquí) |
| `online_conformal.py` | no existía | **Nuevo**: ADWIN / Page-Hinkley (river o nativo) + conformal |
| `data_engineering.py` | no existía | **Nuevo**: data lake de 6 capas, validación de esquema, linaje |
| `experimental_lab.py` | no existía | **Nuevo**: tómbola paramétrica y QRNG de referencia, aislado |
| `benchmark_3_0.py` | no existía | **Nuevo**: mide tiempos, calibración y potencia |

## Lo que NO se implementó (y por qué)

Del prompt maestro quedan **fuera**, y no se simulan ni se declaran hechos: CFD de fluidos, DEM con parámetros medidos, visión por computador sobre video de la tómbola, normalizing flows, difusión, SDE neuronales, deep kernel learning, procesos de Hawkes neuronales y un laboratorio cuántico completo. Requieren datos físicos o dependencias pesadas que no existen en este proyecto; `experimental_lab.py` deja solo un esqueleto ilustrativo.
Tampoco se pudo ejecutar aquí (el sandbox no tiene torch, pymc, ruptures, river, mapie, ripser, persim, pandera ni pyarrow): las rutas opcionales de esas librerías están escritas con carga perezosa y **sin probar**; sí están probados los fallbacks nativos.
