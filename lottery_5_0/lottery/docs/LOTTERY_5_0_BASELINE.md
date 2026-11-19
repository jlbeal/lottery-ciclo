# LOTTERY 5.0 · Fase 0 — Línea base verificable de LOTTERY 4.1

Fecha: 2026-11-16 · Estrategia: ver `LOTTERY_5_0_PROGRESS.md`. Esta fase NO modificó nada: es solo medición.

## 1. Resultado real de las pruebas (4.1, antes de tocar nada)

- `python -m unittest tests.test_lottery`: **344 pruebas, OK, 12 omitidas**, 592 s (entorno sin GPU).
- Las 12 omitidas dependen del entorno (según los decoradores de skip del test): PyTorch/CUDA (rutas GPU, GNN, SetTransformer), PyMC/NUTS, pyarrow (parquet), `SIGKILL` (Windows) y Streamlit real (con Streamlit instalado solo se compila la UI). No se corrieron aquí y NO se dan por pasadas: las de GPU deben verificarse en tu máquina.
- Ninguna prueba falla en la línea base. Hay `ResourceWarning` (archivos abiertos sin `with`) en código y tests antiguos: ruido, no errores.

## 2. Tiempos y memoria medidos (este entorno, solo CPU)

- Signal Discovery Rápido, Melate simulado N=1500, B=99: **6.0 s**, pico de memoria **267 MB** (RSS).
- Suite completa: 592 s. Los tiempos de modelos reales en GPU (tu RTX 4060 Ti) salen de `monitor/tiempos_modelos.csv` de tu máquina: aquí NO se pudieron medir (sin GPU).
- GPU en este entorno: torch no instalado en este entorno.

## 3. Inventario de módulos (57 archivos .py en `lottery/`; el prompt habla de 54, hoy hay 57 tras 4.0/4.1)

| Módulo | Líneas | Rol (primera línea de su docstring) |
|---|---:|---|
| `acciones.py` | 357 | acciones.py - Operaciones del sistema ejecutables SIN terminal (Centro de Control del navegador, 4.1). |
| `anomalias.py` | 226 | anomalias.py - CAPA 3 (2.0-thesis): anomalías, predicción conforme, e-values, redes de co-ocurrencia y TDA (H0 |
| `app_ui.py` | 2063 | app_ui.py - Interfaz Streamlit del sistema de auditoría de loterías. |
| `atribucion_sesgo.py` | 326 | atribucion_sesgo.py - Motor de atribución de sesgo (LOTTERY 4.0, OBJ07). |
| `audit_db.py` | 808 | audit_db.py - Registro de auditoría en SQLite (registros/auditoria_ejecuciones.db). |
| `bayes_jerarquico.py` | 230 | bayes_jerarquico.py - LOTTERY 3.0: modelado bayesiano jerárquico con efectos cruzados, regularizado hacia el u |
| `benchmark_3_0.py` | 125 | benchmark_3_0.py - mide (no estima) tiempos, calibración y potencia de los módulos LOTTERY 3.0. |
| `black_box.py` | 658 | black_box.py - "Caja negra" de las corridas largas: registra POR QUÉ terminó (o murió) una corrida y cuánto us |
| `cambios_kernel.py` | 137 | cambios_kernel.py - LOTTERY 3.0: Kernel Change Point Detection (KernelCPD, kernel RBF) con ruta nativa. |
| `clasificacion_forense.py` | 223 | clasificacion_forense.py - Clasificación en 8 niveles ordenados (LOTTERY 4.0). Regla crítica: NUNCA se clasifi |
| `config_forense.py` | 283 | config_forense.py - Carga, validación y documentación de config_forensic.yaml (LOTTERY 4.0). |
| `crf_lineal.py` | 72 | crf_lineal.py - CRF de cadena lineal de 2 estados (esfera ausente/presente) con funciones GENÉRICAS que sirven |
| `data_engineering.py` | 265 | data_engineering.py - LOTTERY 3.0: data lake de 6 capas, validación de esquema y linaje en SQLite. |
| `deep_audit.py` | 423 | deep_audit.py - Auditoría profunda de anomalías: VAE + encoder tipo PatchTST (PyTorch CUDA) entrenado SOLO con |
| `descargar_sorteos.py` | 375 | descargar_sorteos.py - Descarga/actualiza los históricos oficiales de 7 juegos y verifica frescura. |
| `dieharder_py.py` | 359 | dieharder_py.py - Equivalentes ESCALADOS de las 15 pruebas Dieharder, nativos en Python (sin ejecutar el binar |
| `econometrics_forensic.py` | 365 | econometrics_forensic.py - Pilar 6: anti-selección financiera y econometría de conteos/cuantiles. |
| `economia.py` | 276 | economia.py - CAPA 5 (2.0-thesis): valor esperado (+EV) y anti-aglomeración. |
| `espectral_wavelet.py` | 150 | espectral_wavelet.py - LOTTERY 3.0: DWT, CWT (Morlet), coherencia wavelet y cicloestacionariedad, calibrados v |
| `evt_avanzado.py` | 258 | evt_avanzado.py - LOTTERY 3.0: Teoría de Valores Extremos avanzada. |
| `experimental_lab.py` | 90 | experimental_lab.py - LOTTERY 3.0: laboratorio OPCIONAL y aislado. No lo importa ningún módulo del flujo princ |
| `features_avanzadas.py` | 342 | features_avanzadas.py - Ingeniería de características enriquecida, SIN fuga de datos. |
| `fisica_estadistica.py` | 426 | fisica_estadistica.py - Sesgo mecánico y dependencia intra-sorteo (física estadística). |
| `forense_fisico.py` | 182 | forense_fisico.py - Forense físico (LOTTERY 4.0, OBJ04) SIN inventar mediciones. |
| `forense_investigacion.py` | 246 | forense_investigacion.py - Orquestador de la investigación forense 4.0. No duplica motores: encadena los exist |
| `forense_tesis.py` | 162 | forense_tesis.py - Orquestador de la batería forense 2.0-thesis (Capas 1-2): NIST SP800-22, Dieharder escalado |
| `forensics.py` | 770 | forensics.py - Detectores forenses (pilares 1-4 de la especificación). |
| `games_spec.py` | 661 | games_spec.py - Motor polimórfico de juegos de lotería mexicanos. |
| `ganadores.py` | 604 | ganadores.py - Lee, consolida y ACTUALIZA los archivos de ganadores (Melate, Revancha, Revanchita, Melate-Retr |
| `geometria_info.py` | 107 | geometria_info.py - LOTTERY 3.0: geometría de la información sobre el símplex de frecuencias. |
| `gnn_temporal.py` | 214 | gnn_temporal.py - LOTTERY 3.0: GNN temporal sobre grafos dinámicos de coocurrencia (GraphSAGE), evaluada con e |
| `gpu_montecarlo.py` | 176 | gpu_montecarlo.py - Monte Carlo masivo vectorizado (CUDA / CPU / NumPy) y modelo Dirichlet-Multinomial jerárqu |
| `gpu_utils.py` | 364 | gpu_utils.py - Gestor de dispositivo (CUDA / CPU) y "backend" de arreglos con una sola API. |
| `info_teoria.py` | 255 | info_teoria.py - Teoría de la información con calibración por permutación / nulo físico (nunca se acepta una s |
| `integridad_datos.py` | 253 | integridad_datos.py - DATA_INTEGRITY (LOTTERY 4.0): integridad, trazabilidad, reglas históricas y orden de ext |
| `latex_tesis.py` | 82 | latex_tesis.py - Exportación LaTeX 2.0-thesis: lee los CSV que dejan los comandos de cada capa |
| `lottery_master.py` | 1267 | lottery_master.py - Orquestador CLI del sistema de auditoría de loterías (7 juegos). |
| `mc_adaptativo.py` | 156 | mc_adaptativo.py - Monte Carlo de precisión adaptativa bajo el nulo físico (LOTTERY 4.0). |
| `meta_evaluator.py` | 346 | meta_evaluator.py - Bucle cerrado N -> N+1 (pre-registro de predicciones y evaluación posterior). |
| `modelos_conjunto.py` | 459 | modelos_conjunto.py - CAPA 4 (2.0-thesis): modelos de conjunto, evaluación anidada y pruebas de superioridad. |
| `models_forensic.py` | 1294 | models_forensic.py - Zoo de modelos predictivos + walk-forward sin fuga + evaluación + Honesty Gate. |
| `multiplicidad.py` | 239 | multiplicidad.py - Control de multiplicidad sobre TODA la batería de pruebas (no reglas ad hoc tipo "fallan >= |
| `nist_sp800_22.py` | 402 | nist_sp800_22.py - Batería NIST SP 800-22 sobre el flujo binario de los sorteos (13 pruebas + variante de excu |
| `nulo_fisico.py` | 186 | nulo_fisico.py - CAPA 1: modelo nulo físico exacto y calibración de colas. |
| `online_conformal.py` | 227 | online_conformal.py - LOTTERY 3.0: auditoría en streaming por sorteo nuevo + predicción conformal. |
| `outliers_forensic.py` | 297 | outliers_forensic.py - Pilar 5: detección de sorteos atípicos, calibrada con sorteos justos simulados. |
| `produccion.py` | 231 | produccion.py - Pronóstico diario con modelos GUARDADOS y reentrenamiento solo cuando toca. |
| `pruebas_extra.py` | 386 | pruebas_extra.py - Pruebas y diagnósticos adicionales (rachas, cortes por época, métodos de libros de texto). |
| `regimenes.py` | 448 | regimenes.py - Econometría de regímenes y cambio estructural. |
| `reporte_forense.py` | 208 | reporte_forense.py - Informe forense en Markdown con las 12 secciones exigidas por el prompt 4.0. Todo número  |
| `signal_discovery.py` | 958 | signal_discovery.py - LOTTERY 3.0: Signal Discovery Engine. |
| `simulador_escenarios.py` | 237 | simulador_escenarios.py - Los 13 escenarios sintéticos del prompt 4.0 con VERDAD CONOCIDA, para medir (no supo |
| `tda_avanzado.py` | 242 | tda_avanzado.py - LOTTERY 3.0: homología persistente H0/H1(/H2) sobre nubes de ventanas de sorteos. |
| `thesis_experiments.py` | 246 | thesis_experiments.py - Experimentos para la tesis y exportación LaTeX. |
| `validacion_negativa.py` | 298 | validacion_negativa.py - Suite de validación negativa y curvas de potencia (2.0-thesis). |
| `verificacion.py` | 140 | verificacion.py - Cruce POST-SORTEO de las predicciones guardadas contra los resultados oficiales. |
| `wheeling.py` | 393 | wheeling.py - Optimizador de cobertura (wheeling) por Recocido Simulado vectorizado (CUDA / CPU / NumPy). |

## 4. Duplicidades y solapamientos detectados

- **Configuración:** `config.yaml` (principal), `config_forensic.yaml` + `config_forense.py` (forense 4.0) y bloques `signal_discovery` dentro de `lottery_master.CONFIG_DEFECTO`. Tres fuentes; se unifican en Fase 6, no antes.
- **Multiplicidad / p Monte Carlo (verificado con grep):** la fuente es `multiplicidad.py`, pero hay copias independientes de BH en `forensics.bh_qvalues`, `pruebas_extra._bh` y `gpu_montecarlo.bh_qvalores`, y un p Monte Carlo propio en `anomalias._mc_p` (que además duplica ×2·min para bilateral). Son candidatos a delegar en `multiplicidad`/`mc_adaptativo` (no se tocan en Fase 1 para no cambiar resultados sin pruebas de equivalencia).
- **Nombres del prompt 5.0 vs. módulos existentes:** `forensic_evidence_engine` = `clasificacion_forense.py`; `forensic_attribution_engine` = `atribucion_sesgo.py`; `multiplicidad.py` y `mc_adaptativo.py` ya existen. Se EXTIENDEN en lugar de crear duplicados.
- **Forense:** `forensics.py`/`forense_tesis.py`/`forense_investigacion.py`/`forense_fisico.py`/`regimenes.py` cubren capas distintas (2.0, tesis, 4.0, física, régimen); sin duplicación exacta, pero comparten pruebas de frecuencia.

## 5. Errores y debilidades de 4.1 identificados (verificados en el código)

1. `clasificar_hallazgos` copiaba la atribución GLOBAL (primer factor ATRIBUIBLE) a todos los hallazgos omnibus → transferencia indebida. **Corregido en Fase 1.**
2. Los niveles 6-7 (recomendaciones) estaban en la misma escala ordinal que la fuerza estadística; `nivel_global` podía subir por una recomendación. **Corregido en Fase 1** (ejes separados).
3. `mc_adaptativo.p_mc(lado='bi')` centraba en la media de la nula: solo exacto con nulas simétricas; no registraba semillas ni simulaciones totales. **Corregido.**
4. `multiplicidad.py` sin familias explícitas, sin diagnóstico de dependencia y sin pruebas de calibración. **Añadido.**
5. El motor de hipótesis registra candidatos `frecuencia/par/sesión` pero `clasificar_hallazgos` solo clasificaba los 12 omnibus. **Añadido `clasificar_motor`.**
6. Sincronización CLI↔UI: resuelta en 4.1 (registro maestro `ejecuciones`); no se pudo inspeccionar tu base real.
7. **Pendiente (Fase 2):** nadie había medido los falsos positivos de TODA la batería; solo hay un control negativo con pocas réplicas (`negative_controls.reps`).

## 6. Funcionalidad a conservar (no se toca)

Entregas 1-4, LOTTERY 3.0/4.0/4.1: 7 juegos, Capas 1-5, Signal Discovery 3.0, Forense 4.0 (13 escenarios), producción/pronóstico, meta-evaluador, wheeling, Tablero Maestro, panel de acciones, registro maestro, UI con 10 pestañas, config.yaml retrocompatible.

## 7. Estrategia de reversión

- Respaldo íntegro de 4.1: `lottery_4_1.zip` (entregado). Restaurar = descomprimir sobre la carpeta (o conservar esa copia aparte).
- Los cambios de 5.0 son extensiones retrocompatibles (parámetros nuevos opcionales, funciones nuevas): `lado='bi'` cambia de definición (ver Fase 1) y es la única diferencia de comportamiento intencional.
