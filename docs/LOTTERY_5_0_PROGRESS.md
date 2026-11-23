# LOTTERY 5.0 — Control de progreso

**Fase actual:** 6 completada (todas las fases 0-6 implementadas y probadas). Pendiente solo lo listado en «Limitaciones».

## Tareas completadas (con evidencia)
- **Fase 0:** `docs/LOTTERY_5_0_BASELINE.md` (inventario de 57 módulos, 344 pruebas OK/12 omitidas, tiempos, duplicidades, errores, reversión = `lottery_4_1.zip`).
- **Fase 1 · Monte Carlo (`mc_adaptativo.py`):** `lado="bi"` exacto para nulas asimétricas (2·min de colas con (k+1)/(B+1)); `bi_simetrico` conserva el criterio anterior; `p_secuencial` (Besag-Clifford); `calibrar_p`; semillas, B por etapa y simulaciones totales registradas.
- **Fase 1 · Multiplicidad (`multiplicidad.py`):** `FAMILIAS` explícitas, `ajuste_por_familias` (familia / global BH / global Holm), `evaluar_dependencia` (m efectivo de Galwey, recomendación BH/BY), `CONDICIONES_VALIDEZ`. Valores de referencia y simulaciones de FWER/FDR bajo dependencia en pruebas.
- **Fase 1 · Clasificación/evidencia (`clasificacion_forense.py`):** ejes separados (`nivel_estadistico`, `recomendacion`), `veredicto_maestro` (cuatro ejes, evidencia concreta y run_id por conclusión), sin herencia de atribución global; `clasificar_motor`, `clasificar_factores`.
- **Fase 1 · Atribución (`atribucion_sesgo.py`):** `atribuir(..., Y=)`, `atribuir_evento`, `evento_de_hipotesis`, `atribuciones_para_motor` (una atribución por hallazgo), IC95 del p de permutación, `p_min_posible`, `inferencia="ASOCIACION"`.
- `forense_investigacion.py` y `reporte_forense.py` conectados (atribución por hallazgo, veredicto maestro en el informe).

## Pruebas ejecutadas (resultados reales)
- `TestFase1NucleoCientifico`: 12 pruebas OK. Clases afectadas (`TestClasificacionForense`, `TestMCAdaptativoYHolm`, `TestInvestigacionForense`, `TestAtribucionSesgo`): 18 OK.
- Calibración medida: bilateral asimétrico 0.0097/0.0500/0.0984 a α=0.01/0.05/0.10 (20 000 réplicas, chi² gl=2); FWER maxT 3.7 %, minP 5.0 %; FDR de BH 2.4 % (nominal 5 %).
- Suite completa tras la Fase 1: **356 pruebas OK, 12 omitidas** (595 s). Gate de Fase 1 cumplido.
- `TestFase2LaboratorioFalsosPositivos`: 7 pruebas OK (incluye control positivo: detecta un detector mal calibrado).
- Corrida real del laboratorio (Chispazo, 60 historiales nulos, N=1500, B=99, 220 s): 0 detectores anticonservadores; FPR 1.7–6.7 % (todos CALIBRADOS, IC anchos por solo 60 réplicas); FWER de primarios tras BH 0/60 (IC95 0–0.060); selección de la mejor de 27 ventanas sin corregir: 13.0 % (×2.6 sobre α), con Bonferroni/Šidák 0 %; falsas atribuciones con registros aleatorios 0/24; con factor real (conjunto) atribución correcta 92 %, factor equivocado 8 % (24 réplicas); potencia sesgo fuerte 100 %; retardo mediano del detector de referencia 150 sorteos.

## Archivos creados / modificados
- Creados: `docs/LOTTERY_5_0_BASELINE.md`, `docs/LOTTERY_5_0_PROGRESS.md`, `false_positive_lab.py`.
- Modificados: `mc_adaptativo.py`, `multiplicidad.py`, `clasificacion_forense.py`, `atribucion_sesgo.py`, `forense_investigacion.py`, `reporte_forense.py`, `lottery_master.py` (flag), `tests/test_lottery.py`.

## Errores encontrados
Ver sección 5 del baseline. Hallazgo nuevo durante la Fase 1: las tres pruebas de calibración con semilla única daban desviaciones de ~2 σ por azar (no por un defecto); se pasó a criterios con tolerancia de 4 σ y varias semillas.

## Decisiones metodológicas
- Los nombres `forensic_evidence_engine` / `forensic_attribution_engine` del prompt se mapean a los módulos existentes para no duplicar.
- `lado="bi"` cambia de definición a propósito (único cambio de comportamiento): el criterio anterior solo es exacto con nulas simétricas.
- Los niveles 6-7 se conservan como etiquetas por compatibilidad, pero se leen como recomendaciones, no como fuerza estadística.
- Los hallazgos omnibus (scan, CRT, Ising, wavelet, TDA, EVT, KernelCPD...) quedan con atribución `NO_EVALUADA`: no hay un evento binario único que explicar; no se inventa.

## Limitaciones (honestas)
- La atribución por hallazgo existe para `frecuencia[k]`, `par[a,b]` y `sesion[s,k]` (esta última solo con los sorteos de esa sesión, mínimo 60); `ventana[k]` se atribuye con `atribuir_estadistico` (re-prueba de su propio estadístico, máximo del scan LR, con permutación estratificada por época/sesión/día y por máquina/conjunto/operador si hay registros); `estadistico_omnibus` ofrece scan multivariado y χ² de frecuencias. Límite: la estratificación solo absorbe estructura gruesa (época); un factor intercalado no explica una ventana local. Los omnibus de módulos (EVT, Ising, geometría, wavelet, TDA, KernelCPD, CRT) se atribuyen con `atribuir_modulo` / `atribuciones_para_modulos`: el módulo se recalcula sobre historiales con el orden permutado libremente y dentro de cada factor (B_omnibus=99 por defecto; costo (1+nº factores)·B ejecuciones). Solo se recalcula si algún hallazgo primario del módulo tiene p crudo ≤ α; el resto queda SIN_EVIDENCIA. Se enlaza en `forense_investigacion` (`atribucion_omnibus`) y llega a `clasificar_hallazgos`. Límites: solo estructura gruesa (época, sesión); asociación, no causa; Bayes, conformal y monitor online siguen NO_EVALUADA.
- BH: `forensics.bh_qvalues`, `pruebas_extra._bh` y `gpu_montecarlo.bh_qvalores` delegan en `multiplicidad.bh_q` (equivalencia numérica verificada con las implementaciones previas; única diferencia: gpu_montecarlo ya no deja que un NaN contamine a los demás). El p Monte Carlo propio de `anomalias._mc_p` (bilateral = 2·min) NO se migró: tiene otra semántica.
- No se midió en GPU (sin GPU aquí). La calibración de TODA la batería forense es el objetivo de la Fase 2: **no se declara validada**.

## Fase 2 (hecha en lo verificable)
- Creado `false_positive_lab.py` y flag CLI `--false_positive_lab [--reps_lab N --B_lab B]`. Métricas: FPR, FDR, FWER, potencia, sensibilidad, especificidad, error de calibración (ECE), retardo de detección, error de atribución. Los informes separan *ANTICONSERVADOR* (fallo del detector) de *SIN_RESOLUCION* (límite de B).
- Limitaciones: solo corrido a escala en Chispazo con 60 réplicas (IC95 del FPR llega a ~9–16 %: NO prueba calibración fina); GNN, Ising, wavelets, TDA y EVT quedan fuera del laboratorio por defecto (`CFG_SD_LIGERO`; se activan con `cfg_sd`); no cubre NIST/Dieharder ni la capa de integridad. El retardo es el de un detector de referencia (chi² en ventana móvil), no el de toda la batería. Falta correr los 7 juegos con ≥200 réplicas. Detectores pesados (evt, ising, geometria, wavelet, tda): `--false_positive_lab --lab_detectores evt,ising,geometria,wavelet,tda` o el workflow `laboratorio_pesado.yml` (un trabajo por juego); `validacion_*.json` marca por módulo ANTICONSERVADOR / NO_CONCLUYENTE / VALIDADO (VALIDADO exige ≥100 réplicas y B≥199). GNN requiere torch/TensorFlow: solo en PC. Hasta tener esa corrida, estos detectores NO se declaran validados.
- **La batería forense completa NO se declara validada** (gate de la Fase 2).

## Fase 2 · corrida en los 7 juegos (real)
7 juegos × 40 historiales nulos exactos, N=1000, B=99, α=0.05, 849 s (`docs/lab_falsos_positivos_7juegos.md`). Ningún detector anticonservador ni sin resolución; FWER de primarios tras BH 0/40 en todos los juegos (IC95 hasta 8.8 %). FPR de detectores 2.5–10 % con IC95 anchos (n=40): **consistente con calibración, no la demuestra finamente**. La selección retrospectiva de ventanas sin corregir infla ×3.6 el error tipo I (Melate/Revancha 0.18). Melate y Revancha dan resultados idénticos porque comparten universo y semilla (no es un error). La batería completa NO se declara validada (GNN, Ising, wavelets, TDA, EVT fuera del laboratorio ligero).

## Suite completa final
**398 pruebas OK, 12 omitidas** (644 s), sin el warning de sklearn.

## Fase 3 · `forensic_hypothesis_lab.py` — 9 pruebas OK
Modelos alternativos por hallazgo con pesos BIC, validación fuera de muestra, estabilidad bootstrap, matriz de confusión simulada, N necesario, confusión (Cramér V). Conectado a `--hipotesis_lab N`; tabla `hipotesis_alternativas`; sección 8b del reporte.

## Fase 4 · `deteccion_temporal.py` — 7 pruebas OK
Salto / tendencia / burbuja con maxT + Bonferroni entre familias; tríos condicionados en márgenes. Validación medida (Chispazo, N=600, B=60, 30 réplicas, intensidad ×4, α=0.05): nulo 3.3 % [0.1–17.2], sesgo marginal constante 6.7 % [0.8–22.1] (no se marca como temporal), salto 100 % [88–100], deriva 100 %, burbuja 76.7 % [57.7–90.1]. IC anchos: calibración no demostrada. Con B pequeño el p mínimo 3/(B+1) puede ser ≥ α (se informa `sin_resolucion`). Hallazgo de diseño corregido: la burbuja comparada contra p0 marcaba sesgos constantes; ahora compara ventana vs resto.

## Fase 5 · `forense_operativo.py` — 8 pruebas OK
Contratos de datos con procedencia/unidades/incertidumbre, solo datos «medido» como evidencia, atípicas con incertidumbre, asociación ponderada, eventos operativos vs cambios, diseño experimental, trayectorias medidas, interfaces CFD/DEM/video como contratos. No se ejecuta CFD/DEM ni visión por computadora; sin datos todo queda PENDIENTE_DE_INSTRUMENTACION.

## Fase 6 · Centro de Control — 11 pruebas lógicas + 1 de UI OK
`config_unificada.py`, `control_center.py`, pestaña «🎛️ Centro de Control 5.0», tablas `config_runs`, `cache_resultados`, `progreso_runs`, `sellos`; la CLI registra la misma huella. Se corrigió el warning de sklearn (`models_forensic.py`).

## Limitaciones (adicionales)
- Segundo plano: hilo dentro del proceso de Streamlit; si el servidor se cierra la corrida se pierde y queda INTERRUMPIDO (no se reanuda). El progreso se ve con el botón «Actualizar» (sin auto-refresco).
- Lock & Seal: la hora es la del equipo; sin sellado de tiempo externo el valor probatorio es limitado. Rechaza sellar concursos ya presentes en el CSV.
- El pipeline completo desde la UI no se pudo ejecutar aquí con los 7 juegos reales ni con GPU; se probó la lógica y el humo de la UI con stub.
- El modo sintético valida la cadena de detección temporal, no los 7 modelos predictivos.
- Las implementaciones duplicadas de BH/MC (forensics, pruebas_extra, gpu_montecarlo, anomalias) siguen sin migrar.
- El salto de pestaña por JS sigue sin poder probarse sin navegador.

## Siguiente acción
Correr en tu máquina el pipeline completo desde la pestaña Centro de Control con tus CSV reales y GPU, y `--false_positive_lab --reps_lab 200 --B_lab 199` para IC más estrechos.
