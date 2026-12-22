# LOTTERY 5.0 — Cambios

Reversión: `lottery_4_1.zip` (línea base). Todos los cambios son retrocompatibles: `config.yaml` y `config_forensic.yaml` previos siguen funcionando.

## Fase 1 · Núcleo científico
`mc_adaptativo.py` (p bilateral exacto, secuencial Besag-Clifford, calibración empírica), `multiplicidad.py` (familias explícitas, dependencia, condiciones de validez), `clasificacion_forense.py` (nivel estadístico separado de la recomendación operativa, veredicto maestro), `atribucion_sesgo.py` (atribución por hallazgo).

## Fase 2 · `false_positive_lab.py`
FPR/FWER/FDR/potencia/especificidad/ECE/retardo con IC Clopper-Pearson. Distingue detector ANTICONSERVADOR de SIN_RESOLUCION (p mínimo ≥ α).

## Fase 3 · `forensic_hypothesis_lab.py`
Modelos alternativos por hallazgo (azar, sesgo individual, máquina, conjunto, reglas, procedimiento), pesos BIC, validación fuera de muestra, estabilidad bootstrap, matriz de confusión simulada, N necesario, confusión por Cramér V. Tabla `hipotesis_alternativas`.

## Fase 4 · `deteccion_temporal.py`
Detectores de salto (persistente), tendencia (gradual) y burbuja (transitoria, ventana vs resto), maxT sobre bolas + Bonferroni entre 3 familias; tríos condicionados en márgenes (curveball); `validar_deteccion` con escenarios de verdad conocida. Informa `sin_resolucion` cuando 3/(B+1) ≥ α.

## Fase 5 · `forense_operativo.py`
Contratos de datos con procedencia (medido/simulado/declarado), unidades e incertidumbre; atípicas con incertidumbre; asociación ponderada; eventos operativos vs cambios detectados; diseño experimental (n sorteos / n bolas); resumen de trayectorias medidas; contratos de interfaz para CFD/DEM/video (sin ejecutarlos).

## Fase 6 · Centro de Control
`config_unificada.py` (mapa de parámetros canónicos, conflictos, huella `config_hash`), `control_center.py` (config_runs, caché por SHA-256+config, segundo plano con progreso en SQLite, Lock & Seal ex-ante, Health Check, modo sintético), pestaña «🎛️ Centro de Control 5.0» en `app_ui.py`, tablas nuevas `config_runs`, `cache_resultados`, `progreso_runs`, `sellos`; la CLI registra la misma huella (método, semilla, config, SHA-256 de CSV, concurso de corte).

## Paralelismo multinúcleo (`--nucleos N`)
- Nuevo `paralelo.py` (ProcessPoolExecutor, contexto spawn, BLAS=1 hilo por proceso). Defecto 1 = comportamiento anterior.
- `--nucleos N` acelera `--deteccion_temporal` (réplicas nulas repartidas) y `--false_positive_lab` (un juego por proceso).
- Resultados idénticos con cualquier número de núcleos (semilla por réplica/juego); verificado serial vs spawn×2.
- `correr_todo.ps1 -Nucleos 5`. No aplica a GPU: estos pasos son NumPy/CPU.
- `--nucleos` ahora también reparte **un juego por proceso** en `--forense_tesis`, `--signal_discovery` y `--forense_4_0` (`paralelo_juegos.py`).
  Un fallo en un juego se informa y no detiene a los demás (el proceso termina con código 1 si hubo fallos). Dentro de cada proceso se evita
  abrir procesos propios (sklearn `n_jobs`, MCMC `cores`) para no sobresuscribir la CPU. Timeout SQLite 30→120 s por escrituras concurrentes.
- Verificado: CSV idénticos entre serie y paralelo (forense_tesis, signal_discovery).

## Revisión de la corrida completa (17-nov-2026)
- `nulo_fisico.p_extremo`: la GPD ya no extrapola cuando lo observado cae fuera del extremo finito de la cola (xi<0) ni con estadísticos discretos;
  antes producía p=1e-300 (artefacto) en NIST/Dieharder con B=200 (p empírico real ≈ 1/201). Esos eran los únicos "rechazos" BH del paso 5.
- `validacion_negativa`: escenario `8_cambio_reglas` en juegos posicionales (Gana-Gato, V=5) generaba valores fuera de rango (FALLO del paso 11).
- `info_teoria.te_entre_juegos`: devuelve [] si no hay calendario común (numeración de concursos distinta) en vez de lanzar ValueError.
- `paralelo_juegos.ordenar_por_carga`: en modo paralelo se lanzan primero los juegos con más sorteos (el paso 8 tardó 9.9 h porque Tris arrancó 3.6 h tarde).
- `latex_tesis`: IC95 y números largos en texto se redondean a 3 cifras; el método menciona las salvaguardas de la GPD. `forense_tesis`: ya no duplica el prefijo `TE_TE_`.
- `--economia` (CLI) ahora aplica `Data/pesos_popularidad.json` si existe (antes solo la UI lo hacía).

## Ciclo de predicciones selladas (`ciclo_sellado.py`)
- `--ciclo_sellado`: evalua sellos vencidos y sella, para cada juego AL DIA, un boleto por metodo (modelos del protocolo + control_uniforme determinista) para el siguiente concurso. Idempotente; el protocolo queda fijado por hash (`config_hash`).
- `--informe_sellos`: aciertos vs esperado (Hipergeometrica/Binomial), p Monte Carlo exacto sobre la suma, BH entre modelos, sorteos necesarios para detectar +10 %. Escribe `informe_sellos.csv/.md`.
- `ciclo_sellado.ps1` y `instalar_tarea_ciclo.ps1` (tarea diaria, por defecto 07:30). Lectura: "sin evidencia de ventaja" no prueba ausencia de ventaja; no es una prueba de fraude.
- Protocolo del ciclo sellado v2 (fijado 2026-11-19): Shrink_Frec#s0, Frec_EWM#s0, Markov#s0, Ridge#s0, Hawkes_Point#s0 + control_uniforme. Se quita Ensamble_LBFGS (--pronostico no lo produce). No modificar durante el periodo de evaluacion.
- `instalar_tarea_ciclo.ps1` usa Register-ScheduledTask con WakeToRun y StartWhenAvailable.
- GitHub Actions: `.github/workflows/ciclo_sellado.yml` (cron 13:00 UTC), `.gitignore` (excluye .venv, logs, modelos no de produccion), `requirements-ciclo.txt`. El estado (registros/, Data/, modelos_entrenados/produccion) se guarda con commit en cada corrida.
- Ciclo sellado, juegos con varias sesiones (Chispazo 2, Tris 5): con `sesiones_del_dia: true` se sellan TODOS los sorteos que faltan del dia (no solo el siguiente). Guarda de hora: no se sella un sorteo cuya hora (menos `margen_min`=30) ya paso, aunque aun no este en el CSV. El boleto de cada modelo es el de su pronostico del siguiente sorteo, repetido en los demas sorteos del dia; el control cambia por concurso. Hora local fija UTC-6 (`zona_utc`). Cambia el hash del protocolo.
- Correccion del informe: los sellos de modelo con boleto repetido en sesiones del dia llevan nota "ciclo_sellado; boleto del pronostico del concurso N" y el informe los descartaba (solo aceptaba nota == "ciclo_sellado"), de modo que modelos contaban menos sorteos que el control. Ahora se acepta el prefijo. Los sellos y evaluaciones en la base de datos estaban bien; solo el informe subcontaba. Prueba de regresion agregada.
- Informe del ciclo: columnas sorteos_+5%/+20%/+30% (ademas de +10%) y ventaja_max_compatible_% (cota superior 95 % de la ventaja relativa no descartada). Solo reporte: no cambia el protocolo ni los sellos.

## Auditoría de sorteos de billete (Superior, Mayor y Zodiaco)
- `listas_premios.py`: descarga (`bajar`), prueba de URL (`probar`), diseño de un PDF desconocido (`explorar`) y lectura (`leer`) de las listas oficiales de premios. Superior VERIFICADO con PDFs de 2016 a 2026 (primer/segundo premio por tamaño de letra y aproximaciones ±1 como verificación). Un archivo que no empieza con `%PDF-` se trata como inexistente (el servidor devuelve la página "Error | Lotería Nacional" con estado 200). Mayor (3 principales, 420 PDFs 3602-4036) y Zodiaco (número+signo; 432/437 leídos, 5 con orden de signos inesperado excluidos) VERIFICADOS con PDFs reales; el lector valida con las aproximaciones ±1 y con un resumen independiente por signo. Huecos: Superior 2635-2647 y 2905-2910, Mayor 3751-3765 (y mayor3876.pdf trae el sorteo 3976), Zodiaco 1477-1489. 'Zodiaco Especial' queda marcado en `variante`.
- `auditoria_loteria.py` (`--auditoria_loteria CSV [--loteria_nombre --loteria_espacio]`): chi-cuadrada de dígitos por posición con probabilidades exactas del espacio (Superior: 60,000 números, 00000-59999, no 100,000), terminaciones (MC), independencia (Spearman, autocorrelación lag-1 por permutación, Ljung-Box), pares repetidos (MC) y NIST SP 800-22 (reutiliza `nist_sp800_22.py`, p calibrado por Monte Carlo con bits justos) sobre el flujo de dígitos uniformes (<8 -> 3 bits). BH global (`multiplicidad.bh_q`). Escribe `resultados/auditoria_loteria/<Nombre>_auditoria.csv/.md`. Lectura: "evidencia de desviación respecto al mecanismo nulo bajo estas pruebas y este periodo" / "sin evidencia"; nunca fraude.
- Configuración opcional `auditoria_loteria: {B, B_nist, alpha, semilla}` (defaults en el código; config.yaml existente sigue funcionando). `requirements-opcional.txt`: pdfplumber.
- Pruebas: `TestAuditoriaLoteria` (10) y `TestListasPremios` (4), incluyendo detección de dígito sesgado, repetidos en exceso y dependencia serial sintéticos.
- `auditoria_loteria.py` generalizado: k premios (Superior 2, Mayor 3: grupo agrupado `ambos`/`todos`, pares y lag-1 por premio) y `auditar_zodiaco`/`informe_zodiaco` (4 cifras 0000-9999: dígitos, terminaciones, independencia/repetidos solo del principal, NIST, uniformidad de los 12 signos y misma-señal consecutiva; los 7 premios con número se agrupan para dígitos/terminaciones/NIST). `--auditoria_loteria` detecta el CSV del Zodiaco por la columna `signo`. Resultado (nov-2026): sin evidencia de desviación bajo estas pruebas y periodo en Superior (401 sorteos), Mayor (419) y Zodiaco (432, con y sin especiales).
- Ciclo sellado de billetes (`sellado_billete.py`; `--ciclo_billete`, `--informe_billete`; integrado en `ciclo_sellado.yml`): baja el PDF nuevo (el encabezado debe coincidir con el número pedido), evalúa sellos (verifica SHA-256 antes), y sella 10 números por método (control_uniforme, control_uniforme_b, frec_digitos, frio_digitos, repite_ultimo; Zodiaco además un signo) para el siguiente sorteo solo si por cadencia de fechas aún es ex-ante y la actualización no falló. Métricas: exacto, terminacion2, digitos (+ exacto_7 y signo en Zodiaco); p por Monte Carlo bajo el nulo, BH entre métodos, controles aparte. Historial en `Data/billete/`, sellos en tabla `sellos_billete` de la misma base. Protocolo en `ciclo_billete` (defaults en código).
- Pruebas nuevas: `TestAuditoriaMayorZodiaco` (3), `TestSelladoBillete` (11); `TestListasPremios` actualizado.
- Zodiaco: `leer_zodiaco` mide la fase de la rejilla de columnas de cada PDF (`_fase`, media circular de las x0 de los números de la lista) en vez de suponer una constante; los 5 PDFs que fallaban (1471, 1705, 1709, 1732, 1738, rejilla desplazada ~29 pt) ahora se leen. Regresión sobre los 437 PDFs: los 432 anteriores dan exactamente lo mismo. Zodiaco: 437 sorteos (huecos solo 1477-1489).
- Re-auditoría periódica de billetes: `--auditoria_billete` (cada 28 días o `--forzar_auditoria_billete`) corre `auditoria_loteria` sobre `Data/billete` y acumula p/q mínimas en `resultados/auditoria_billete/auditoria_billete_historial.csv`; paso añadido a `ciclo_sellado.yml`. `.gitignore`: se agregan `resultados/ciclo_billete/` y `resultados/auditoria_billete/` (sin eso `git add` fallaba en el workflow).
- BH unificado (ver LOTTERY_5_0_PROGRESS): `forensics`, `pruebas_extra`, `gpu_montecarlo` delegan en `multiplicidad.bh_q`; `TestBHUnificado`.
- Atribución de `sesion[s,k]` (`atribucion_sesgo.atribuir_sesion`): factores probados solo entre los sorteos de esa sesión (mín. 60), nunca el propio factor sesión.
- NO implementado (sin datos/instrumentación o sin validación posible aquí): CFD/DEM/visión, atribución de omnibus/ventana, validación de GNN/Ising/wavelets/TDA/EVT.


## Economía con pozo vigente, laboratorio pesado, atribución de ventanas y p Monte Carlo único
- `economia.bolsa_vigente`: prioridad `--bolsa` > `Data/pozos_vigentes.json` > última BOLSA>0 del CSV (es el pozo del último sorteo jugado, NO el anunciado del próximo) > config. `--economia` imprime la fuente. Paso `--economia` en `ciclo_sellado.yml`.
- `false_positive_lab.py`: `cfg_sd_con_detectores`, `resumen_validacion`, `combinar_validaciones`; flags `--lab_detectores`, `--juegos_lab`; workflow `laboratorio_pesado.yml` (matriz por juego + unión en `Data/validacion_detectores.json`). GNN fuera (dependencia).
- `atribucion_sesgo.py`: `atribuir_estadistico`, `estadistico_ventana`, `estadistico_omnibus`; `ventana[k]` ya no es NO_EVALUADA.
- `multiplicidad.p_mc(obs, nula, lado)` con `der|izq|bilateral`; `anomalias._mc_p` delega en él. Decisión del caso bilateral: p = min(1, 2·min(der, izq)). Cambio frente al código anterior: el bilateral de TDA ya no puede pasar de 1 (valores ≤1 idénticos); los demás p no cambian (prueba de equivalencia).
- Pruebas nuevas: `TestAtribucionEstadistico` (4), `TestPMonteCarloUnificado` (2) y las de laboratorio.

## Atribución de hallazgos omnibus de módulos
- `atribucion_sesgo.atribuir_modulo` y `atribuciones_para_modulos` (EVT, Ising, geometría, wavelet, TDA, KernelCPD, CRT) por re-prueba con permutación libre y estratificada por factor; `forense_investigacion` guarda `atribucion_omnibus` y lo pasa a `clasificar_hallazgos`.
- Validación de detectores pesados (corrida local, 100 reps, B=199, N=1500, 7 juegos): todos VALIDADO; `dwt_energia_fina` en Chispazo salió ANTICONSERVADOR con 100 reps (11/100) y CALIBRADO con 300 reps (17/300, IC95 0.033–0.089). Resultado en `Data/validacion_detectores.json`. GNN pendiente (requiere torch/TensorFlow).
- Pruebas nuevas: `TestAtribucionOmnibusModulos` (3).

## Calibración, automatización de pozos, higiene CI y reporte Telegram (dic-2026)
- `models_forensic.py`: `Ridge` ahora usa `RidgeCV(alphas=(2000.0, 10000.0, 50000.0, 200000.0, 1000000.0, 5000000.0))` (mantiene `.coef_` para `extraer_importancias` y reduce la penalización `delta_ll` en walk-forward ~18×–30×). Los 7 `Ridge.joblib` de producción fueron reentrenados.
- `produccion.py`: en `modo="auto"`, si falla la deserialización de un `.joblib` (ej. incompatibilidad de versión `scikit-learn`), reentrena automáticamente ese modelo y actualiza `registro.json` en vez de dejarlo en error.
- `descargar_sorteos.py`: `fecha_esperada()` ahora usa hora fija `UTC-6` en lugar de `datetime.datetime.now()` (evita desfases en `ubuntu-latest`).
- `.github/workflows/ciclo_sellado.yml`: activado `set -o pipefail`, eliminados `|| true`, agregado `--sin_auto_actualizar` en `--pronostico`/`--ciclo_sellado`, unificado `--ciclo_billete --informe_billete` y control `rc=0` / `exit $rc` para correr todos los pasos fallando al final si alguno falla.
- `.gitignore` e índice Git: excluidos y desindexados 94 archivos pesados/logs/parquets derivados (`Data/01..04/`, `registros/corridas/`, `registros/monitor/`, `loteria_pdfs/lectura/`, `ganadores_*.csv`, `*.zip`).
- `lottery_master.py`: agregadas banderas `--ventana N` (pruebas con ventanas cortas sin tocar `config.yaml`), `--actualizar_pozos` y `--reporte_telegram` (`--logs_ciclo`).
- `economia.py`: `ventas_estimadas_ganadores` (estima ventas reales desde `Data/ganadores_canonico.csv` como respaldo entre `pozos_vigentes.json` y el supuesto fijo), `estado_pozos_vigentes` (alerta >7 días) y `actualizar_pozos_vigentes` (actualiza `Melate-Retro`, `Gana-Gato` y `Chispazo` con ventas estimadas desde `loterianacional.gob.mx`; ejecutado automáticamente en `--economia` salvo `--sin_auto_actualizar`).
- `reporte_telegram.py`: reporte diario visual para Telegram (barras de progreso, estado de datos, actividad del día, muestra/potencia por juego y billetes, recordatorio GPU para los 7 juegos y estado de pozos). Integrado con `if: always()` en `ciclo_sellado.yml` (secrets `TELEGRAM_BOT_TOKEN` y `TELEGRAM_CHAT_ID`) y en `ciclo_sellado.ps1`.
- `audit_db.py`: `DB_DEFECTO` normalizado a `"registros/auditoria_ejecuciones.db"` para compatibilidad de `TestConfigYLatex` en Windows.
- Pruebas nuevas: `TestReporteTelegram` (3) y 2 pruebas en `TestBolsaVigente` (estado de pozos, ventas estimadas y parseo HTML de `loterianacional.gob.mx`). Documentación en `docs/MEJORAS_PREDICCION.md`.
