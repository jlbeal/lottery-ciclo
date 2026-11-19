# Módulo GPU y análisis avanzado (PyTorch + CUDA, Windows nativo)

## Instalación (PowerShell, con el `.venv` activo)

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install plotly
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python lottery_master.py --info_gpu
```

Sin PyTorch todo sigue funcionando: los módulos caen automáticamente a NumPy en CPU (`dispositivo: numpy`).

## Validación

```powershell
python -m unittest discover -s tests -v          # 181 pruebas; las 8 de PyTorch/CUDA corren solo si torch está instalado
python -m unittest tests.test_lottery.TestTorchRutas -v   # solo las rutas torch/CUDA
```

## Uso

```powershell
streamlit run app_ui.py                                          # pestañas nuevas: Auditoría Profunda y Wheeling
python lottery_master.py --juegos Melate --profundo --gpu cuda   # VAE+PatchTST + Monte Carlo masivo
python lottery_master.py --features_avanzadas --modelos todos    # Torch_MLP con bloque de rasgos avanzados
python lottery_master.py --reentrenar                            # incluye Torch_MLP/Torch_GRU si hay torch
```

## Qué hay (y qué NO promete)

| Módulo | Contenido | Límite honesto |
|---|---|---|
| `gpu_utils.py` | Gestor CUDA/CPU/NumPy, float16 con autocast, VRAM, lotes | Con datasets pequeños (≈1500 filas) la GPU no acelera los modelos del zoo |
| `features_avanzadas.py` | EWMA multiescala, gaps, rachas, KL/Wasserstein/entropía, CUSUM | Sin fuga (probado); son rasgos, no predicen por sí solos |
| `gpu_montecarlo.py` | 10⁶–10⁷ sorteos por pasada, p-valores MC exactos, posterior Dirichlet-Multinomial jerárquico | El posterior multinomial es aproximado (sorteo sin reemplazo) |
| `deep_audit.py` | VAE + PatchTST entrenado solo con sorteos nulos; BH, placebo, MDE | No supera al χ²; se reporta su potencia junto a la del χ² |
| `wheeling.py` | Recocido simulado vectorizado en VRAM, popularidad, validación en escenarios frescos | No eleva el valor esperado ni la probabilidad de ganar |

Con sorteos justos ningún conjunto de boletos mejora el valor esperado: el wheeling solo reparte la cobertura
entre niveles de premio y la penalización de popularidad solo reduce el reparto esperado de un premio compartido.

## Ganadores y coganadores (anti-selección con datos reales)

```powershell
python lottery_master.py --ganadores                  # actualiza Data/ganadores_canonico.csv y corre las pruebas
python lottery_master.py --ganadores --aplicar_pesos  # además guarda Data/pesos_popularidad.json
```

Lee todos los `*ganadores*.csv` (formato largo o ancho) de `Data/`, `.` y `..`, reasigna por fecha los concursos con
numeración errónea, descarta filas sin sorteo y reporta qué sorteos de resultados aún no tienen ganadores. Pruebas:
A) razón ganadores observados/esperados (cuasi-Poisson), B) Poisson con offset y errores robustos que calibra los pesos de
popularidad, D) ¿los sorteos son menos populares que el azar? Pestaña de la UI: "Ganadores y Coganadores".
Límites: los boletos vendidos se estiman con las categorías bajas (atenúa coeficientes); los rasgos de estructura
(consecutivos, dispersión) no son identificables con estas categorías; Retro cat. 6-7 no se modelan.

## Rachas, épocas, calibración y modelos nuevos (`pruebas_extra.py`, `crf_lineal.py`)

Se ejecutan solos dentro de `python lottery_master.py` (config `pruebas_extra`) y en la pestaña "Rachas, Épocas y Calibración".

| Qué | Para qué | Salida |
|---|---|---|
| Rachas de Wald-Wolfowitz | ¿dependencia serial en alguna esfera/posición o en la suma del sorteo? BH sobre todas las series | `{juego}_rachas_ww.csv` |
| Rango observado | valores que entran tarde o se retiran (cambio de reglas): probabilidad exacta de la ausencia, Bonferroni | `{juego}_rango_observado.csv` |
| Cortes por época | mejor corte de la tabla 2xK de frecuencias, p-valor Monte Carlo del supremo (ya corrige por probar todos los cortes), búsqueda binaria segmentada | `{juego}_cortes_epoca.csv` |
| Bootstrap por bloques | IC95 de delta_ll del mejor modelo que respeta la dependencia serial | en el resumen |
| Confiabilidad + ECE, lift por deciles | calibración (Silver/Kuhn) y curva de ganancia con IC por permutación (Siegel) | `{juego}_calibracion.csv`, `{juego}_lift_deciles.csv` |
| Regla de 1 error estándar, filtros nzv/correlación, "búsqueda vasta" | ISLR / Kuhn / Siegel (funciones disponibles; el filtro debe usarse dentro de cada remuestreo) | API |

Modelos nuevos en el zoo: `ElasticNet` (ISLR/glmnet), `Torch_LSTM` y `Torch_LSTMCRF` (LSTM + CRF de cadena lineal con
pérdida exacta -log p(y) y marginales por forward-backward; `Torch_LSTM` es la ablación sin CRF). La matemática del CRF
se verifica contra enumeración exhaustiva con NumPy; las clases torch requieren `torch` y se prueban en tu equipo.

## Caja negra: por qué terminó (o murió) una corrida (`black_box.py`)

Se activa sola en cada corrida (config `caja_negra`) y deja en `monitor/<run_id>/` (junto a la base de datos):
`eventos.log` (causa de fin y etapas, con fsync), `recursos.csv` (CPU, RAM, swap, proceso, GPU, VRAM, temperatura, potencia,
limitación, disco, etapa, avance cada 30 s), `estado.json`, `fatal.txt` (fallas nativas) y `autopsia.txt`.

Distingue: terminó bien · Ctrl+C · SIGTERM/Ctrl+Break · ventana de consola cerrada, cierre de sesión o apagado (Windows) ·
excepción (con traza) · RAM agotada · VRAM agotada · **Streamlit detuvo el script** (recarga, widget tocado, pestaña cerrada o
sesión perdida) · pausas largas (suspensión o proceso congelado). También apaga el "Modo de edición rápida" de la consola de
Windows (un clic en la ventana pausa el proceso). Avisa en el log si RAM ≥ 92 %, VRAM ≥ 95 %, GPU ≥ 83 °C, GPU limitada o disco bajo.

Si la corrida muere sin avisar (Administrador de tareas, apagón, pantalla azul), la siguiente hace la **autopsia**: último latido
y eventos del registro de Windows (suspensión, reinicio inesperado, reinicio del driver de la GPU, memoria agotada, fallas de
python.exe). También: `python lottery_master.py --autopsia` y el panel "Caja negra" de la primera pestaña de la interfaz.
Límite: no existe temperatura de CPU en Windows sin LibreHardwareMonitor/HWiNFO; se registra la de la GPU.

### Corridas largas: ejecútalas fuera del navegador
«Ejecutar auditoría» corre dentro de la pestaña de Streamlit: si la pestaña se recarga, se cierra o el navegador la duerme, Streamlit
detiene el script (la caja negra lo registra como «Streamlit detuvo el script»). Para corridas largas usa el botón
**«Ejecutar en segundo plano»** (proceso aparte, log en `corridas/corrida_<id>.log`) o PowerShell:
`python -u lottery_master.py 2>&1 | Tee-Object corrida.log`. Instala `psutil` (`pip install psutil`) para registrar CPU/RAM.


## Registro por modelo y correr un solo modelo

- `monitor/<corrida>/eventos.log` ahora trae una línea `[MODELO] ... INICIO` y otra `... FIN ok 83.2s delta_ll=-0.0123`
  por cada modelo (ya no una línea por cada %). El avance fino sigue en `estado.json` y en la barra.
- `monitor/tiempos_modelos.csv`: historial acumulado (fecha, corrida, juego, modelo, seg, estado) para estimar duraciones.
- `<juego>_tiempos_modelos.csv` en la carpeta de resultados: segundos por modelo de esa corrida.
- Un solo modelo (o varios): `python lottery_master.py --modelo Torch_LSTM` / `--modelo ElasticNet Markov`
  (`--modelo ?` lista los nombres). En la interfaz: Conjunto "Personalizado" y elegir solo uno en "Modelos a ejecutar".
  Uniforme se agrega siempre como referencia.


## Pronóstico diario con modelos guardados (reentrena solo cuando toca)

- Auditoría (backtest) = reentrena siempre, por diseño. Producción = un modelo guardado por (juego, modelo) en
  `modelos_entrenados/produccion/<juego>/` con `registro.json` (en qué sorteo N se entrenó cada uno).
- Un modelo se reentrena solo si: nunca se entrenó, cambió la configuración que afecta a los rasgos (ventana, rasgos
  avanzados) o ya salieron `periodo` sorteos nuevos. Si no, se carga y solo predice N+1 (queda registrado con
  gate=PRODUCCION para el Meta-Evaluador).
- Periodo por defecto = `modelos.refit_cada` (100), la misma cadencia con que se validó en el backtest. Se cambia en
  `config.yaml -> produccion` (`periodo_sorteos`, `por_juego`, `por_modelo`). Ritmo real: Tris ~35 sorteos/semana (100 ≈ 3
  días), Chispazo ~14 (≈ 1 semana), Melate/Revancha/Revanchita/Gana-Gato ~3, Retro ~2 (≈ 8 meses).
- Consola: `python lottery_master.py --pronostico --juegos Tris Chispazo` · `--plan` (solo muestra qué toca) ·
  `--solo_cargar` (nunca entrena) · `--forzar_entrenamiento`. Respeta `--modelo` / `--modelos`.
- Interfaz: pestaña «Pronóstico Diario». Si nada toca y pulsas «Entrenar / pronosticar», sale una ventana que pregunta si
  quieres reentrenar de todos modos; si no, solo pronostica con lo guardado.
- El Ensamble_LBFGS no se produce aquí (sus pesos salen del backtest).

## 2.0-thesis · Entrega 1 (Capas 1-2): nulo físico exacto + batería forense

Comando: `python lottery_master.py --forense_tesis --juegos Chispazo` → `resultados/forense_tesis/<juego>_bateria.csv` (+ un CSV por familia).

- **Capa 1** (`nulo_fisico.py`): simulador exacto del mecanismo nulo (mismo N y codificación que los datos; GPU vía torch si hay CUDA, si no numpy). Colas extremas con GPD (POT) y bondad de ajuste Cramér-von Mises por bootstrap paramétrico.
- **Capa 2**: `nist_sp800_22.py` (13 pruebas, 24 p-valores; p_final = máx(analítico, calibrado contra el nulo)), `dieharder_py.py` (15 análogos *escalados* en Python puro, no el binario original), `info_teoria.py` (Shannon/Rényi/permutacional, MI, TE), `fisica_estadistica.py` (ley de potencia/avalanchas, pares y tríos, energy distance, Bradley-Terry/Plackett-Luce), `regimenes.py` (GARCH, Markov-Switching, HSMM, CUSUM/PELT/BCPD con confirmación en 2 etapas), `multiplicidad.py` (BH, BY, Westfall-Young, FDR jerárquico, clasificación por R/m).
- Decisión: BH/BY sobre toda la batería; R=0 compatible con azar; R/m <5% débil; 5-15% moderada; >15% fuerte. Es *evidencia de desviación respecto al mecanismo nulo bajo estas pruebas y periodos*, no una afirmación de fraude.
- Limitaciones honestas: NIST/Dieharder tienen poca potencia con N de miles de sorteos; Plackett-Luce/Bradley-Terry requieren el orden de extracción (los CSV solo traen números ordenados), por eso solo se validan con datos simulados; HSMM p-valor es opcional y costoso; torch/CUDA y Windows no se probaron en el entorno de desarrollo.

## 2.0-thesis · Entrega 2 (Capas 3-4 + validación negativa)

Comandos: `python lottery_master.py --capa4`, `--validacion_negativa`, `--curvas_potencia` (resultados en `resultados/capa4/` y `resultados/validacion_negativa/`). La Capa 3 entra sola en `--forense_tesis` (familia `C3_*`, activable en `capa3.activar`).

- **Capa 3 (`anomalias.py`)**: IsolationForest con p-valores conformes calibrados con sorteos justos simulados; e-procesos por bola (mezcla Beta, desigualdad de Ville) con e-BH; red de co-ocurrencia (autovalor máximo y modularidad espectral, p por MC); TDA **solo H0** (MST) — H1 no se calcula porque no hay ripser/gudhi.
- **Capa 4 (`modelos_conjunto.py`)**: Uniforme, EWMA y DeepSets (NumPy, arranca exactamente en el nulo); SetTransformer **solo con PyTorch y sin probar** en el entorno de desarrollo. Walk-forward anidado, ganancia de información, Reality Check de White, SPA de Hansen (bootstrap estacionario), prueba binomial de estabilidad entre bloques (aproximada) y ensamble jerárquico BMA + Hedge con pesos en línea.
- **Validación negativa (`validacion_negativa.py`)**: 8 escenarios (justo, sesgo, deriva, repetición, etiquetas permutadas, placebo temporal, integridad, cambio de reglas) y curvas de potencia. Usa una batería rápida de 4 pruebas con Bonferroni; su tasa de falsos positivos medida con 150 réplicas fue 4-5 % (Chispazo, Tris, Melate).
- Claves nuevas de config: `capa3`, `ensemble`, `metricas`, `validacion` (también en `config.yaml`).
- Pruebas: 257 (10 omitidas) tras persistencia/desempate/UX (10 omitidas: sin torch/Streamlit real). **Nota**: en el disco compartido de este entorno la suite completa dio 3 errores espurios (`os.getcwd()` invalidado tras `test_cli_lista_modelos`); en disco local pasa 100 %. No pude confirmar la causa exacta, así que córrela en tu máquina.

## 2.0-thesis · Entrega 3 (Capa 5 + integración + LaTeX)

- **Capa 5 (`economia.py`)**: EV por boleto con reparto parimutuel esperado E[1/(1+X)], bolsa de equilibrio, curva EV vs bolsa, barrido de sensibilidad (beta del modelo de popularidad y boletos de los demás) y la **cota teórica** de lo que cualquier elección de boleto puede mejorar el jackpot esperado. Elegir un boleto poco popular **no** sube la probabilidad de ganar. Juegos de premios fijos (Tris, Gana-Gato) lo declaran en vez de inventar un efecto. Si los boletos supuestos de los demás exceden el espacio de combinaciones, devuelve una ADVERTENCIA (el resultado sería un artefacto del supuesto). `python lottery_master.py --economia --juegos Melate --bolsa 80000000 --otros_boletos 3000000`.
- **LaTeX 2.0 (`latex_tesis.py`)**: `python lottery_master.py --latex_2_0` lee los CSV de `resultados/` de todas las capas y escribe `tesis_output/main_2_0.tex` (método y regla de decisión, tablas, figuras de potencia).
- **Interfaz**: cuatro pestañas nuevas: Forense 2.0 (Capas 1-3), Modelos de Conjunto (Capa 4), Validación Negativa y Potencia, Económica (Capa 5, con botón de exportación LaTeX 2.0).
- Config nueva: `economia` (`bolsa`, `otros_boletos` —AJUSTAR a ventas reales—, `beta`, `impuesto`, `n_boletos`).

## Persistencia, desempate y navegación (UX)

- **Última auditoría guardada**: cada `correr_auditoria` (interfaz, CLI y segundo plano) guarda el payload completo en `resultados/<run_id>/payload.pkl` (escritura atómica) y lo registra en la tabla `payloads` de SQLite (`persistir_payload`, activo por defecto). Lo no serializable se omite clave por clave y queda en `omitidos`. «Resultados y Volantes» y «Predicciones posibles» cargan solos la última auditoría si la sesión está vacía, con el banner de aviso (`run_id` y fecha); tras una corrida nueva, badge verde. Nota: es un archivo pickle propio del sistema; no cargues payloads de origen desconocido.
- **Desempate CSPRNG**: `gs.boleto_desde_scores(sp, P, desempate="csprng")` rompe empates (tolerancia 1e-9) por muestreo sin reemplazo con `secrets.SystemRandom`; los pronósticos registrados (N+1, producción) lo usan. El backtest sigue determinista. `gs.muestrear_boleto` muestrea bajo la distribución del modelo.
- **Predicciones posibles**: botón «🎲 Generar nueva combinación» y filtro «Anti-Crowding» (`economia.indice_anticrowding`, `generar_anticrowding`) con Índice 0-100 y los patrones detectados. El patrón de fila/columna del volante usa una rejilla de 7 columnas (SUPUESTO; `economia.ancho_rejilla`). Si existe `Data/pesos_popularidad.json` (calibrado con ganadores.py) se aplica al índice.
- **Navegación**: 6 secciones con sub-pestañas y bloque «Estado global» en la barra lateral (run_id, origen, último sorteo por juego y Honesty Gate).

## Trazabilidad total, coberturas globales, Gana-Gato y verificación post-sorteo (Entrega 4)

**SQLite (`registros/auditoria_ejecuciones.db`)** — tablas nuevas con `CREATE TABLE IF NOT EXISTS` (una base existente se
migra sola al abrirla; no se borra nada):
- `run_meta`: por `run_id` y juego: concurso objetivo, `concurso_corte_train`, `csv_sha256`, método principal, semilla,
  dispositivo, precisión, características avanzadas y la `config_json` efectiva completa.
- `run_layers`: estado (`COMPLETA`/`PENDIENTE`) de las 5 capas por juego y corrida.
- `capa4_modelos`: por modelo y ensamble: familia, hiperparámetros/semilla, combinación, vector de probabilidades,
  LogLoss, Delta_LL, Information_Gain (= Delta_LL/ln 2, bits), Brier, p_SPA, p_WRC, estabilidad binomial y Honesty Gate.
  p_SPA y p_WRC son contrastes CONJUNTOS de la familia de modelos (mismo valor en cada fila del juego).
- `capa5_boletos`: cada boleto de cobertura con presupuesto, índice anti-crowding y EV.

**Correspondencia capa ↔ auditoría** (`lottery_master.capas_desde_resultado`): Capa 1 = forense calibrado contra el nulo;
Capa 2 = pruebas extra; Capa 3 = outliers/econometría/profunda; Capa 4 = backtest con Honesty Gate; Capa 5 = coberturas
guardadas (no la produce la auditoría). Las corridas anteriores a esta entrega no tienen marcas: la UI las deriva del payload.

**Coberturas de todos los juegos** (`wheeling.correr_todas`, botón 🚀 en la pestaña 6): subconjunto = wheeling por recocido;
Tris y Gana-Gato (posicionales) NO tienen wheeling: se generan boletos distintos por CSPRNG + anti-crowding. Con la Honesty
Gate CERRADA se usa distribución uniforme. El EV solo se calcula con la bolsa de `economia.bolsa`/`economia.bolsas[juego]`;
para Chispazo queda vacío si no configuras su bolsa (no está verificada). Ningún boleto cambia su probabilidad de ganar.

**Gana-Gato** (`games_spec.formatear_cuadrantes_ganagato`): la posición i (1..8) del boleto es la casilla i del tablero 3×3 sin
el centro (comodín ★). Si la numeración oficial difiere, ajusta solo `CUADRANTES_GANAGATO` / `POS_REJILLA_GANAGATO`.

**Verificación post-sorteo** (`verificacion.py`): cruza predicciones y boletos guardados contra el CSV cuando el concurso ya
ocurrió; da aciertos, cercanía y `p_azar` (probabilidad de acertar tanto o más por azar). Un acierto aislado no es evidencia.

**Reproducir** (`lottery_master.reproducir_modelos`): re-ejecuta modelos con la config/semilla/dispositivo/precisión guardados,
sobre el corte histórico (verifica determinismo, solo garantizado en el mismo dispositivo/precisión) o sobre los datos actuales.

Pestaña nueva: **📋 Resumen e Histórico** (matriz de completitud, comparativa de modelos, Refresh + histórico, reproducir).


## Entrega 5 · LOTTERY 3.0 (Signal Discovery)
Documentación completa en `docs/` (AUDIT_REPORT, LOTTERY_3_ARCHITECTURE, IMPLEMENTATION_REPORT, SCIENTIFIC_VALIDATION_REPORT, MODEL_BENCHMARKS, DATA_ENGINEERING_GUIDE, EXPERIMENTS_GUIDE, CHANGELOG_3.0).
```powershell
python lottery_master.py --signal_discovery --juegos Chispazo           # 5 preguntas, B=300
python lottery_master.py --signal_discovery --modo_tesis                # B=700
python lottery_master.py --pipeline_datos                               # data lake de 6 capas + linaje
python benchmark_3_0.py                                                 # tiempos, calibración y potencia medidos
python -m unittest discover -s tests -p "test_lottery.py"               # 299 pruebas
```
UI: pestaña **🔬 Signal Discovery 3.0**. Opcionales en `requirements-opcional.txt` (sin ellos todo corre con fallbacks nativos; las rutas torch/PyMC/ruptures/river/mapie/ripser/pandera/pyarrow no se pudieron probar en el entorno de desarrollo).
