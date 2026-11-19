# Arquitectura forense LOTTERY 4.0

Principio: **encadenar, no duplicar**. 4.0 añade 9 módulos y reutiliza el motor 3.0.

```
 config_forensic.yaml ─► config_forense.py (defaults ⊕ YAML ⊕ perfil, validación estricta)
                              │
 forense_investigacion.investigar(draws, juego, cfg)
   1 integridad_datos ── integridad / orden de extracción / reglas históricas (política rechazar|avisar|permitir)
   2 signal_discovery ── descubrimiento (scan, CRT, EVT, Bayes, Ising, TDA, wavelets, Fisher-Rao, KernelCPD)   [3.0, reutilizado]
   3 confirmación ────── réplica independiente (otra semilla, B = B_confirmacion) de lo que el piloto marcó
   4 atribucion_sesgo ── factores: sesión, época, día, máquina, conjunto, operador (con regla de confusión)
   5 forense_fisico ──── mediciones/ambiente/orden real (solo datos reales; si no, PENDIENTE_DE_INSTRUMENTACION)
   6 controles ───────── control negativo (FP) y potencia sembrada con el MISMO pipeline
   7 clasificacion_forense ─► 8 niveles ─► reporte_forense (13 secciones) ─► SQLite `forense_resultados`
 simulador_escenarios ─ 13 escenarios con verdad conocida (evaluación independiente del pipeline)
```

## Módulos nuevos
| Módulo | Responsabilidad |
|---|---|
| `config_forense.py` | 17 secciones, 5 perfiles, validación de tipos/rangos/claves desconocidas, `documentar()` |
| `mc_adaptativo.py` | p Monte Carlo con etapas independientes y IC de Clopper-Pearson |
| `integridad_datos.py` | hash SHA-256, evidencias, duplicados/huecos, orden, reglas históricas, cruce de fuentes |
| `atribucion_sesgo.py` | χ² de homogeneidad con permutación (marginal y condicional estratificada), confusión por V de Cramér/anidamiento, Holm |
| `forense_fisico.py` | asociación propiedad–frecuencia, ambiente–suma, PL/BT con orden real; interfaces CFD/DEM/visión/audio pendientes |
| `clasificacion_forense.py` | NORMAL … OPERATIONAL_INVESTIGATION_REQUIRED; `verificar_lenguaje` |
| `simulador_escenarios.py` | 13 escenarios + `medir` (tasas con IC) |
| `forense_investigacion.py` | orquestador con aislamiento de errores por paso |
| `reporte_forense.py` | informe Markdown (falla si contiene lenguaje de acusación) |

Cambios en existentes: `multiplicidad.py` (+Holm), `audit_db.py` (+3 tablas), `lottery_master.py` (+3 flags, +9 módulos en `CODIGO`),
`app_ui.py` (+pestaña), `tests/test_lottery.py`. `config.yaml` **no cambió** (compatibilidad total).

## Decisiones estadísticas y supuestos
* **Atribución por permutación.** Bajo el nulo los sorteos son intercambiables, así que permutar etiquetas de un factor es exacto.
  Para el efecto condicional se permuta *dentro* de cada estrato del otro factor. Supuesto: sorteos independientes.
* **Confusión.** Si V de Cramér ≥ `max_cramer_v_confusion` (o anidamiento total con V ≥ 0.8) el factor es `NO_IDENTIFICABLE`: no se
  atribuye. Es una limitación del diseño de datos, no del método.
* **Corrección.** Holm sobre factores; BH sobre estadísticos primarios (motor 3.0). Los no primarios son descriptivos.
* **Clasificación.** Un nivel solo sube si se cumple el anterior (p confirmado → ajustado → replicado en datos no usados → prospectivo).
* **Orden físico.** Solo se usa orden real aportado; el orden numérico publicado nunca se trata como orden de extracción.
