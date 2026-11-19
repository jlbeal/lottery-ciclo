# LOTTERY 4.1 — Registro maestro CLI↔UI, Tablero Maestro y Centro de Control del navegador

## Causa del bug de «Resumen Ejecutivo» (diagnóstico desde el código)
1. La pestaña anclaba todo a **un solo `run_id`** (`RUN_ACTIVO` de la sesión o el último de `run_meta`/`payload`) y a `lm.estado_capas_combinado`
   para ese run. Lo que corriste por consola en otros runs (Signal Discovery, Forense 4.0, producción/`--pronostico`, `--evaluar`,
   coberturas) tiene **otro** `run_id` y por eso "no existía" para esa vista.
2. Varias rutas CLI **no marcaban capas ni escribían un registro común** (no había tabla única de «qué se corrió, cuándo y desde dónde»),
   y no se guardaba el **origen** (UI vs consola).
3. Los CSV actualizados no cambian el `run_id`; tampoco se comparaba el último concurso del CSV con el corte de entrenamiento.
*No se pudo inspeccionar tu base SQLite real; el diagnóstico sale de leer el código y de tus logs (`tiempos_modelos.csv` confirma 3 corridas completas).*

## Cambios
- `audit_db.py`: tabla maestra `ejecuciones` (run_id, ts, juego, paso, estado, origen, último concurso, detalle); `registrar_paso`,
  `origen_actual` (`LOTTERY_ORIGEN=UI` la fija la app; sin ella = «Consola CLI»); ganchos en `log_run`, `marcar_capa`, `log_db_update`;
  **`obtener_ultima_ejecucion_completa(db_path)`**: reconcilia `ejecuciones` + `run_layers`/`run_meta`/`capa4_modelos`/`capa5_boletos`/
  `hipotesis`/`forense_resultados`/`predictions`/`evaluations` + archivos (`resultados/`, `modelos_entrenados/registro.json`,
  `monitor/tiempos_modelos.csv`, CSV de `Data/`) y devuelve el último estado real por juego y paso (con run_id, hora, origen y fuente).
- `signal_discovery.py`, `forense_investigacion.py`, `produccion.py`, `lottery_master.py (--evaluar)`: registran su paso en el registro maestro.
- `acciones.py` (nuevo, sin Streamlit): `ejecutar_accion`, `ejecutar_pipeline` y las funciones que arman las tablas del Tablero.
- `app_ui.py`: encabezado «Última ejecución registrada» arriba de todas las pestañas; primera pestaña **📊 Tablero Maestro Summary (Por Juego y Por Paso)**
  (panel de acciones con progreso y log, tabla general de 7 juegos, detalle por juego/paso, hipótesis de Signal Discovery/forense);
  «📋 Resumen e Histórico» ahora usa el último estado real por juego (CLI o UI).
- `use_container_width=True/False` → `width="stretch"/"content"` en todo el código; `requirements.txt`: `streamlit>=1.50`.
- Tests: `TestRegistroMaestroYTablero` (9 pruebas).

## Límites (honestos)
- Streamlit no permite cambiar de pestaña por código: el botón «🔍 Ver detalle» fija el juego en el selector de destino y simula el clic con un
  pequeño script; si el navegador lo bloquea, el aviso azul de arriba indica a qué pestaña ir. **Esto no se puede probar sin navegador real.**
- El encabezado queda arriba de las pestañas (visible al entrar), no «pegado» al hacer scroll.
- «DESCARTADA / sin candidatos» en la tabla de hipótesis se deduce de que el módulo corrió sin candidatos persistidos.
- Las corridas anteriores al registro maestro aparecen con origen «Histórico (anterior al registro maestro)»: no se puede saber si vinieron de UI o CLI.
