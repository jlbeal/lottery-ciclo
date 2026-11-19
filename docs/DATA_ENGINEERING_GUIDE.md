# Guía de ingeniería de datos (6 capas)

| Capa | Carpeta | Contenido | Garantía |
|---|---|---|---|
| 1 | `Data/01_raw_inmutable/<juego>/` | copia del CSV (Parquet si hay pyarrow/fastparquet; si no, CSV.gz) + `*.manifest.json` con SHA-256 y fecha de descarga | nunca se sobrescribe; `verificar_raw` detecta cualquier alteración |
| 2 | `02_validated/` | solo filas que pasan el esquema | columnas, fechas parseables y monótonas, rango del juego, `concurso` único, números únicos por sorteo (sin reemplazo) |
| 3 | `03_derived/` | suma, rango, día de semana, código de sesión | determinista |
| 4 | `04_features/` | indicadores `y_k`, `ewma_k`, `gap_k` por número | **sin fuga**: el valor del sorteo *t* usa solo sorteos < *t* (probado cambiando el sorteo 150) |
| 5 | `05_predictions/` | probabilidades emitidas antes del sorteo (con `run_id`, modelo, ts) | separadas de los resultados |
| 6 | `06_observed_outcomes/` | resultados observados posteriores | evaluar sin tocar capas previas |

Linaje: `audit_db.registrar_experimento` guarda `hash_datos`, `version_reglas`, `semilla`, configuración JSON y métricas (`filas_entrada`, `filas_validas`, `n_errores`). Los experimentos fallidos también se registran.

## Uso
```powershell
python lottery_master.py --pipeline_datos --juegos Chispazo Tris
```
```python
import data_engineering as de
r = de.correr_pipeline("Data/Chispazo.csv", "Chispazo", base="Data", db="registros/auditoria_ejecuciones.db", semilla=20260101)
de.verificar_raw(r["manifiesto"])          # True mientras el raw no se haya tocado
ok, rep = de.validar(df, "Chispazo")       # rep["errores"] lista cada regla violada
```
Nota: con `pandera` y `pyarrow` instalados (ver `requirements-opcional.txt`) se usan automáticamente; esas rutas no se pudieron ejecutar en el entorno de desarrollo, los fallbacks sí están probados.
