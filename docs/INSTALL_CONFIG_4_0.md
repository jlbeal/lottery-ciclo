# Instalación, configuración y ejecución de LOTTERY 4.0

## Instalación
Sin dependencias nuevas obligatorias: usa las de `requirements.txt` (numpy, pandas, scipy, PyYAML, streamlit...). Las librerías de
`requirements-opcional.txt` mejoran módulos 3.0 pero no son necesarias.

## Comandos
```powershell
.venv\Scripts\python lottery_master.py --forense_4_0                              # perfil del YAML (DISCOVERY por defecto)
.venv\Scripts\python lottery_master.py --forense_4_0 --perfil_forense CONFIRMATORY
.venv\Scripts\python lottery_master.py --forense_4_0 --config_forense mi_config.yaml
.venv\Scripts\python lottery_master.py --escenarios_4_0 --reps_escenarios 20      # potencia y FP en los 13 escenarios
.venv\Scripts\python -m unittest discover -s tests                                # toda la suite
streamlit run app_ui.py                                                           # pestaña «🕵️ Investigación Forense 4.0»
```
Salidas: `resultados/forense_4_0/<juego>_<run>.md|json`, tabla `forense_resultados` en SQLite, `escenarios_sinteticos.csv`.

## Configuración (`config_forensic.yaml`)
Todo parámetro se cambia en el YAML; claves desconocidas, tipos o rangos inválidos lanzan `ErrorConfig` con la lista de errores.
`perfil:` elige el perfil; `perfiles:` permite sobrescribir parámetros de un perfil concreto. La tabla completa (sección, parámetro,
defecto, descripción, justificación) se genera con `python -c "import config_forense as c; print(c.documentar())"`.

| Perfil | Qué cambia respecto a los defaults |
|---|---|
| DISCOVERY | B=300, sin confirmación adaptativa, 40 controles negativos, sin potencia ni físico |
| CONFIRMATORY | B=700, confirmación independiente, 80 controles, potencia activada |
| PHYSICAL_FORENSICS | forense físico y atribución activados; exige evidencia audiovisual |
| DEEP_RESEARCH | todo activado, 120 controles negativos, potencia con 30 réplicas, monitoreo online |
| CONTINUOUS_MONITORING | solo detectores ligeros y online; sin controles ni potencia |

## Registros reales (carpeta `registros_forense/`)
Crear plantillas vacías: botón en la UI o `python -c "import atribucion_sesgo as a; a.crear_plantillas()"`.
`maquinas.csv`, `conjuntos_bolas.csv`, `operadores.csv` (`juego,concurso_desde,concurso_hasta,valor,fuente,nota`),
`mediciones_bolas.csv`, `ambiente.csv`, `orden_fisico.csv`. **Solo datos reales**: sin ellos el análisis correspondiente se omite y se declara.
