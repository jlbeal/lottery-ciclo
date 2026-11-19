# Auditoría técnica previa a LOTTERY 4.0

Alcance: proyecto tal como quedó tras LOTTERY 3.0 (299 pruebas, 12 omitidas). Método: lectura de módulos, ejecución de la suite y
contraste del prompt 4.0 contra lo que ya existía. **No se eliminó ninguna funcionalidad.**

## 1. Lo que ya existía (no se duplicó)

| Necesidad del prompt 4.0 | Ya cubierto por | Decisión |
|---|---|---|
| Nulo físico exacto | `nulo_fisico.py` (CPU/CUDA) | Reutilizado |
| Sesgo individual, pares, dinámica | `signal_discovery.py` (CRT, scan MaxT, 12 primarios con BH) | Reutilizado como motor de descubrimiento |
| Cambios de régimen | `regimenes.py`, `cambios_kernel.py` | Reutilizado vía Signal Discovery |
| Bayes jerárquico, EVT, TDA, wavelets, Fisher-Rao, Ising | módulos 3.0 | Reutilizado |
| Plackett-Luce / Bradley-Terry | `fisica_estadistica.py` | Reutilizado en `forense_fisico.prueba_orden_real` |
| Linaje y SQLite | `audit_db.py`, `data_engineering.py` | Ampliado con 3 tablas |
| Corrección múltiple | `multiplicidad.py` (BH, BY, Westfall-Young) | Se añadió **Holm** |

## 2. Brechas encontradas y qué se hizo

| # | Brecha (gravedad) | Resolución |
|---|---|---|
| 1 | No había control de integridad de archivos ni cadena de custodia (alta) | `integridad_datos.py`: SHA-256 con eventos NUEVO/SIN_CAMBIO/MODIFICADO, evidencias, tablas `integridad_archivos`, `evidencias` |
| 2 | Duplicados y huecos de concursos no se diagnosticaban explícitamente (media) | `diagnosticar_integridad` |
| 3 | Los CSV oficiales traen números **ordenados**; nada impedía usarlos como orden de extracción (alta) | `diagnosticar_orden`: si ≥99 % de filas están ordenadas, el orden físico se declara no disponible y se deshabilitan análisis dependientes |
| 4 | La mezcla de reglas históricas solo se avisaba en algunos módulos (alta) | `segmentar_por_reglas` con política `rechazar` por defecto; sin fechas inventadas (`verificada=False`) |
| 5 | Monte Carlo de precisión fija (media) | `mc_adaptativo.py`: piloto 999 → confirmación 19 999 → extremo 199 999 con réplicas independientes y IC de Clopper-Pearson |
| 6 | No existía atribución a factores (máquina, conjunto, operador, época...) (alta) | `atribucion_sesgo.py` con regla de confusión |
| 7 | No había clasificación escalonada de evidencia ni verificación de lenguaje (alta) | `clasificacion_forense.py` (8 niveles + verificador) |
| 8 | Sin forense físico ni registro de mediciones (media) | `forense_fisico.py` (solo datos reales) + plantillas CSV |
| 9 | Sin escenarios sintéticos con verdad conocida para medir potencia/FP del conjunto (alta) | `simulador_escenarios.py` (13 escenarios) |
| 10 | Configuración forense dispersa (baja) | `config_forense.py` + `config_forensic.yaml` (5 perfiles, 17 secciones, validación estricta) |

## 3. Hallazgo metodológico durante la implementación

El primer χ² de atribución comparaba cada nivel contra p₀. Con un sesgo global (igual en todos los niveles) el estadístico queda
inflado y un factor irrelevante puede parecer significativo. Se cambió a un χ² de **homogeneidad entre niveles** (frecuencia agrupada),
de modo que solo mide diferencias entre niveles. Verificación: la tasa de falsos positivos del factor `dia_semana` sobre datos con sesgo
global fue 3.7 % (300 réplicas, α = 0.05).

## 4. Riesgos y límites conocidos
* Las rutas con librerías opcionales (`ruptures`, `river`, `mapie`, `pymc`, `ripser`...) no se probaron en el entorno de desarrollo; se usan
  alternativas nativas.
* CFD, DEM, visión por computadora y audio **no están implementados**: solo existen como interfaces con estado `PENDIENTE_DE_INSTRUMENTACION`.
* Sin registros reales de máquina/conjunto/operador/mediciones, esos análisis no se ejecutan (y el informe lo dice).
