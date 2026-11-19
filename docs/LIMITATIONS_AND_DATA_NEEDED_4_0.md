# Limitaciones y datos necesarios (LOTTERY 4.0)

## No implementado (interfaces con estado PENDIENTE_DE_INSTRUMENTACION)
| Módulo | Qué falta |
|---|---|
| CFD / aerodinámica | geometría de la tómbola, flujo de aire medido, solver CFD externo |
| DEM / colisiones | masa, diámetro y restitución por bola; solver DEM externo |
| Visión por computadora, audio | video/audio originales con cadena de custodia |
| Rebote de bolas | mediciones de rebote por bola y superficie |

## Datos que el usuario debe aportar (reales; nunca se inventan)
`maquinas.csv`, `conjuntos_bolas.csv`, `operadores.csv`, `mediciones_bolas.csv`, `ambiente.csv`, `orden_fisico.csv` en `registros_forense/`
(plantillas con `crear_plantillas`). Sin ellos: no se atribuye a esos factores ni se analizan mediciones, y el informe lo declara.

## Límites del método
* Los CSV oficiales traen los números ordenados: Plackett-Luce/Bradley-Terry **no** pueden evaluarse sin el orden físico real.
* La atribución exige que los factores varíen de forma independiente; si coinciden (p. ej. una máquina usada solo en una época) el resultado es NO_IDENTIFICABLE.
* Supuesto de independencia entre sorteos en las pruebas de permutación.
* Con B bajo, el menor p posible es 1/(B+1): puede impedir declarar significancia tras corrección múltiple (el informe avisa).
* Resultados retrospectivos; no son capacidad predictiva. NIST/Die-Harder no certifican una lotería física.
* Rutas con librerías opcionales (`ruptures`, `river`, `mapie`, `pymc`, `ripser`, `pandera`...) no se probaron en el entorno de desarrollo (se usan alternativas nativas).
* El sesgo sembrado de bola se define solo para juegos de tipo subset (el escenario posicional usa otro mecanismo).
