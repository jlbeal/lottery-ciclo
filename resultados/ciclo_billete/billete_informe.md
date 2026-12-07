# Ciclo sellado de billetes (Superior, Mayor, Zodiaco)

- Protocolo `24e0f36ff977`: métodos ['control_uniforme', 'control_uniforme_b', 'frec_digitos', 'frio_digitos', 'repite_ultimo'], 10 números por método y sorteo. Estados de sellos: {'EVALUADO': 30, 'SELLADO': 15}.
- Prueba: Monte Carlo exacto bajo el nulo (azar uniforme, sin reposición entre premios); BH entre métodos (los controles aparte).
- No concluir antes de ~100 sorteos por juego: con 10 números por sorteo el acierto exacto esperado es ~0.0002 por premio y sorteo en Mayor/Superior, así que las métricas parciales (terminación, dígitos) son las que tienen alguna potencia.

**Sin evidencia de ventaja sobre el azar bajo estas pruebas y este periodo.** No demuestra que no exista ventaja: con pocos sorteos la potencia es baja.

## Resultados

| juego    | metodo             | metrica      |   sorteos |   observado |   esperado_nulo |       p | control   |   q_BH |
|:---------|:-------------------|:-------------|----------:|------------:|----------------:|--------:|:----------|-------:|
| mayor    | control_uniforme   | exacto       |         2 |           0 |           0.001 | 1       | True      |        |
| mayor    | control_uniforme   | terminacion2 |         2 |           2 |           0.597 | 0.1207  | True      |        |
| mayor    | control_uniforme   | digitos      |         2 |          17 |          22.963 | 0.9688  | True      |        |
| mayor    | control_uniforme_b | exacto       |         2 |           0 |           0.001 | 1       | True      |        |
| mayor    | control_uniforme_b | terminacion2 |         2 |           0 |           0.589 | 1       | True      |        |
| mayor    | control_uniforme_b | digitos      |         2 |          30 |          22.878 | 0.02305 | True      |        |
| mayor    | frec_digitos       | exacto       |         2 |           0 |           0.001 | 1       | False     |      1 |
| mayor    | frec_digitos       | terminacion2 |         2 |           0 |           0.593 | 1       | False     |      1 |
| mayor    | frec_digitos       | digitos      |         2 |          25 |          22.822 | 0.3967  | False     |      1 |
| mayor    | frio_digitos       | exacto       |         2 |           0 |           0     | 1       | False     |      1 |
| mayor    | frio_digitos       | terminacion2 |         2 |           0 |           0     | 1       | False     |      1 |
| mayor    | frio_digitos       | digitos      |         2 |           0 |           0     | 1       | False     |      1 |
| mayor    | repite_ultimo      | exacto       |         2 |           0 |           0     | 1       | False     |      1 |
| mayor    | repite_ultimo      | terminacion2 |         2 |           1 |           0.176 | 0.1658  | False     |      1 |
| mayor    | repite_ultimo      | digitos      |         2 |           9 |           6.883 | 0.1751  | False     |      1 |
| superior | control_uniforme   | exacto       |         1 |           0 |           0     | 1       | True      |        |
| superior | control_uniforme   | terminacion2 |         1 |           0 |           0.202 | 1       | True      |        |
| superior | control_uniforme   | digitos      |         1 |           7 |           9.159 | 0.9008  | True      |        |
| superior | control_uniforme_b | exacto       |         1 |           0 |           0     | 1       | True      |        |
| superior | control_uniforme_b | terminacion2 |         1 |           1 |           0.201 | 0.1923  | True      |        |
| superior | control_uniforme_b | digitos      |         1 |          13 |           9.196 | 0.06485 | True      |        |
| superior | frec_digitos       | exacto       |         1 |           0 |           0     | 1       | False     |      1 |
| superior | frec_digitos       | terminacion2 |         1 |           0 |           0.213 | 1       | False     |      1 |
| superior | frec_digitos       | digitos      |         1 |           3 |           9.188 | 0.8858  | False     |      1 |
| superior | frio_digitos       | exacto       |         1 |           0 |           0     | 1       | False     |      1 |
| superior | frio_digitos       | terminacion2 |         1 |           0 |           0     | 1       | False     |      1 |
| superior | frio_digitos       | digitos      |         1 |           0 |           0     | 1       | False     |      1 |
| superior | repite_ultimo      | exacto       |         1 |           0 |           0     | 1       | False     |      1 |
| superior | repite_ultimo      | terminacion2 |         1 |           0 |           0.042 | 1       | False     |      1 |
| superior | repite_ultimo      | digitos      |         1 |           1 |           1.849 | 0.9275  | False     |      1 |
| zodiaco  | control_uniforme   | exacto       |         3 |           0 |           0.004 | 1       | True      |        |
| zodiaco  | control_uniforme   | terminacion2 |         3 |           1 |           0.295 | 0.2327  | True      |        |
| zodiaco  | control_uniforme   | digitos      |         3 |          19 |          12.036 | 0.03255 | True      |        |
| zodiaco  | control_uniforme   | exacto_7     |         3 |           0 |           0.021 | 1       | True      |        |
| zodiaco  | control_uniforme   | signo        |         3 |           0 |           0.252 | 1       | True      |        |
| zodiaco  | control_uniforme_b | exacto       |         3 |           0 |           0.003 | 1       | True      |        |
| zodiaco  | control_uniforme_b | terminacion2 |         3 |           1 |           0.301 | 0.2718  | True      |        |
| zodiaco  | control_uniforme_b | digitos      |         3 |          12 |          11.982 | 0.5412  | True      |        |
| zodiaco  | control_uniforme_b | exacto_7     |         3 |           0 |           0.019 | 1       | True      |        |
| zodiaco  | control_uniforme_b | signo        |         3 |           0 |           0.252 | 1       | True      |        |
| zodiaco  | frec_digitos       | exacto       |         3 |           0 |           0.003 | 1       | False     |      1 |
| zodiaco  | frec_digitos       | terminacion2 |         3 |           0 |           0.298 | 1       | False     |      1 |
| zodiaco  | frec_digitos       | digitos      |         3 |          11 |          11.905 | 0.5169  | False     |      1 |
| zodiaco  | frec_digitos       | exacto_7     |         3 |           0 |           0.021 | 1       | False     |      1 |
| zodiaco  | frec_digitos       | signo        |         3 |           0 |           0.25  | 1       | False     |      1 |
| zodiaco  | frio_digitos       | exacto       |         3 |           0 |           0.003 | 1       | False     |      1 |
| zodiaco  | frio_digitos       | terminacion2 |         3 |           0 |           0.297 | 1       | False     |      1 |
| zodiaco  | frio_digitos       | digitos      |         3 |          14 |          12.03  | 0.3838  | False     |      1 |
| zodiaco  | frio_digitos       | exacto_7     |         3 |           0 |           0.022 | 1       | False     |      1 |
| zodiaco  | frio_digitos       | signo        |         3 |           1 |           0.252 | 0.2315  | False     |      1 |
| zodiaco  | repite_ultimo      | exacto       |         3 |           0 |           0.002 | 1       | False     |      1 |
| zodiaco  | repite_ultimo      | terminacion2 |         3 |           0 |           0.208 | 1       | False     |      1 |
| zodiaco  | repite_ultimo      | digitos      |         3 |           7 |           8.386 | 0.7436  | False     |      1 |
| zodiaco  | repite_ultimo      | exacto_7     |         3 |           0 |           0.014 | 1       | False     |      1 |
| zodiaco  | repite_ultimo      | signo        |         3 |           0 |           0.249 | 1       | False     |      1 |
