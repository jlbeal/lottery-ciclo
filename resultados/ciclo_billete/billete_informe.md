# Ciclo sellado de billetes (Superior, Mayor, Zodiaco)

- Protocolo `24e0f36ff977`: métodos ['control_uniforme', 'control_uniforme_b', 'frec_digitos', 'frio_digitos', 'repite_ultimo'], 10 números por método y sorteo. Estados de sellos: {'EVALUADO': 45, 'SELLADO': 15}.
- Prueba: Monte Carlo exacto bajo el nulo (azar uniforme, sin reposición entre premios); BH entre métodos (los controles aparte).
- No concluir antes de ~100 sorteos por juego: con 10 números por sorteo el acierto exacto esperado es ~0.0002 por premio y sorteo en Mayor/Superior, así que las métricas parciales (terminación, dígitos) son las que tienen alguna potencia.

**Sin evidencia de ventaja sobre el azar bajo estas pruebas y este periodo.** No demuestra que no exista ventaja: con pocos sorteos la potencia es baja.

## Resultados

| juego    | metodo             | metrica      |   sorteos |   observado |   esperado_nulo |       p | control   |   q_BH |
|:---------|:-------------------|:-------------|----------:|------------:|----------------:|--------:|:----------|-------:|
| mayor    | control_uniforme   | exacto       |         4 |           0 |           0.002 | 1       | True      |        |
| mayor    | control_uniforme   | terminacion2 |         4 |           3 |           1.199 | 0.1231  | True      |        |
| mayor    | control_uniforme   | digitos      |         4 |          38 |          45.943 | 0.9651  | True      |        |
| mayor    | control_uniforme_b | exacto       |         4 |           0 |           0.001 | 1       | True      |        |
| mayor    | control_uniforme_b | terminacion2 |         4 |           1 |           1.175 | 0.714   | True      |        |
| mayor    | control_uniforme_b | digitos      |         4 |          60 |          45.871 | 0.00135 | True      |        |
| mayor    | frec_digitos       | exacto       |         4 |           0 |           0.002 | 1       | False     |  1     |
| mayor    | frec_digitos       | terminacion2 |         4 |           6 |           1.172 | 0.0319  | False     |  0.709 |
| mayor    | frec_digitos       | digitos      |         4 |          67 |          46.067 | 0.04295 | False     |  0.709 |
| mayor    | frio_digitos       | exacto       |         4 |           0 |           0     | 1       | False     |  1     |
| mayor    | frio_digitos       | terminacion2 |         4 |           0 |           0     | 1       | False     |  1     |
| mayor    | frio_digitos       | digitos      |         4 |           0 |           0     | 1       | False     |  1     |
| mayor    | repite_ultimo      | exacto       |         4 |           0 |           0.001 | 1       | False     |  1     |
| mayor    | repite_ultimo      | terminacion2 |         4 |           1 |           0.354 | 0.3029  | False     |  1     |
| mayor    | repite_ultimo      | digitos      |         4 |          15 |          13.76  | 0.3766  | False     |  1     |
| superior | control_uniforme   | exacto       |         2 |           0 |           0.001 | 1       | True      |        |
| superior | control_uniforme   | terminacion2 |         2 |           0 |           0.394 | 1       | True      |        |
| superior | control_uniforme   | digitos      |         2 |          18 |          18.35  | 0.596   | True      |        |
| superior | control_uniforme_b | exacto       |         2 |           0 |           0     | 1       | True      |        |
| superior | control_uniforme_b | terminacion2 |         2 |           1 |           0.396 | 0.33    | True      |        |
| superior | control_uniforme_b | digitos      |         2 |          23 |          18.344 | 0.09575 | True      |        |
| superior | frec_digitos       | exacto       |         2 |           0 |           0.001 | 1       | False     |  1     |
| superior | frec_digitos       | terminacion2 |         2 |           0 |           0.393 | 1       | False     |  1     |
| superior | frec_digitos       | digitos      |         2 |           6 |          18.36  | 0.9486  | False     |  1     |
| superior | frio_digitos       | exacto       |         2 |           0 |           0     | 1       | False     |  1     |
| superior | frio_digitos       | terminacion2 |         2 |           0 |           0     | 1       | False     |  1     |
| superior | frio_digitos       | digitos      |         2 |           0 |           0     | 1       | False     |  1     |
| superior | repite_ultimo      | exacto       |         2 |           0 |           0     | 1       | False     |  1     |
| superior | repite_ultimo      | terminacion2 |         2 |           1 |           0.08  | 0.07795 | False     |  0.857 |
| superior | repite_ultimo      | digitos      |         2 |           5 |           3.659 | 0.2723  | False     |  1     |
| zodiaco  | control_uniforme   | exacto       |         3 |           0 |           0.004 | 1       | True      |        |
| zodiaco  | control_uniforme   | terminacion2 |         3 |           1 |           0.302 | 0.2404  | True      |        |
| zodiaco  | control_uniforme   | digitos      |         3 |          19 |          11.99  | 0.0323  | True      |        |
| zodiaco  | control_uniforme   | exacto_7     |         3 |           0 |           0.023 | 1       | True      |        |
| zodiaco  | control_uniforme   | signo        |         3 |           0 |           0.249 | 1       | True      |        |
| zodiaco  | control_uniforme_b | exacto       |         3 |           0 |           0.003 | 1       | True      |        |
| zodiaco  | control_uniforme_b | terminacion2 |         3 |           1 |           0.303 | 0.2743  | True      |        |
| zodiaco  | control_uniforme_b | digitos      |         3 |          12 |          11.995 | 0.5407  | True      |        |
| zodiaco  | control_uniforme_b | exacto_7     |         3 |           0 |           0.021 | 1       | True      |        |
| zodiaco  | control_uniforme_b | signo        |         3 |           0 |           0.25  | 1       | True      |        |
| zodiaco  | frec_digitos       | exacto       |         3 |           0 |           0.003 | 1       | False     |  1     |
| zodiaco  | frec_digitos       | terminacion2 |         3 |           0 |           0.289 | 1       | False     |  1     |
| zodiaco  | frec_digitos       | digitos      |         3 |          11 |          11.974 | 0.5225  | False     |  1     |
| zodiaco  | frec_digitos       | exacto_7     |         3 |           0 |           0.02  | 1       | False     |  1     |
| zodiaco  | frec_digitos       | signo        |         3 |           0 |           0.253 | 1       | False     |  1     |
| zodiaco  | frio_digitos       | exacto       |         3 |           0 |           0.003 | 1       | False     |  1     |
| zodiaco  | frio_digitos       | terminacion2 |         3 |           0 |           0.3   | 1       | False     |  1     |
| zodiaco  | frio_digitos       | digitos      |         3 |          14 |          11.93  | 0.3772  | False     |  1     |
| zodiaco  | frio_digitos       | exacto_7     |         3 |           0 |           0.021 | 1       | False     |  1     |
| zodiaco  | frio_digitos       | signo        |         3 |           1 |           0.253 | 0.2329  | False     |  1     |
| zodiaco  | repite_ultimo      | exacto       |         3 |           0 |           0.003 | 1       | False     |  1     |
| zodiaco  | repite_ultimo      | terminacion2 |         3 |           0 |           0.21  | 1       | False     |  1     |
| zodiaco  | repite_ultimo      | digitos      |         3 |           7 |           8.404 | 0.7412  | False     |  1     |
| zodiaco  | repite_ultimo      | exacto_7     |         3 |           0 |           0.014 | 1       | False     |  1     |
| zodiaco  | repite_ultimo      | signo        |         3 |           0 |           0.246 | 1       | False     |  1     |
