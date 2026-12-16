# Ciclo sellado de billetes (Superior, Mayor, Zodiaco)

- Protocolo `24e0f36ff977`: métodos ['control_uniforme', 'control_uniforme_b', 'frec_digitos', 'frio_digitos', 'repite_ultimo'], 10 números por método y sorteo. Estados de sellos: {'EVALUADO': 40, 'SELLADO': 15}.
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
| superior | control_uniforme   | exacto       |         1 |           0 |           0     | 1       | True      |        |
| superior | control_uniforme   | terminacion2 |         1 |           0 |           0.201 | 1       | True      |        |
| superior | control_uniforme   | digitos      |         1 |           7 |           9.163 | 0.9029  | True      |        |
| superior | control_uniforme_b | exacto       |         1 |           0 |           0     | 1       | True      |        |
| superior | control_uniforme_b | terminacion2 |         1 |           1 |           0.198 | 0.1893  | True      |        |
| superior | control_uniforme_b | digitos      |         1 |          13 |           9.191 | 0.06375 | True      |        |
| superior | frec_digitos       | exacto       |         1 |           0 |           0     | 1       | False     |  1     |
| superior | frec_digitos       | terminacion2 |         1 |           0 |           0.193 | 1       | False     |  1     |
| superior | frec_digitos       | digitos      |         1 |           3 |           9.204 | 0.8864  | False     |  1     |
| superior | frio_digitos       | exacto       |         1 |           0 |           0     | 1       | False     |  1     |
| superior | frio_digitos       | terminacion2 |         1 |           0 |           0     | 1       | False     |  1     |
| superior | frio_digitos       | digitos      |         1 |           0 |           0     | 1       | False     |  1     |
| superior | repite_ultimo      | exacto       |         1 |           0 |           0     | 1       | False     |  1     |
| superior | repite_ultimo      | terminacion2 |         1 |           0 |           0.039 | 1       | False     |  1     |
| superior | repite_ultimo      | digitos      |         1 |           1 |           1.832 | 0.9248  | False     |  1     |
| zodiaco  | control_uniforme   | exacto       |         3 |           0 |           0.002 | 1       | True      |        |
| zodiaco  | control_uniforme   | terminacion2 |         3 |           1 |           0.303 | 0.2421  | True      |        |
| zodiaco  | control_uniforme   | digitos      |         3 |          19 |          12.013 | 0.03295 | True      |        |
| zodiaco  | control_uniforme   | exacto_7     |         3 |           0 |           0.022 | 1       | True      |        |
| zodiaco  | control_uniforme   | signo        |         3 |           0 |           0.246 | 1       | True      |        |
| zodiaco  | control_uniforme_b | exacto       |         3 |           0 |           0.003 | 1       | True      |        |
| zodiaco  | control_uniforme_b | terminacion2 |         3 |           1 |           0.302 | 0.2723  | True      |        |
| zodiaco  | control_uniforme_b | digitos      |         3 |          12 |          12.061 | 0.5481  | True      |        |
| zodiaco  | control_uniforme_b | exacto_7     |         3 |           0 |           0.021 | 1       | True      |        |
| zodiaco  | control_uniforme_b | signo        |         3 |           0 |           0.251 | 1       | True      |        |
| zodiaco  | frec_digitos       | exacto       |         3 |           0 |           0.003 | 1       | False     |  1     |
| zodiaco  | frec_digitos       | terminacion2 |         3 |           0 |           0.29  | 1       | False     |  1     |
| zodiaco  | frec_digitos       | digitos      |         3 |          11 |          12.013 | 0.5238  | False     |  1     |
| zodiaco  | frec_digitos       | exacto_7     |         3 |           0 |           0.02  | 1       | False     |  1     |
| zodiaco  | frec_digitos       | signo        |         3 |           0 |           0.252 | 1       | False     |  1     |
| zodiaco  | frio_digitos       | exacto       |         3 |           0 |           0.003 | 1       | False     |  1     |
| zodiaco  | frio_digitos       | terminacion2 |         3 |           0 |           0.294 | 1       | False     |  1     |
| zodiaco  | frio_digitos       | digitos      |         3 |          14 |          12.006 | 0.3809  | False     |  1     |
| zodiaco  | frio_digitos       | exacto_7     |         3 |           0 |           0.024 | 1       | False     |  1     |
| zodiaco  | frio_digitos       | signo        |         3 |           1 |           0.254 | 0.2324  | False     |  1     |
| zodiaco  | repite_ultimo      | exacto       |         3 |           0 |           0.003 | 1       | False     |  1     |
| zodiaco  | repite_ultimo      | terminacion2 |         3 |           0 |           0.211 | 1       | False     |  1     |
| zodiaco  | repite_ultimo      | digitos      |         3 |           7 |           8.393 | 0.7422  | False     |  1     |
| zodiaco  | repite_ultimo      | exacto_7     |         3 |           0 |           0.015 | 1       | False     |  1     |
| zodiaco  | repite_ultimo      | signo        |         3 |           0 |           0.248 | 1       | False     |  1     |
