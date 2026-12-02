# Ciclo sellado de billetes (Superior, Mayor, Zodiaco)

- Protocolo `24e0f36ff977`: métodos ['control_uniforme', 'control_uniforme_b', 'frec_digitos', 'frio_digitos', 'repite_ultimo'], 10 números por método y sorteo. Estados de sellos: {'EVALUADO': 20, 'SELLADO': 15}.
- Prueba: Monte Carlo exacto bajo el nulo (azar uniforme, sin reposición entre premios); BH entre métodos (los controles aparte).
- No concluir antes de ~100 sorteos por juego: con 10 números por sorteo el acierto exacto esperado es ~0.0002 por premio y sorteo en Mayor/Superior, así que las métricas parciales (terminación, dígitos) son las que tienen alguna potencia.

**Sin evidencia de ventaja sobre el azar bajo estas pruebas y este periodo.** No demuestra que no exista ventaja: con pocos sorteos la potencia es baja.

## Resultados

| juego   | metodo             | metrica      |   sorteos |   observado |   esperado_nulo |       p | control   |   q_BH |
|:--------|:-------------------|:-------------|----------:|------------:|----------------:|--------:|:----------|-------:|
| mayor   | control_uniforme   | exacto       |         2 |           0 |           0.001 | 1       | True      |        |
| mayor   | control_uniforme   | terminacion2 |         2 |           2 |           0.597 | 0.1207  | True      |        |
| mayor   | control_uniforme   | digitos      |         2 |          17 |          22.963 | 0.9688  | True      |        |
| mayor   | control_uniforme_b | exacto       |         2 |           0 |           0.001 | 1       | True      |        |
| mayor   | control_uniforme_b | terminacion2 |         2 |           0 |           0.589 | 1       | True      |        |
| mayor   | control_uniforme_b | digitos      |         2 |          30 |          22.878 | 0.02305 | True      |        |
| mayor   | frec_digitos       | exacto       |         2 |           0 |           0.001 | 1       | False     |      1 |
| mayor   | frec_digitos       | terminacion2 |         2 |           0 |           0.593 | 1       | False     |      1 |
| mayor   | frec_digitos       | digitos      |         2 |          25 |          22.822 | 0.3967  | False     |      1 |
| mayor   | frio_digitos       | exacto       |         2 |           0 |           0     | 1       | False     |      1 |
| mayor   | frio_digitos       | terminacion2 |         2 |           0 |           0     | 1       | False     |      1 |
| mayor   | frio_digitos       | digitos      |         2 |           0 |           0     | 1       | False     |      1 |
| mayor   | repite_ultimo      | exacto       |         2 |           0 |           0     | 1       | False     |      1 |
| mayor   | repite_ultimo      | terminacion2 |         2 |           1 |           0.176 | 0.1658  | False     |      1 |
| mayor   | repite_ultimo      | digitos      |         2 |           9 |           6.883 | 0.1751  | False     |      1 |
| zodiaco | control_uniforme   | exacto       |         2 |           0 |           0.002 | 1       | True      |        |
| zodiaco | control_uniforme   | terminacion2 |         2 |           1 |           0.199 | 0.1701  | True      |        |
| zodiaco | control_uniforme   | digitos      |         2 |          14 |           7.994 | 0.0312  | True      |        |
| zodiaco | control_uniforme   | exacto_7     |         2 |           0 |           0.013 | 1       | True      |        |
| zodiaco | control_uniforme   | signo        |         2 |           0 |           0.168 | 1       | True      |        |
| zodiaco | control_uniforme_b | exacto       |         2 |           0 |           0.002 | 1       | True      |        |
| zodiaco | control_uniforme_b | terminacion2 |         2 |           1 |           0.208 | 0.1992  | True      |        |
| zodiaco | control_uniforme_b | digitos      |         2 |           9 |           8.011 | 0.4158  | True      |        |
| zodiaco | control_uniforme_b | exacto_7     |         2 |           0 |           0.013 | 1       | True      |        |
| zodiaco | control_uniforme_b | signo        |         2 |           0 |           0.166 | 1       | True      |        |
| zodiaco | frec_digitos       | exacto       |         2 |           0 |           0.002 | 1       | False     |      1 |
| zodiaco | frec_digitos       | terminacion2 |         2 |           0 |           0.203 | 1       | False     |      1 |
| zodiaco | frec_digitos       | digitos      |         2 |           6 |           8.063 | 0.5702  | False     |      1 |
| zodiaco | frec_digitos       | exacto_7     |         2 |           0 |           0.014 | 1       | False     |      1 |
| zodiaco | frec_digitos       | signo        |         2 |           0 |           0.167 | 1       | False     |      1 |
| zodiaco | frio_digitos       | exacto       |         2 |           0 |           0.002 | 1       | False     |      1 |
| zodiaco | frio_digitos       | terminacion2 |         2 |           0 |           0.2   | 1       | False     |      1 |
| zodiaco | frio_digitos       | digitos      |         2 |           8 |           7.96  | 0.4668  | False     |      1 |
| zodiaco | frio_digitos       | exacto_7     |         2 |           0 |           0.013 | 1       | False     |      1 |
| zodiaco | frio_digitos       | signo        |         2 |           1 |           0.164 | 0.157   | False     |      1 |
| zodiaco | repite_ultimo      | exacto       |         2 |           0 |           0.002 | 1       | False     |      1 |
| zodiaco | repite_ultimo      | terminacion2 |         2 |           0 |           0.138 | 1       | False     |      1 |
| zodiaco | repite_ultimo      | digitos      |         2 |           5 |           5.608 | 0.6636  | False     |      1 |
| zodiaco | repite_ultimo      | exacto_7     |         2 |           0 |           0.011 | 1       | False     |      1 |
| zodiaco | repite_ultimo      | signo        |         2 |           0 |           0.169 | 1       | False     |      1 |
