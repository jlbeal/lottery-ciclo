# Ciclo sellado de billetes (Superior, Mayor, Zodiaco)

- Protocolo `24e0f36ff977`: métodos ['control_uniforme', 'control_uniforme_b', 'frec_digitos', 'frio_digitos', 'repite_ultimo'], 10 números por método y sorteo. Estados de sellos: {'SELLADO': 15, 'EVALUADO': 10}.
- Prueba: Monte Carlo exacto bajo el nulo (azar uniforme, sin reposición entre premios); BH entre métodos (los controles aparte).
- No concluir antes de ~100 sorteos por juego: con 10 números por sorteo el acierto exacto esperado es ~0.0002 por premio y sorteo en Mayor/Superior, así que las métricas parciales (terminación, dígitos) son las que tienen alguna potencia.

**Sin evidencia de ventaja sobre el azar bajo estas pruebas y este periodo.** No demuestra que no exista ventaja: con pocos sorteos la potencia es baja.

## Resultados

| juego   | metodo             | metrica      |   sorteos |   observado |   esperado_nulo |       p | control   |   q_BH |
|:--------|:-------------------|:-------------|----------:|------------:|----------------:|--------:|:----------|-------:|
| mayor   | control_uniforme   | exacto       |         1 |           0 |           0.001 | 1       | True      |        |
| mayor   | control_uniforme   | terminacion2 |         1 |           1 |           0.295 | 0.2444  | True      |        |
| mayor   | control_uniforme   | digitos      |         1 |           8 |          11.439 | 0.9468  | True      |        |
| mayor   | control_uniforme_b | exacto       |         1 |           0 |           0.001 | 1       | True      |        |
| mayor   | control_uniforme_b | terminacion2 |         1 |           0 |           0.289 | 1       | True      |        |
| mayor   | control_uniforme_b | digitos      |         1 |          18 |          11.454 | 0.00605 | True      |        |
| mayor   | frec_digitos       | exacto       |         1 |           0 |           0.001 | 1       | False     |      1 |
| mayor   | frec_digitos       | terminacion2 |         1 |           0 |           0.303 | 1       | False     |      1 |
| mayor   | frec_digitos       | digitos      |         1 |          14 |          11.408 | 0.3087  | False     |      1 |
| mayor   | frio_digitos       | exacto       |         1 |           0 |           0     | 1       | False     |      1 |
| mayor   | frio_digitos       | terminacion2 |         1 |           0 |           0     | 1       | False     |      1 |
| mayor   | frio_digitos       | digitos      |         1 |           0 |           0     | 1       | False     |      1 |
| mayor   | repite_ultimo      | exacto       |         1 |           0 |           0     | 1       | False     |      1 |
| mayor   | repite_ultimo      | terminacion2 |         1 |           0 |           0.091 | 1       | False     |      1 |
| mayor   | repite_ultimo      | digitos      |         1 |           4 |           3.443 | 0.4663  | False     |      1 |
| zodiaco | control_uniforme   | exacto       |         1 |           0 |           0.001 | 1       | True      |        |
| zodiaco | control_uniforme   | terminacion2 |         1 |           0 |           0.101 | 1       | True      |        |
| zodiaco | control_uniforme   | digitos      |         1 |           8 |           4.008 | 0.0756  | True      |        |
| zodiaco | control_uniforme   | exacto_7     |         1 |           0 |           0.008 | 1       | True      |        |
| zodiaco | control_uniforme   | signo        |         1 |           0 |           0.081 | 1       | True      |        |
| zodiaco | control_uniforme_b | exacto       |         1 |           0 |           0.001 | 1       | True      |        |
| zodiaco | control_uniforme_b | terminacion2 |         1 |           1 |           0.098 | 0.0985  | True      |        |
| zodiaco | control_uniforme_b | digitos      |         1 |           6 |           4.009 | 0.2391  | True      |        |
| zodiaco | control_uniforme_b | exacto_7     |         1 |           0 |           0.007 | 1       | True      |        |
| zodiaco | control_uniforme_b | signo        |         1 |           0 |           0.083 | 1       | True      |        |
| zodiaco | frec_digitos       | exacto       |         1 |           0 |           0.001 | 1       | False     |      1 |
| zodiaco | frec_digitos       | terminacion2 |         1 |           0 |           0.097 | 1       | False     |      1 |
| zodiaco | frec_digitos       | digitos      |         1 |           2 |           4.025 | 0.6021  | False     |      1 |
| zodiaco | frec_digitos       | exacto_7     |         1 |           0 |           0.007 | 1       | False     |      1 |
| zodiaco | frec_digitos       | signo        |         1 |           0 |           0.086 | 1       | False     |      1 |
| zodiaco | frio_digitos       | exacto       |         1 |           0 |           0.001 | 1       | False     |      1 |
| zodiaco | frio_digitos       | terminacion2 |         1 |           0 |           0.1   | 1       | False     |      1 |
| zodiaco | frio_digitos       | digitos      |         1 |           0 |           4     | 1       | False     |      1 |
| zodiaco | frio_digitos       | exacto_7     |         1 |           0 |           0.008 | 1       | False     |      1 |
| zodiaco | frio_digitos       | signo        |         1 |           0 |           0.083 | 1       | False     |      1 |
| zodiaco | repite_ultimo      | exacto       |         1 |           0 |           0.001 | 1       | False     |      1 |
| zodiaco | repite_ultimo      | terminacion2 |         1 |           0 |           0.067 | 1       | False     |      1 |
| zodiaco | repite_ultimo      | digitos      |         1 |           2 |           2.775 | 0.7085  | False     |      1 |
| zodiaco | repite_ultimo      | exacto_7     |         1 |           0 |           0.005 | 1       | False     |      1 |
| zodiaco | repite_ultimo      | signo        |         1 |           0 |           0.08  | 1       | False     |      1 |
