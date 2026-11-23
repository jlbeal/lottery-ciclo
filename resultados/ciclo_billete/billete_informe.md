# Ciclo sellado de billetes (Superior, Mayor, Zodiaco)

- Protocolo `24e0f36ff977`: métodos ['control_uniforme', 'control_uniforme_b', 'frec_digitos', 'frio_digitos', 'repite_ultimo'], 10 números por método y sorteo. Estados de sellos: {'SELLADO': 10, 'EVALUADO': 5}.
- Prueba: Monte Carlo exacto bajo el nulo (azar uniforme, sin reposición entre premios); BH entre métodos (los controles aparte).
- No concluir antes de ~100 sorteos por juego: con 10 números por sorteo el acierto exacto esperado es ~0.0002 por premio y sorteo en Mayor/Superior, así que las métricas parciales (terminación, dígitos) son las que tienen alguna potencia.

**Sin evidencia de ventaja sobre el azar bajo estas pruebas y este periodo.** No demuestra que no exista ventaja: con pocos sorteos la potencia es baja.

## Resultados

| juego   | metodo             | metrica      |   sorteos |   observado |   esperado_nulo |      p | control   |   q_BH |
|:--------|:-------------------|:-------------|----------:|------------:|----------------:|-------:|:----------|-------:|
| zodiaco | control_uniforme   | exacto       |         1 |           0 |           0.001 | 1      | True      |        |
| zodiaco | control_uniforme   | terminacion2 |         1 |           0 |           0.102 | 1      | True      |        |
| zodiaco | control_uniforme   | digitos      |         1 |           8 |           4.004 | 0.075  | True      |        |
| zodiaco | control_uniforme   | exacto_7     |         1 |           0 |           0.007 | 1      | True      |        |
| zodiaco | control_uniforme   | signo        |         1 |           0 |           0.086 | 1      | True      |        |
| zodiaco | control_uniforme_b | exacto       |         1 |           0 |           0.001 | 1      | True      |        |
| zodiaco | control_uniforme_b | terminacion2 |         1 |           1 |           0.102 | 0.1025 | True      |        |
| zodiaco | control_uniforme_b | digitos      |         1 |           6 |           3.995 | 0.238  | True      |        |
| zodiaco | control_uniforme_b | exacto_7     |         1 |           0 |           0.006 | 1      | True      |        |
| zodiaco | control_uniforme_b | signo        |         1 |           0 |           0.083 | 1      | True      |        |
| zodiaco | frec_digitos       | exacto       |         1 |           0 |           0.001 | 1      | False     |      1 |
| zodiaco | frec_digitos       | terminacion2 |         1 |           0 |           0.103 | 1      | False     |      1 |
| zodiaco | frec_digitos       | digitos      |         1 |           2 |           3.987 | 0.5978 | False     |      1 |
| zodiaco | frec_digitos       | exacto_7     |         1 |           0 |           0.007 | 1      | False     |      1 |
| zodiaco | frec_digitos       | signo        |         1 |           0 |           0.08  | 1      | False     |      1 |
| zodiaco | frio_digitos       | exacto       |         1 |           0 |           0.001 | 1      | False     |      1 |
| zodiaco | frio_digitos       | terminacion2 |         1 |           0 |           0.096 | 1      | False     |      1 |
| zodiaco | frio_digitos       | digitos      |         1 |           0 |           3.999 | 1      | False     |      1 |
| zodiaco | frio_digitos       | exacto_7     |         1 |           0 |           0.006 | 1      | False     |      1 |
| zodiaco | frio_digitos       | signo        |         1 |           0 |           0.085 | 1      | False     |      1 |
| zodiaco | repite_ultimo      | exacto       |         1 |           0 |           0.001 | 1      | False     |      1 |
| zodiaco | repite_ultimo      | terminacion2 |         1 |           0 |           0.072 | 1      | False     |      1 |
| zodiaco | repite_ultimo      | digitos      |         1 |           2 |           2.794 | 0.7199 | False     |      1 |
| zodiaco | repite_ultimo      | exacto_7     |         1 |           0 |           0.004 | 1      | False     |      1 |
| zodiaco | repite_ultimo      | signo        |         1 |           0 |           0.083 | 1      | False     |      1 |
