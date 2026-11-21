# Ciclo de predicciones selladas

Sin evidencia de ventaja sobre el azar bajo este protocolo con los sorteos sellados hasta ahora. La potencia es limitada (ver sorteos_para_detectar_+10%): ausencia de evidencia no demuestra que no exista ventaja. AVISO: hay sellos de protocolos distintos mezclados; compara solo dentro del mismo protocolo.

| juego      | metodo           | tipo    |   n_sorteos |   aciertos_total |   esperado |   razon_obs_esp |      z |   p_unilateral |   sorteos_para_detectar_+10% |   sd_por_sorteo |   q_BH |
|:-----------|:-----------------|:--------|------------:|-----------------:|-----------:|----------------:|-------:|---------------:|-----------------------------:|----------------:|-------:|
| Chispazo   | Frec_EWM#s0      | modelo  |           1 |                1 |      0.893 |           1.12  |  0.136 |         0.6542 |                          485 |           0.79  |      1 |
| Chispazo   | Hawkes_Point#s0  | modelo  |           1 |                0 |      0.893 |           0     | -1.13  |         1      |                          485 |           0.79  |      1 |
| Chispazo   | Markov#s0        | modelo  |           1 |                1 |      0.893 |           1.12  |  0.136 |         0.6532 |                          485 |           0.79  |      1 |
| Chispazo   | Ridge#s0         | modelo  |           1 |                2 |      0.893 |           2.24  |  1.401 |         0.2079 |                          485 |           0.79  |      1 |
| Chispazo   | Shrink_Frec#s0   | modelo  |           1 |                0 |      0.893 |           0     | -1.13  |         1      |                          485 |           0.79  |      1 |
| Chispazo   | control_uniforme | control |           2 |                1 |      1.786 |           0.56  | -0.703 |         0.882  |                          485 |           0.79  |    nan |
| Gana-Gato  | Frec_EWM#s0      | modelo  |           1 |                2 |      1.6   |           1.25  |  0.354 |         0.4998 |                          310 |           1.131 |      1 |
| Gana-Gato  | Hawkes_Point#s0  | modelo  |           1 |                3 |      1.6   |           1.875 |  1.237 |         0.2016 |                          310 |           1.131 |      1 |
| Gana-Gato  | Markov#s0        | modelo  |           1 |                1 |      1.6   |           0.625 | -0.53  |         0.8314 |                          310 |           1.131 |      1 |
| Gana-Gato  | Ridge#s0         | modelo  |           1 |                2 |      1.6   |           1.25  |  0.354 |         0.5038 |                          310 |           1.131 |      1 |
| Gana-Gato  | Shrink_Frec#s0   | modelo  |           1 |                0 |      1.6   |           0     | -1.414 |         1      |                          310 |           1.131 |      1 |
| Gana-Gato  | control_uniforme | control |           1 |                2 |      1.6   |           1.25  |  0.354 |         0.5    |                          310 |           1.131 |    nan |
| Melate     | Frec_EWM#s0      | modelo  |           1 |                2 |      0.643 |           3.111 |  1.879 |         0.1175 |                          781 |           0.722 |      1 |
| Melate     | Hawkes_Point#s0  | modelo  |           1 |                0 |      0.643 |           0     | -0.89  |         1      |                          781 |           0.722 |      1 |
| Melate     | Markov#s0        | modelo  |           1 |                0 |      0.643 |           0     | -0.89  |         1      |                          781 |           0.722 |      1 |
| Melate     | Ridge#s0         | modelo  |           1 |                0 |      0.643 |           0     | -0.89  |         1      |                          781 |           0.722 |      1 |
| Melate     | Shrink_Frec#s0   | modelo  |           1 |                1 |      0.643 |           1.556 |  0.494 |         0.5131 |                          781 |           0.722 |      1 |
| Melate     | control_uniforme | control |           1 |                0 |      0.643 |           0     | -0.89  |         1      |                          781 |           0.722 |    nan |
| Revancha   | Frec_EWM#s0      | modelo  |           1 |                1 |      0.643 |           1.556 |  0.494 |         0.5128 |                          781 |           0.722 |      1 |
| Revancha   | Hawkes_Point#s0  | modelo  |           1 |                1 |      0.643 |           1.556 |  0.494 |         0.5146 |                          781 |           0.722 |      1 |
| Revancha   | Markov#s0        | modelo  |           1 |                2 |      0.643 |           3.111 |  1.879 |         0.1191 |                          781 |           0.722 |      1 |
| Revancha   | Ridge#s0         | modelo  |           1 |                1 |      0.643 |           1.556 |  0.494 |         0.5098 |                          781 |           0.722 |      1 |
| Revancha   | Shrink_Frec#s0   | modelo  |           1 |                0 |      0.643 |           0     | -0.89  |         1      |                          781 |           0.722 |      1 |
| Revancha   | control_uniforme | control |           1 |                1 |      0.643 |           1.556 |  0.494 |         0.507  |                          781 |           0.722 |    nan |
| Revanchita | Frec_EWM#s0      | modelo  |           1 |                0 |      0.643 |           0     | -0.89  |         1      |                          781 |           0.722 |      1 |
| Revanchita | Hawkes_Point#s0  | modelo  |           1 |                1 |      0.643 |           1.556 |  0.494 |         0.5056 |                          781 |           0.722 |      1 |
| Revanchita | Markov#s0        | modelo  |           1 |                1 |      0.643 |           1.556 |  0.494 |         0.5136 |                          781 |           0.722 |      1 |
| Revanchita | Ridge#s0         | modelo  |           1 |                0 |      0.643 |           0     | -0.89  |         1      |                          781 |           0.722 |      1 |
| Revanchita | Shrink_Frec#s0   | modelo  |           1 |                0 |      0.643 |           0     | -0.89  |         1      |                          781 |           0.722 |      1 |
| Revanchita | control_uniforme | control |           1 |                1 |      0.643 |           1.556 |  0.494 |         0.5044 |                          781 |           0.722 |    nan |
| Tris       | Frec_EWM#s0      | modelo  |           1 |                1 |      0.5   |           2     |  0.745 |         0.4044 |                         1113 |           0.671 |      1 |
| Tris       | Hawkes_Point#s0  | modelo  |           1 |                1 |      0.5   |           2     |  0.745 |         0.4099 |                         1113 |           0.671 |      1 |
| Tris       | Markov#s0        | modelo  |           1 |                0 |      0.5   |           0     | -0.745 |         1      |                         1113 |           0.671 |      1 |
| Tris       | Ridge#s0         | modelo  |           1 |                0 |      0.5   |           0     | -0.745 |         1      |                         1113 |           0.671 |      1 |
| Tris       | Shrink_Frec#s0   | modelo  |           1 |                0 |      0.5   |           0     | -0.745 |         1      |                         1113 |           0.671 |      1 |
| Tris       | control_uniforme | control |           4 |                3 |      2     |           1.5   |  0.745 |         0.3237 |                         1113 |           0.671 |    nan |

Los controles uniformes deben dar p ~ Uniforme(0,1): si rechazan con frecuencia, revisa el procedimiento.