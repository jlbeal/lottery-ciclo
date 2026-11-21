# Auditoría de uniformidad: Superior

- Sorteos leídos: 401 (2016-11-18 a 2026-11-13); números de 5 cifras analizados: 802; espacio supuesto: 60000 números distintos.
- Sorteos faltantes dentro del rango: 13 (la independencia entre 'consecutivos' usa el orden de los sorteos disponibles).
- Pruebas: 56; corrección Benjamini-Hochberg (q<0.05). Las filas 'ambos' y por premio se traslapan.
- Sensibilidad orientativa: con 3208 dígitos agrupados se detecta ~13% de desviación relativa en UN dígito (80% de potencia); por posición y premio, 37%. Sesgos menores pasan inadvertidos.

**Sin evidencia de desviación respecto al mecanismo nulo bajo estas pruebas y este periodo.** No demuestra que el sorteo sea perfecto: solo que estas pruebas, con esta muestra, no lo distinguen del azar.
- p más baja: 0.0501 (ambos: chi2 dígito pos1); q BH correspondiente: 0.87.

## Todas las pruebas

| familia       | prueba                                                      |    n |       p |   q_BH | detalle                                                                                                 |
|:--------------|:------------------------------------------------------------|-----:|--------:|-------:|:--------------------------------------------------------------------------------------------------------|
| digitos       | primero: chi2 dígito pos1                                   |  401 | 0.26    |  0.87  | obs=[81, 62, 68, 53, 66, 71]                                                                            |
| digitos       | primero: chi2 dígito pos2                                   |  401 | 0.9039  |  0.976 | obs=[38, 37, 37, 47, 36, 44, 44, 43, 34, 41]                                                            |
| digitos       | primero: chi2 dígito pos3                                   |  401 | 0.1631  |  0.87  | obs=[44, 33, 50, 30, 43, 31, 51, 36, 45, 38]                                                            |
| digitos       | primero: chi2 dígito pos4                                   |  401 | 0.4373  |  0.87  | obs=[46, 29, 48, 44, 45, 42, 41, 38, 37, 31]                                                            |
| digitos       | primero: chi2 dígito pos5                                   |  401 | 0.9596  |  0.976 | obs=[37, 45, 32, 43, 42, 41, 40, 40, 43, 38]                                                            |
| digitos       | primero: chi2 dígitos agrupados (pos 2,3,4,5)               | 1604 | 0.8384  |  0.976 | obs=[165, 144, 167, 164, 166, 158, 176, 157, 159, 148]                                                  |
| digitos       | segundo: chi2 dígito pos1                                   |  401 | 0.2525  |  0.87  | obs=[74, 55, 67, 61, 63, 81]                                                                            |
| digitos       | segundo: chi2 dígito pos2                                   |  401 | 0.1125  |  0.87  | obs=[39, 30, 38, 46, 55, 47, 30, 40, 33, 43]                                                            |
| digitos       | segundo: chi2 dígito pos3                                   |  401 | 0.8668  |  0.976 | obs=[36, 35, 34, 45, 41, 44, 40, 45, 45, 36]                                                            |
| digitos       | segundo: chi2 dígito pos4                                   |  401 | 0.549   |  0.87  | obs=[38, 39, 44, 48, 35, 44, 35, 30, 48, 40]                                                            |
| digitos       | segundo: chi2 dígito pos5                                   |  401 | 0.7879  |  0.959 | obs=[34, 35, 39, 44, 43, 40, 51, 38, 37, 40]                                                            |
| digitos       | segundo: chi2 dígitos agrupados (pos 2,3,4,5)               | 1604 | 0.3237  |  0.87  | obs=[147, 139, 155, 183, 174, 175, 156, 153, 163, 159]                                                  |
| digitos       | ambos: chi2 dígito pos1                                     |  802 | 0.05006 |  0.87  | obs=[155, 117, 135, 114, 129, 152]                                                                      |
| digitos       | ambos: chi2 dígito pos2                                     |  802 | 0.3101  |  0.87  | obs=[77, 67, 75, 93, 91, 91, 74, 83, 67, 84]                                                            |
| digitos       | ambos: chi2 dígito pos3                                     |  802 | 0.7369  |  0.95  | obs=[80, 68, 84, 75, 84, 75, 91, 81, 90, 74]                                                            |
| digitos       | ambos: chi2 dígito pos4                                     |  802 | 0.4059  |  0.87  | obs=[84, 68, 92, 92, 80, 86, 76, 68, 85, 71]                                                            |
| digitos       | ambos: chi2 dígito pos5                                     |  802 | 0.871   |  0.976 | obs=[71, 80, 71, 87, 85, 81, 91, 78, 80, 78]                                                            |
| digitos       | ambos: chi2 dígitos agrupados (pos 2,3,4,5)                 | 3208 | 0.3665  |  0.87  | obs=[312, 283, 322, 347, 340, 333, 332, 310, 322, 307]                                                  |
| terminaciones | primero: chi2 últimas 2 cifras (MC)                         |  401 | 0.4321  |  0.87  | esperado/celda=4.01                                                                                     |
| terminaciones | segundo: chi2 últimas 2 cifras (MC)                         |  401 | 0.2306  |  0.87  | esperado/celda=4.01                                                                                     |
| terminaciones | ambos: chi2 últimas 2 cifras (MC)                           |  802 | 0.2336  |  0.87  | esperado/celda=8.02                                                                                     |
| terminaciones | ambos: chi2 últimas 3 cifras (MC)                           |  802 | 0.4381  |  0.87  | esperado/celda=0.80                                                                                     |
| independencia | primero vs segundo del mismo sorteo: Spearman (perm.)       |  401 | 0.21    |  0.87  | rho=-0.064                                                                                              |
| independencia | primero: autocorrelación lag-1 sorteos consecutivos (perm.) |  401 | 0.2432  |  0.87  | r=-0.059                                                                                                |
| independencia | primero: Ljung-Box h=10                                     |  401 | 0.2666  |  0.87  | p asintótico chi2(10)                                                                                   |
| independencia | segundo: autocorrelación lag-1 sorteos consecutivos (perm.) |  401 | 0.5049  |  0.87  | r=0.033                                                                                                 |
| independencia | segundo: Ljung-Box h=10                                     |  401 | 0.4636  |  0.87  | p asintótico chi2(10)                                                                                   |
| independencia | primero(t) vs segundo(t+1): Spearman (perm.)                |  400 | 0.7632  |  0.95  | rho=-0.015                                                                                              |
| repetidos     | pares de números idénticos (cola superior, MC)              |  802 | 0.4447  |  0.87  | obs=6 esp=5.35; P(menos o igual)=0.716; repetidos: 08059x2, 27913x2, 08600x2, 06236x2, 06845x2, 04388x2 |
| nist          | ambos: NIST frequency                                       | 7737 | 0.4875  |  0.87  | p analítico=0.4880; bits=7737                                                                           |
| nist          | ambos: NIST block_frequency_128                             | 7737 | 0.5225  |  0.87  | p analítico=0.5296; bits=7737                                                                           |
| nist          | ambos: NIST runs                                            | 7737 | 0.961   |  0.976 | p analítico=0.9590; bits=7737                                                                           |
| nist          | ambos: NIST longest_run                                     | 7737 | 0.6414  |  0.921 | p analítico=0.6131; bits=7737                                                                           |
| nist          | ambos: NIST cusum_adelante                                  | 7737 | 0.6374  |  0.921 | p analítico=0.6288; bits=7737                                                                           |
| nist          | ambos: NIST cusum_atras                                     | 7737 | 0.7343  |  0.95  | p analítico=0.7561; bits=7737                                                                           |
| nist          | ambos: NIST approx_entropy_m2                               | 7737 | 0.5365  |  0.87  | p analítico=0.5520; bits=7737                                                                           |
| nist          | ambos: NIST serial_m3_d1                                    | 7737 | 0.5355  |  0.87  | p analítico=0.5509; bits=7737                                                                           |
| nist          | ambos: NIST serial_m3_d2                                    | 7737 | 0.2797  |  0.87  | p analítico=0.2784; bits=7737                                                                           |
| nist          | primero: NIST frequency                                     | 3891 | 0.976   |  0.976 | p analítico=0.9616; bits=3891                                                                           |
| nist          | primero: NIST block_frequency_128                           | 3891 | 0.7373  |  0.95  | p analítico=0.7143; bits=3891                                                                           |
| nist          | primero: NIST runs                                          | 3891 | 0.4416  |  0.87  | p analítico=0.4322; bits=3891                                                                           |
| nist          | primero: NIST longest_run                                   | 3891 | 0.2947  |  0.87  | p analítico=0.2921; bits=3891                                                                           |
| nist          | primero: NIST cusum_adelante                                | 3891 | 0.5594  |  0.87  | p analítico=0.5492; bits=3891                                                                           |
| nist          | primero: NIST cusum_atras                                   | 3891 | 0.5994  |  0.907 | p analítico=0.5912; bits=3891                                                                           |
| nist          | primero: NIST approx_entropy_m2                             | 3891 | 0.9491  |  0.976 | p analítico=0.9318; bits=3891                                                                           |
| nist          | primero: NIST serial_m3_d1                                  | 3891 | 0.9491  |  0.976 | p analítico=0.9307; bits=3891                                                                           |
| nist          | primero: NIST serial_m3_d2                                  | 3891 | 0.9081  |  0.976 | p analítico=0.9114; bits=3891                                                                           |
| nist          | segundo: NIST frequency                                     | 3846 | 0.2987  |  0.87  | p analítico=0.3021; bits=3846                                                                           |
| nist          | segundo: NIST block_frequency_128                           | 3846 | 0.7592  |  0.95  | p analítico=0.7519; bits=3846                                                                           |
| nist          | segundo: NIST runs                                          | 3846 | 0.3676  |  0.87  | p analítico=0.3921; bits=3846                                                                           |
| nist          | segundo: NIST longest_run                                   | 3846 | 0.6823  |  0.95  | p analítico=0.6734; bits=3846                                                                           |
| nist          | segundo: NIST cusum_adelante                                | 3846 | 0.2348  |  0.87  | p analítico=0.2356; bits=3846                                                                           |
| nist          | segundo: NIST cusum_atras                                   | 3846 | 0.3457  |  0.87  | p analítico=0.3409; bits=3846                                                                           |
| nist          | segundo: NIST approx_entropy_m2                             | 3846 | 0.3526  |  0.87  | p analítico=0.3403; bits=3846                                                                           |
| nist          | segundo: NIST serial_m3_d1                                  | 3846 | 0.3447  |  0.87  | p analítico=0.3334; bits=3846                                                                           |
| nist          | segundo: NIST serial_m3_d2                                  | 3846 | 0.2398  |  0.87  | p analítico=0.2389; bits=3846                                                                           |
