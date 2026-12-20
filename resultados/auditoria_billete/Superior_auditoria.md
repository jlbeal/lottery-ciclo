# Auditoría de uniformidad: Superior

- Sorteos leídos: 404 (2016-11-18 a 2026-12-18); números de 5 cifras analizados: 808; espacio supuesto: 60000 números distintos.
- Sorteos faltantes dentro del rango: 13 (la independencia entre 'consecutivos' usa el orden de los sorteos disponibles).
- Pruebas: 56; corrección Benjamini-Hochberg (q<0.05). Las filas 'ambos' y por premio se traslapan.
- Sensibilidad orientativa: con 3232 dígitos agrupados se detecta ~13% de desviación relativa en UN dígito (80% de potencia); por posición y premio, 37%. Sesgos menores pasan inadvertidos.

**Sin evidencia de desviación respecto al mecanismo nulo bajo estas pruebas y este periodo.** No demuestra que el sorteo sea perfecto: solo que estas pruebas, con esta muestra, no lo distinguen del azar.
- p más baja: 0.0873 (ambos: chi2 dígito pos1); q BH correspondiente: 0.897.

## Todas las pruebas

| familia       | prueba                                                      |    n |       p |   q_BH | detalle                                                                                                 |
|:--------------|:------------------------------------------------------------|-----:|--------:|-------:|:--------------------------------------------------------------------------------------------------------|
| digitos       | primero: chi2 dígito pos1                                   |  404 | 0.316   |  0.897 | obs=[81, 63, 68, 54, 67, 71]                                                                            |
| digitos       | primero: chi2 dígito pos2                                   |  404 | 0.893   |  0.951 | obs=[39, 37, 37, 47, 36, 45, 44, 43, 34, 42]                                                            |
| digitos       | primero: chi2 dígito pos3                                   |  404 | 0.195   |  0.897 | obs=[45, 34, 50, 30, 43, 32, 51, 36, 45, 38]                                                            |
| digitos       | primero: chi2 dígito pos4                                   |  404 | 0.3742  |  0.897 | obs=[46, 29, 48, 45, 47, 42, 41, 38, 37, 31]                                                            |
| digitos       | primero: chi2 dígito pos5                                   |  404 | 0.9344  |  0.951 | obs=[37, 45, 32, 44, 42, 41, 40, 40, 45, 38]                                                            |
| digitos       | primero: chi2 dígitos agrupados (pos 2,3,4,5)               | 1616 | 0.8468  |  0.951 | obs=[167, 145, 167, 166, 168, 160, 176, 157, 161, 149]                                                  |
| digitos       | segundo: chi2 dígito pos1                                   |  404 | 0.316   |  0.897 | obs=[74, 56, 67, 63, 63, 81]                                                                            |
| digitos       | segundo: chi2 dígito pos2                                   |  404 | 0.1216  |  0.897 | obs=[40, 30, 38, 46, 55, 48, 31, 40, 33, 43]                                                            |
| digitos       | segundo: chi2 dígito pos3                                   |  404 | 0.8462  |  0.951 | obs=[36, 35, 35, 47, 41, 44, 40, 45, 45, 36]                                                            |
| digitos       | segundo: chi2 dígito pos4                                   |  404 | 0.5919  |  0.926 | obs=[40, 39, 44, 48, 35, 44, 36, 30, 48, 40]                                                            |
| digitos       | segundo: chi2 dígito pos5                                   |  404 | 0.735   |  0.951 | obs=[34, 35, 39, 44, 44, 40, 52, 38, 38, 40]                                                            |
| digitos       | segundo: chi2 dígitos agrupados (pos 2,3,4,5)               | 1616 | 0.308   |  0.897 | obs=[150, 139, 156, 185, 175, 176, 159, 153, 164, 159]                                                  |
| digitos       | ambos: chi2 dígito pos1                                     |  808 | 0.08727 |  0.897 | obs=[155, 119, 135, 117, 130, 152]                                                                      |
| digitos       | ambos: chi2 dígito pos2                                     |  808 | 0.2871  |  0.897 | obs=[79, 67, 75, 93, 91, 93, 75, 83, 67, 85]                                                            |
| digitos       | ambos: chi2 dígito pos3                                     |  808 | 0.7943  |  0.951 | obs=[81, 69, 85, 77, 84, 76, 91, 81, 90, 74]                                                            |
| digitos       | ambos: chi2 dígito pos4                                     |  808 | 0.3734  |  0.897 | obs=[86, 68, 92, 93, 82, 86, 77, 68, 85, 71]                                                            |
| digitos       | ambos: chi2 dígito pos5                                     |  808 | 0.8194  |  0.951 | obs=[71, 80, 71, 88, 86, 81, 92, 78, 83, 78]                                                            |
| digitos       | ambos: chi2 dígitos agrupados (pos 2,3,4,5)                 | 3232 | 0.2983  |  0.897 | obs=[317, 284, 323, 351, 343, 336, 335, 310, 325, 308]                                                  |
| terminaciones | primero: chi2 últimas 2 cifras (MC)                         |  404 | 0.3809  |  0.897 | esperado/celda=4.04                                                                                     |
| terminaciones | segundo: chi2 últimas 2 cifras (MC)                         |  404 | 0.2611  |  0.897 | esperado/celda=4.04                                                                                     |
| terminaciones | ambos: chi2 últimas 2 cifras (MC)                           |  808 | 0.2044  |  0.897 | esperado/celda=8.08                                                                                     |
| terminaciones | ambos: chi2 últimas 3 cifras (MC)                           |  808 | 0.4379  |  0.908 | esperado/celda=0.81                                                                                     |
| independencia | primero vs segundo del mismo sorteo: Spearman (perm.)       |  404 | 0.1868  |  0.897 | rho=-0.066                                                                                              |
| independencia | primero: autocorrelación lag-1 sorteos consecutivos (perm.) |  404 | 0.2156  |  0.897 | r=-0.062                                                                                                |
| independencia | primero: Ljung-Box h=10                                     |  404 | 0.2713  |  0.897 | p asintótico chi2(10)                                                                                   |
| independencia | segundo: autocorrelación lag-1 sorteos consecutivos (perm.) |  404 | 0.5619  |  0.926 | r=0.030                                                                                                 |
| independencia | segundo: Ljung-Box h=10                                     |  404 | 0.5094  |  0.926 | p asintótico chi2(10)                                                                                   |
| independencia | primero(t) vs segundo(t+1): Spearman (perm.)                |  403 | 0.8426  |  0.951 | rho=-0.010                                                                                              |
| repetidos     | pares de números idénticos (cola superior, MC)              |  808 | 0.4555  |  0.911 | obs=6 esp=5.43; P(menos o igual)=0.697; repetidos: 08059x2, 27913x2, 08600x2, 06236x2, 06845x2, 04388x2 |
| nist          | ambos: NIST frequency                                       | 7797 | 0.5954  |  0.926 | p analítico=0.5636; bits=7797                                                                           |
| nist          | ambos: NIST block_frequency_128                             | 7797 | 0.5115  |  0.926 | p analítico=0.5296; bits=7797                                                                           |
| nist          | ambos: NIST runs                                            | 7797 | 0.994   |  0.994 | p analítico=0.9940; bits=7797                                                                           |
| nist          | ambos: NIST longest_run                                     | 7797 | 0.6294  |  0.936 | p analítico=0.6131; bits=7797                                                                           |
| nist          | ambos: NIST cusum_adelante                                  | 7797 | 0.6354  |  0.936 | p analítico=0.6323; bits=7797                                                                           |
| nist          | ambos: NIST cusum_atras                                     | 7797 | 0.8621  |  0.951 | p analítico=0.8601; bits=7797                                                                           |
| nist          | ambos: NIST approx_entropy_m2                               | 7797 | 0.5425  |  0.926 | p analítico=0.5494; bits=7797                                                                           |
| nist          | ambos: NIST serial_m3_d1                                    | 7797 | 0.5415  |  0.926 | p analítico=0.5480; bits=7797                                                                           |
| nist          | ambos: NIST serial_m3_d2                                    | 7797 | 0.2507  |  0.897 | p analítico=0.2560; bits=7797                                                                           |
| nist          | primero: NIST frequency                                     | 3918 | 0.9061  |  0.951 | p analítico=0.8983; bits=3918                                                                           |
| nist          | primero: NIST block_frequency_128                           | 3918 | 0.7373  |  0.951 | p analítico=0.7143; bits=3918                                                                           |
| nist          | primero: NIST runs                                          | 3918 | 0.4066  |  0.897 | p analítico=0.4246; bits=3918                                                                           |
| nist          | primero: NIST longest_run                                   | 3918 | 0.3397  |  0.897 | p analítico=0.3433; bits=3918                                                                           |
| nist          | primero: NIST cusum_adelante                                | 3918 | 0.5674  |  0.926 | p analítico=0.5524; bits=3918                                                                           |
| nist          | primero: NIST cusum_atras                                   | 3918 | 0.6733  |  0.951 | p analítico=0.6675; bits=3918                                                                           |
| nist          | primero: NIST approx_entropy_m2                             | 3918 | 0.9321  |  0.951 | p analítico=0.9225; bits=3918                                                                           |
| nist          | primero: NIST serial_m3_d1                                  | 3918 | 0.9321  |  0.951 | p analítico=0.9210; bits=3918                                                                           |
| nist          | primero: NIST serial_m3_d2                                  | 3918 | 0.8821  |  0.951 | p analítico=0.8735; bits=3918                                                                           |
| nist          | segundo: NIST frequency                                     | 3879 | 0.3516  |  0.897 | p analítico=0.3435; bits=3879                                                                           |
| nist          | segundo: NIST block_frequency_128                           | 3879 | 0.7453  |  0.951 | p analítico=0.7519; bits=3879                                                                           |
| nist          | segundo: NIST runs                                          | 3879 | 0.4166  |  0.897 | p analítico=0.4046; bits=3879                                                                           |
| nist          | segundo: NIST longest_run                                   | 3879 | 0.7453  |  0.951 | p analítico=0.7526; bits=3879                                                                           |
| nist          | segundo: NIST cusum_adelante                                | 3879 | 0.2378  |  0.897 | p analítico=0.2387; bits=3879                                                                           |
| nist          | segundo: NIST cusum_atras                                   | 3879 | 0.3976  |  0.897 | p analítico=0.3977; bits=3879                                                                           |
| nist          | segundo: NIST approx_entropy_m2                             | 3879 | 0.3407  |  0.897 | p analítico=0.3331; bits=3879                                                                           |
| nist          | segundo: NIST serial_m3_d1                                  | 3879 | 0.3407  |  0.897 | p analítico=0.3266; bits=3879                                                                           |
| nist          | segundo: NIST serial_m3_d2                                  | 3879 | 0.2098  |  0.897 | p analítico=0.2100; bits=3879                                                                           |
