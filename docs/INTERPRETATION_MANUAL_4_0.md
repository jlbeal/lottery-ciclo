# Manual de interpretación (LOTTERY 4.0)

**Regla central.** Una anomalía estadística no constituye por sí sola evidencia de fraude. Este sistema no clasifica sorteos como
manipulados ni fraudulentos; el verificador de lenguaje rechaza esos términos en los informes. Lo que se reporta es *evidencia de
desviación respecto al mecanismo nulo bajo estas pruebas y periodos*.

| Nivel | Significa | Qué falta para subir |
|---|---|---|
| NORMAL | Nada que distinga los datos del nulo en estas pruebas | — |
| EXPLORATORY_ANOMALY | p crudo < α en alguna prueba | confirmar con Monte Carlo adaptativo |
| STATISTICAL_ANOMALY | p confirmado con réplicas independientes | sobrevivir a la corrección múltiple |
| MULTIPLICITY_ADJUSTED_ANOMALY | sobrevive a BH/Holm | replicar en datos no usados para descubrirla |
| INDEPENDENTLY_REPLICATED | se repite en holdout/mitades | confirmación prospectiva |
| PROSPECTIVELY_CONFIRMED | registrada antes y repetida en sorteos posteriores | registros para atribuir |
| PHYSICAL_EVIDENCE_REQUIRED | la estadística no puede ir más lejos (factor no identificable) | mediciones/registros físicos |
| OPERATIONAL_INVESTIGATION_REQUIRED | asociada a máquina/conjunto/operador | revisión de procedimiento por un tercero competente |

Los dos últimos niveles son recomendaciones sobre qué datos o revisión hacen falta; **no afirman causa**.

## Cómo leer cada sección del informe
* **p y q.** p = (k+1)/(B+1): nunca es 0; con B pequeño el p mínimo posible limita lo que se puede declarar tras corrección (el informe avisa).
* **Intervalos.** El IC de Clopper-Pearson es sobre el p Monte Carlo, no sobre el efecto.
* **Atribución.** `ATRIBUIBLE` = efecto del factor que persiste al condicionar por los demás; `NO_IDENTIFICABLE` = no separable (p. ej. máquina
  que coincide con una época); `EXPLICADO_POR_OTRO_FACTOR`; `SIN_EVIDENCIA`.
* **Control negativo.** Tasa de falso positivo del propio pipeline sobre historiales sin sesgo. Si supera la tolerancia, el informe avisa.
* **Potencia.** Probabilidad medida de detectar un sesgo de tamaño conocido con ese N y B; un resultado negativo solo descarta efectos mayores que el detectable.

## Lo que NO se puede concluir
Que el sorteo sea «perfecto» (ausencia de evidencia no es evidencia de ausencia); que una desviación tenga una causa; que un patrón
retrospectivo sea predictivo; que las pruebas NIST/Die-Harder certifiquen una lotería física.
