# Informe de implementación

| Funcionalidad | Estado | Pruebas | Rendimiento medido (CPU 2 núcleos) |
|---|---|---|---|
| Verosimilitud conjunta sin reemplazo | ✅ | 4 | instantáneo |
| NIST calibrado vs nulo | ✅ | suite completa | — |
| CRT (EWMA, gap, pares, núm×pos×sesión) | ✅ | 3 | <1 s |
| Scan statistics (Kulldorff, MaxT) | ✅ | 1 | 0.5-0.7 s (B=100) |
| EVT avanzada | ✅ | 2 | ≈6.4 s (B=100) |
| Bayes jerárquico (nativo) | ✅ / PyMC sin probar | 3 | 0.1 s |
| Motor de 6 etapas + registro SQLite + prospectivas | ✅ | 4 | 0.3-0.6 s (B=100) |
| Ising / máxima entropía | ✅ (campo medio) | 1 | 0.3-0.7 s |
| TDA H0/H1 + paisajes/entropía/W/bottleneck | ✅ nativo; H2 requiere ripser | 2 | 2.4 s |
| Wavelets/cicloestacionariedad | ✅ | 2 | 0.4 s |
| Fisher-Rao | ✅ | 2 | 0.1 s |
| KernelCPD | ✅ nativo; ruptures sin probar | 1 | 0.8-1.1 s |
| GNN temporal | ✅ nativa; torch/CUDA sin probar | 2 | 1.4 s walk-forward |
| Monitor online + conformal | ✅ nativo; river/MAPIE sin probar | 3 | 0.4 s |
| Data lake 6 capas + linaje | ✅ CSV.gz; Parquet/Pandera sin probar | 4 | — |
| Laboratorio experimental | ✅ ilustrativo | 1 | — |
| Pestaña UI | ✅ (stub de Streamlit) | 2 | — |
| Config/CLI/requirements | ✅ | 2 | — |

Suite completa: **299 pruebas OK, 12 omitidas** (dependencias opcionales/GPU ausentes en el sandbox).
No implementado: ver `AUDIT_REPORT.md` → "Lo que NO se implementó".
