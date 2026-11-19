# CHANGELOG 3.0-signal-discovery
## Correcciones
- Evaluación conjunta sin reemplazo (`IG_conjunta_bits`).
- NIST: `p_final` calibrado contra el nulo físico (`p_conservador` = asintótica).
- Motor de hipótesis: minP con pivote analítico (antes inflaba el FWER / degeneraba con m≫B).
## Nuevo
- `signal_discovery.py`, `evt_avanzado.py`, `bayes_jerarquico.py`, `tda_avanzado.py`, `espectral_wavelet.py`, `geometria_info.py`, `cambios_kernel.py`, `gnn_temporal.py`, `online_conformal.py`, `data_engineering.py`, `experimental_lab.py`, `benchmark_3_0.py`.
- Ising/máxima entropía en `fisica_estadistica.py`.
- SQLite: `hipotesis`, `hipotesis_familias`, `experimentos`.
- CLI: `--signal_discovery`, `--modo_tesis`, `--pipeline_datos`. Config: `signal_discovery`, `data_engineering`.
- UI: pestaña "🔬 Signal Discovery 3.0".
## Pruebas
- 42 pruebas nuevas; suite completa: 299 pruebas OK (12 omitidas por librerías opcionales ausentes).
