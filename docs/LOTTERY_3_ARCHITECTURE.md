# Arquitectura LOTTERY 3.0

```
Data/01_raw_inmutable → 02_validated → 03_derived → 04_features → 05_predictions → 06_observed_outcomes   (data_engineering.py)
                              │
                 games_spec.py (7 juegos, esquemas) ── nulo_fisico.py (simulador nulo físico exacto, GPU/numpy)
                              │
   ┌──────────────────────────┴───────────────────────────────────────────────────────────────┐
   │ signal_discovery.py                                                                      │
   │  Motor (6 etapas): 1 generar hipótesis → 2 descubrir (60 % inicial) → 3 nulo Monte Carlo  │
   │  → 4 multiplicidad (minP analítico + BH/BY) → 5 refutación (holdout, mitades,             │
   │  prospectiva) → 6 registro SQLite (audit_db.hipotesis)                                    │
   │  CRT · scan Kulldorff (MaxT) · orquestador de las 5 preguntas                             │
   │  Módulos: evt_avanzado · bayes_jerarquico · fisica_estadistica(Ising) · tda_avanzado ·     │
   │           espectral_wavelet · geometria_info · cambios_kernel · online_conformal ·        │
   │           gnn_temporal (vía modelos_conjunto.REGISTRO_EXTRA)                              │
   └──────────────────────────┬───────────────────────────────────────────────────────────────┘
                              │
        audit_db.py (SQLite): hipotesis · hipotesis_familias · experimentos (linaje) · run_meta …
                              │
        app_ui.py → pestaña "🔬 Signal Discovery 3.0"   ·   lottery_master.py --signal_discovery
```

## Reglas de diseño
1. **Todo contra el nulo físico exacto** (`nulo_fisico.generar_lotes`): ningún p-valor viene de asintóticas de bits i.i.d.
2. **Estadísticos primarios pre-especificados** (12): solo ellos forman la familia BH que decide el estado; el resto de estadísticos de cada módulo son *descriptivos* (se muestran, no cuentan como hallazgo).
3. **Estados**: `DESCARTADA`, `EXPLORATORIA_PENDIENTE`, `INESTABLE`, `CONFIRMADA_PROSPECTIVA`. Nada es confirmado sin sorteos posteriores a `concurso_registro`.
4. **Aislamiento de fallos**: un módulo que falla se reporta en `errores` y los demás continúan (probado).
5. **Opcionales con fallback nativo**: ripser→H0/H1 nativo; ruptures→DP RBF nativa; river→ADWIN/PH nativos; pymc→Beta-Binomial exacto; pandera→validador nativo; pyarrow→CSV.gz; torch→GraphSAGE lineal.
6. **Lenguaje**: "evidencia de desviación respecto al mecanismo nulo bajo estas pruebas y periodos"; nunca fraude, nunca predicción.

## Las 5 preguntas y dónde se responden
| # | Pregunta | Fuente |
|---|---|---|
| 1 | ¿Compatibles con el mecanismo físico? | pruebas primarias de módulos + motor (hipótesis totales examinadas) |
| 2 | ¿Sesgo persistente en números/posiciones/máquinas/épocas/sesiones? | motor (frecuencia, ventana, par, sesión×número), scan, Bayes jerárquico |
| 3 | ¿Sobreviven a multiplicidad y calibración? | FWER (minP) del motor + BH sobre primarias; estabilidad entre mitades |
| 4 | ¿Se reproducen prospectivamente? | `evaluar_prospectivas` (un contraste unilateral prefijado, Bonferroni sobre pendientes, n≥100) |
| 5 | ¿Ventaja fuera de muestra frente a uniforme sin reemplazo? | walk-forward anidado, ganancia marginal **y** conjunta, IC95 estacionario |
