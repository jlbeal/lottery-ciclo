# Guía de experimentos

## Signal Discovery
```powershell
python lottery_master.py --signal_discovery --juegos Chispazo          # B=300 (config.yaml)
python lottery_master.py --signal_discovery --modo_tesis                # B=700: resolución suficiente para BH sobre 12 primarias
```
Salida: 5 preguntas con veredicto, `resultados/signal_discovery/<juego>_hallazgos.csv`, hipótesis y experimentos en SQLite.
En la UI: pestaña **🔬 Signal Discovery 3.0** (Rápido B=60 solo explora; Estándar B=300; Tesis B=700).

**Regla de resolución:** con B réplicas el menor p posible es 1/(B+1). Con 12 estadísticos primarios hace falta p ≤ 0.05/12 ≈ 0.0042 → B ≥ 240. El sistema lo advierte cuando B es insuficiente.

## Reevaluación prospectiva
Las hipótesis exploratorias solo cambian a `CONFIRMADA_PROSPECTIVA` con ≥100 sorteos posteriores a su registro (botón "🔁 Reevaluar pendientes" o `SignalDiscoveryEngine.evaluar_prospectivas`).

## GNN opt-in
`signal_discovery: {gnn: true}` añade GraphSAGE a la ventaja fuera de muestra. En otro uso: `gnn_temporal.registrar()` lo mete en `modelos_conjunto.catalogo`; `desregistrar()` lo quita.

## Benchmarks
`python benchmark_3_0.py` regenera `docs/benchmark_3_0.json` (tiempos, control negativo, potencia, ventaja OOS).

## Laboratorio experimental (aislado)
`experimental_lab.simular_tombola(...)` y `qrng_enteros(...)`. No lo importa ningún módulo principal; la tómbola es ilustrativa y no está calibrada con mediciones físicas.
