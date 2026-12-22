# Mejoras propuestas para predicción, economía y seguimiento

Corte de referencia: `2026-12-22`.

## Estado real actual
- **Ciclo sellado:** `0` modelos con `q_BH < 0.05`. En `Tris` (`n = 149+`), `control_uniforme` supera a los 5 modelos; en `Chispazo`, `Melate`, `Melate-Retro`, `Revancha`, `Revanchita` y `Gana-Gato` todo sigue dentro del ruido esperado.
- **Billetes:** muestra inicial (`mayor n=4`, `superior n=2`, `zodiaco n=3`), mínimo `q_BH = 0.709`, sin evidencia sobre el azar.
- **Auditoría histórica (`capa4` y `forense_4_0`):** ganancia de información `IG <= 0.0005` bits/sorteo y `0/12` estadísticos primarios tras BH.

## Backlog y cambios aplicados

1. **Corregir sobreajuste de `Ridge#s0` *(IMPLEMENTADO)*:**
   - `RidgeCV(alphas=(2e3, 1e4, 5e4, 2e5, 1e6, 5e6))` en `models_forensic.py`; reduce la penalización `delta_ll` en walk-forward ~18×–30× manteniendo `.coef_` y detección de sesgos reales.

2. **Evaluar en backtest antes de cambiar el protocolo sellado *(HABILITADO CON `--ventana`)*:**
   - Añadido `--ventana N` en `lottery_master.py` para probar ventanas cortas (ej. `200–400` sorteos) o `conjunto: todos` + `features_avanzadas` en GPU sin tocar `config.yaml`:
     `python lottery_master.py --reentrenar --ventana 300 --features_avanzadas --juegos Chispazo Tris`
   - **Regla:** no modificar `ciclo_sellado.modelos` hasta observar `IG > 0` consistente en los 5 bloques OOS de `--capa4`.

3. **No tocar el protocolo actual en `Chispazo` y `Tris` todavía *(RESPETADO)*:**
   - `ciclo_sellado.modelos` permanece intacto para no partir el `protocolo_sha` mientras `Tris` (~5/día) y `Chispazo` (~2/día) acumulan hacia los `485–1113` sorteos necesarios.

4. **Economía / Capa 5 con ventas reales y alerta de pozos *(IMPLEMENTADO)*:**
   - `economia.py` ahora estima `otros_boletos` reales desde `Data/ganadores_canonico.csv` (`ventas_estimadas_ganadores`: ~993k Melate, ~868k Revancha, ~720k Retro) cuando no se pasan por CLI ni `pozos_vigentes.json`, y `estado_pozos_vigentes` avisa si `Data/pozos_vigentes.json` está vencido (>7 días).
   - Recalibrar periodicamente con `python lottery_master.py --ganadores --aplicar_pesos` cuando existan nuevos datos de ganadores.

5. **Reporte diario por Telegram y recordatorio GPU *(IMPLEMENTADO)*:**
   - Nuevo módulo `reporte_telegram.py` (`--reporte_telegram`), integrado al final de `.github/workflows/ciclo_sellado.yml` y `ciclo_sellado.ps1`.
   - Reporta: juegos corridos y actividad del día, avance/muestra (`n/meta`), plazo estimado para potencia confiable y recordatorio de cuándo correr modelos en GPU (`gpu_cada_dias: 14` o `gpu_sorteos_umbral: 100` en `config.yaml`).
