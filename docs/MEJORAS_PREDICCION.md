# Mejoras propuestas para predicción, economía y seguimiento

Corte de referencia: `2026-12-22` (`bd3712d`).

## Estado real actual
- **Ciclo sellado:** `0` modelos con `q_BH < 0.05` (mínimo `q_BH = 0.670`). En `Tris` (`n = 159/1113`), `control_uniforme` (`1.20×`) supera a los 5 modelos (`<= 0.96×`). En `Chispazo` (`n = 64/485`, `Hawkes 1.14×`), `Gana-Gato` (`14/310`), `Melate` (`14/781`), `Revancha` (`14/781`), `Revanchita` (`14/781`) y `Melate-Retro` (`9/493`) todo sigue dentro del ruido esperado.
- **Billetes:** muestra inicial (`mayor 4/100`, `zodiaco 3/100`, `superior 2/100`), mínimo `q_BH = 0.71`, sin evidencia sobre el azar. `zodiaco1772` fue reprogramado oficialmente al `2027-01-10`.
- **Auditoría histórica (`capa4` y `forense_4_0`):** ganancia de información `IG <= 0.0005` bits/sorteo y `0/12` estadísticos primarios tras BH.

## Cambios aplicados y backlog

1. **Corregir sobreajuste de `Ridge#s0` *(IMPLEMENTADO)*:**
   - `RidgeCV(alphas=(2e3, 1e4, 5e4, 2e5, 1e6, 5e6))` en `models_forensic.py` y reentrenamiento de los 7 `Ridge.joblib`; reduce la penalización `delta_ll` en walk-forward ~18×–30× manteniendo `.coef_` y detección de sesgos reales.

2. **Evaluar en backtest antes de cambiar el protocolo sellado *(HABILITADO)*:**
   - Añadida bandera `--ventana N` en `lottery_master.py` para probar ventanas cortas (ej. `200–400` sorteos) o `conjunto: todos` + `features_avanzadas` en GPU **para los 7 juegos** sin tocar `config.yaml`:
     `python lottery_master.py --reentrenar --ventana 300 --features_avanzadas`
   - **Regla:** no modificar `ciclo_sellado.modelos` hasta observar `IG > 0` consistente en los 5 bloques OOS de `--capa4`.

3. **No tocar el protocolo actual en `Chispazo` y `Tris` todavía *(RESPETADO)*:**
   - `ciclo_sellado.modelos` permanece intacto para no partir el `protocolo_sha` mientras `Tris` (~5/día, ~6.2 m restantes) y `Chispazo` (~2/día, ~6.9 m restantes) acumulan hacia los `485–1113` sorteos necesarios.

4. **Economía / Capa 5 con pozos automáticos y ventas reales *(IMPLEMENTADO)*:**
   - `economia.actualizar_pozos_vigentes` (`--actualizar_pozos`, ejecutado automáticamente en `--economia` salvo con `--sin_auto_actualizar`) actualiza `Data/pozos_vigentes.json` desde `loterianacional.gob.mx` (`Melate-Retro`, `Gana-Gato` y `Chispazo` con ventas reales estimadas desde 4to lugar: ~254k boletos).
   - `economia.ventas_estimadas_ganadores` estima ventas reales de `Melate` (~993k), `Revancha` (~868k) y `Melate-Retro` (~720k) desde `Data/ganadores_canonico.csv` como respaldo entre `pozos_vigentes.json` y el supuesto fijo de `3M`.
   - `economia.estado_pozos_vigentes` alerta si algún pozo tiene >7 días sin actualizar.
   - Recalibrar periodicamente con `python lottery_master.py --ganadores --aplicar_pesos` cuando existan nuevos datos de ganadores.

5. **Reporte diario visual por Telegram y recordatorio GPU *(IMPLEMENTADO)*:**
   - Nuevo módulo `reporte_telegram.py` (`--reporte_telegram`), integrado con `if: always()` en `.github/workflows/ciclo_sellado.yml` y `ciclo_sellado.ps1`.
   - Formato compacto con barras de progreso, iconos de estado, orden por `%` de avance, plazo estimado y recordatorio GPU para los 7 juegos (`gpu_cada_dias: 14` o `gpu_sorteos_umbral: 100` en `config.yaml`).

## Siguientes mejoras opcionales (pendientes)
- **Evitar spam en Telegram:** añadir modo opcional `telegram.solo_si_cambios: true` para no enviar 5 mensajes iguales si corren los 5 crons diarios sin sorteos ni errores nuevos.
- **Bajar crecimiento de `auditoria_ejecuciones.db`:** no commitear la DB cuando la corrida del bot no haya agregado sorteos, sellos ni evaluaciones nuevas.
- **Actualizar acciones de GitHub:** migrar `checkout@v4`, `setup-python@v5`, `upload-artifact@v4` cuando GitHub retire el runtime Node.js 20.
