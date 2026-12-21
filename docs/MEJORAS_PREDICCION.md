# Mejoras propuestas para predicción y retorno económico

Corte de referencia: corrida `#211` (`90b5854`, 2026-12-20).

## Estado real actual
- **Ciclo sellado:** `0` modelos con `q_BH < 0.05` (mínimo `q_BH = 0.696`). En `Tris` (`n = 149`), `control_uniforme` (`1.141×`, `p = 0.117`) supera a los 5 modelos (`0.913×–0.993×`). En `Chispazo` (`n = 60`, `Hawkes_Point#s0` `1.139×`), `Melate` (`n = 13`), `Melate-Retro` (`n = 9`), `Revancha` (`n = 13`), `Revanchita` (`n = 13`) y `Gana-Gato` (`n = 14`) todo sigue dentro del ruido esperado.
- **Billetes:** muestra inicial (`mayor n=4`, `superior n=2`, `zodiaco n=3`), mínimo `q_BH = 0.709`, sin evidencia sobre el azar.
- **Auditoría histórica (`capa4` y `forense_4_0`):** ganancia de información `IG <= 0.0005` bits/sorteo y `0/12` estadísticos primarios tras BH.

## Backlog de mejoras (priorizado)

1. **Corregir sobreajuste de `Ridge#s0` *(IMPLEMENTADO)*:**
   - **Problema:** En `evaluations` de SQLite, `Ridge#s0` tenía el peor `delta_ll` en los 7 juegos (`-0.007` a `-0.021` bits peor que la uniforme) porque `Ridge(alpha=2000.0)` sobre ~225 rasgos ruidosos produce probabilidades extremas.
   - **Solución:** Sustituir por `RidgeCV(alphas=(2e3, 1e4, 5e4, 2e5, 1e6, 5e6))` en `models_forensic.py` (mantiene `.coef_` para `extraer_importancias` y sensibilidad si existe sesgo real, pero contrae el ruido en ausencia de señal, reduciendo la penalización `delta_ll` ~18×–30× en walk-forward).

2. **Evaluar ventanas cortas y modelos del zoo en backtest antes de cambiar el protocolo sellado:**
   - Probar en local (`--capa4` / `--reentrenar` con GPU) ventanas más cortas (`200–400` sorteos) y `features_avanzadas: true` para verificar si algún cambio reciente de tómbola/esferas da `IG > 0` consistente en los 5 bloques OOS.
   - **Regla:** no modificar `ciclo_sellado.modelos` hasta tener mejora replicada en backtest, para no partir el `protocolo_sha` actual.

3. **Acumular potencia estadística en los juegos de alta frecuencia:**
   - `Tris` (~5 sorteos/día) y `Chispazo` (~2/día) son los únicos que alcanzan rápido los `~485–1113` sorteos necesarios para detectar un `+10 %` con 80 % de potencia. Mantener el protocolo congelado en ambos hasta reunir muestra suficiente.

4. **Optimizar valor esperado (+EV) real con Capa 5 / Economía:**
   - Aunque no cambia la probabilidad de acierto, evitar combinaciones populares sí aumenta el premio esperado en juegos parimutuel.
   - Mantener actualizado `Data/pozos_vigentes.json` (actualmente con pozo de `Chispazo` del `2026-11-22`), ajustar `otros_boletos` con ventas reales cuando estén disponibles y recalibrar periódicamente con `python lottery_master.py --ganadores --aplicar_pesos`.

5. **Limpieza opcional de historial de SQLite (`auditoria_ejecuciones.db`):**
   - Evitar que corridas idempotentes sin nuevos datos ni sellos sigan engordando el binario versionado en cada ejecución del cron.
