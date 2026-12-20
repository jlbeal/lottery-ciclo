# LOTTERY 5.0 — Instrucciones de operación y validaciones manuales

Última actualización: 2026-11-24. Todos los comandos se corren en PowerShell desde la carpeta del proyecto:

```powershell
cd "C:\Users\joeyl\Desktop\LotteryAi\Melate AI"
.\.venv\Scripts\Activate.ps1
```

> Los avisos de TensorFlow/oneDNN/absl al arrancar son inofensivos.

---

## 1. Qué corre solo (no hay que hacer nada)

| Qué | Cómo | Frecuencia |
|---|---|---|
| Ciclo sellado diario (7 juegos + billetes) | GitHub Actions `ciclo_sellado.yml`, disparado por cron-job.org (`5 6,23 * * *`, zona America/Mexico_City) y por el cron nativo de GitHub (poco confiable, llega tarde) | 2 veces al día (~06:05 y ~23:05) |
| Descarga de PDFs de Superior, Mayor y Zodiaco | Dentro del ciclo: `--ciclo_billete`, `--informe_billete`, `--auditoria_billete` | Cada ciclo |
| Evaluación de sellos contra el sorteo real | Dentro del ciclo | Cada ciclo |
| Economía (pozo vigente) | Dentro del ciclo (`--economia`) | Cada ciclo |

Los tres sorteos de billete **sí se actualizan solos** con sus PDF oficiales. El ciclo baja el PDF del siguiente sorteo; si todavía no existe, sella 10 números por método antes del sorteo (ex-ante). Cuando el PDF aparece, evalúa el sello. Un PDF cuyo encabezado no coincide con el número pedido **no se acepta**.

### Estado de los billetes al 2026-11-24 (según la base y los CSV del repo)

| Juego | Último sorteo en historial | Sellos | Observación |
|---|---|---|---|
| Zodiaco | 1769 (2026-11-22) | 1769 evaluado (5); 1770 sellado (5) | Normal |
| Mayor | 4036 (2026-11-17) | 4037 sellado (5) | Normal; se evalúa al publicarse el PDF 4037 |
| Superior | 2904 (2026-11-13) | ninguno pendiente | **Detenido**: el sitio devuelve un PDF genérico idéntico (mismo tamaño y contenido) para 2905 a 2910; el lector lo rechaza por encabezado distinto |

Superior se reanuda solo cuando el sitio publique el PDF real del 2905. No hay que correr nada. Para comprobarlo puedes abrir `https://www.loterianacional.gob.mx` y revisar si ya hay lista de premios del sorteo 2905; esta sesión no pudo verificarlo (sitio fuera de la lista permitida).

---

## 2. Validaciones manuales (laboratorio de falsos positivos)

Miden si los detectores están **calibrados** (tasa de falsos positivos bajo un nulo exacto). No dicen nada sobre sorteos reales. Resultados vigentes en `Data\validacion_detectores.json`.

### 2.1 Pruebas unitarias — cada vez que cambie el código, antes de subirlo

```powershell
python -m unittest discover -s tests
```

Duración de referencia: ~10 minutos. Todas deben pasar. Si aparece `FileNotFoundError` por el directorio de trabajo, vuelve a correr en una ventana nueva.

### 2.2 Batería ligera, 100 réplicas — mensual y tras tocar un detector

```powershell
python lottery_master.py --false_positive_lab --reps_lab 100 --B_lab 199 --nucleos 4
```

Salida: `resultados\false_positive_lab\`. Sirve de alarma rápida (¿algún ANTICONSERVADOR?).

### 2.3 Batería ligera, 300 réplicas — trimestral o antes de citar resultados en la tesis

```powershell
python lottery_master.py --false_positive_lab --reps_lab 300 --B_lab 199 --nucleos 4
```

Intervalos más estrechos. Última corrida: run `20261124-083454` (7 juegos calibrados, sin anticonservadores).

### 2.4 Detectores pesados (EVT, Ising, geometría, wavelet, TDA) — solo si cambias alguno

```powershell
python lottery_master.py --false_positive_lab --lab_detectores "evt,ising,geometria,wavelet,tda" --reps_lab 100 --B_lab 199 --nucleos 4
```

Salida: `resultados\false_positive_lab_pesado\`.

### 2.5 GNN — solo si cambias el modelo

```powershell
python lottery_master.py --false_positive_lab --lab_detectores gnn --reps_lab 100 --B_lab 199 --nucleos 3
```

Para limitar juegos añade `--juegos_lab "Chispazo"` (varios, separados por coma).

### Reglas

- Corre un laboratorio a la vez; no los lances en paralelo.
- No hagas `git pull` ni `git commit` mientras corre un laboratorio.
- Si algún módulo sale **ANTICONSERVADOR**, no uses sus hallazgos hasta recalibrarlo.
- `SIN_RESOLUCION` no es defecto del detector: sube `--B_lab`.
- `CONSERVADOR` en `ventaja_oos` / GNN es esperado: su criterio (IC95 de la ganancia > 0) casi nunca declara ventaja.
- Un intervalo ancho no prueba calibración; solo que no se detecta descalibración con esa potencia.

---

## 3. Calendario sugerido

| Cuándo | Qué |
|---|---|
| Cada semana | `git pull --rebase --autostash`; revisar en GitHub que el ciclo corrió 2 veces al día; revisar que el cronjob de cron-job.org siga habilitado |
| Cada mes | Batería ligera de 100 réplicas (2.2) |
| Cada trimestre | Batería de 300 réplicas (2.3) y pruebas unitarias (2.1) |
| Al cambiar código | Pruebas unitarias (2.1) y el laboratorio que corresponda (2.2 a 2.5) |
| Al cambiar el pozo de Chispazo o Tris | Editar `Data\pozos_vigentes.json` (la clave `fecha` indica a qué sorteo corresponde) |

---

## 4. Subir cambios a GitHub

```powershell
git pull --rebase --autostash
git add -A
git commit -m "descripcion del cambio"
git pull --rebase
git push
```

Si choca `registros/auditoria_ejecuciones.db` (el bot tiene los sellos reales):

```powershell
git checkout HEAD -- registros/auditoria_ejecuciones.db
git rebase --continue
git push
```

(Si dice que no hay rebase en curso, haz solo `git push`.)

Comprobar que el único workflow sea el ciclo:

```powershell
git ls-files .github/workflows
```

Debe aparecer solo `ciclo_sellado.yml`.

---

## 5. Si algo falla

| Síntoma | Qué hacer |
|---|---|
| No corrió el ciclo | Revisar cron-job.org (historial de ejecuciones; código 204 = disparo correcto) y la pestaña Actions de GitHub. Se puede lanzar a mano con "Run workflow" |
| cron-job.org responde 401 | El token del encabezado `Authorization` está mal o vencido; generar uno nuevo (nunca pegarlo en el chat) |
| `UnicodeEncodeError 'charmap'` con `Measure-Command` | El programa ya lo evita al arrancar; los resultados se guardan igual |
| Superior sin avance | Normal mientras el sitio no publique el PDF 2905 (ver sección 1) |

---

## 6. Qué significan los resultados (para no sobreinterpretar)

- "Sin evidencia" no demuestra ausencia de desviación; hay poca potencia con pocos sorteos.
- No concluir sobre los billetes antes de ~100 sorteos por juego.
- Los hallazgos se redactan como "evidencia de desviación respecto al mecanismo nulo bajo estas pruebas y periodos", nunca como fraude.
- La atribución a factores (periodo, sesión, día, máquina, conjunto) es asociación, no causalidad.
- Elegir la mejor ventana a posteriori infla los falsos positivos (Tris ×8.3 sobre α, Melate ×4.8); esos hallazgos son exploratorios.
