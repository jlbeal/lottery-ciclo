#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
forensic_hypothesis_lab.py - Laboratorio de hipótesis alternativas (LOTTERY 5.0, Fase 3).

Para CADA hallazgo (un suceso binario por sorteo: "la bola k sale", "el par a-b sale junto") el laboratorio:
  1. le asigna un identificador único (hash del juego, tipo, descripción y huella de los datos) y registra la hipótesis principal;
  2. genera las explicaciones alternativas relevantes: azar (nulo exacto), sesgo individual de la bola/evento, efecto de la máquina,
     efecto del conjunto de bolas, cambio histórico de reglas, cambio de procedimiento (cambio de régimen en un tiempo desconocido);
  3. declara qué registros/variables permitirían distinguirlas y cuáles faltan (una hipótesis sin registro NO se evalúa, no se inventa);
  4. ajusta un modelo de Bernoulli por hipótesis, compara con BIC (pesos de modelo) Y con verosimilitud fuera de muestra (validación en
     datos independientes), y NUNCA elige por valor p: el p de la razón de verosimilitud vs. el nulo (bootstrap paramétrico) es solo evidencia
     contra el azar;
  5. cuantifica la identificabilidad por simulación (matriz de confusión: si el mecanismo verdadero fuera X, ¿el procedimiento elegiría X?),
     detecta factores confundidos (V de Cramér/anidamiento de las particiones) y casos NO IDENTIFICABLES;
  6. diseña la prueba de discriminación (datos adicionales y N necesario aproximado) y escribe un informe individual con conclusiones
     limitadas a lo que los datos permiten.
Asociación != causalidad; ninguna conclusión afirma fraude ni manipulación.
"""
import hashlib
import json
import time

import numpy as np
import pandas as pd

import games_spec as gs
import atribucion_sesgo as ab

HIPOTESIS = ("azar", "sesgo_individual", "maquina", "conjunto", "reglas", "procedimiento")
ETIQUETA = {"azar": "Fluctuación aleatoria (nulo exacto)", "sesgo_individual": "Sesgo individual persistente del suceso",
            "maquina": "Efecto de la máquina", "conjunto": "Efecto del conjunto de bolas",
            "reglas": "Cambio histórico de reglas", "procedimiento": "Cambio de procedimiento (cambio de régimen)"}
REQUIERE = {"azar": "ninguno", "sesgo_individual": "mediciones físicas de la bola (mediciones_bolas.csv) para corroborar",
            "maquina": "registro de máquinas por concurso (maquinas.csv)", "conjunto": "registro de conjuntos de bolas por concurso (conjuntos_bolas.csv)",
            "reglas": "sorteos de ambas eras de reglas y fechas oficiales del cambio", "procedimiento": "bitácora de cambios de procedimiento/mantenimiento con fecha"}
_EPS = 1e-6


# ----------------------------------------------------------------------------------------------
# Modelos de Bernoulli
# ----------------------------------------------------------------------------------------------
def _ll(x, p):
    p = np.clip(p, _EPS, 1 - _EPS)
    return float(np.sum(x * np.log(p) + (1 - x) * np.log(1 - p)))


def _ll_vec(x, p):
    p = np.clip(p, _EPS, 1 - _EPS)
    return x * np.log(p) + (1 - x) * np.log(1 - p)


def _ajustar_particion(x, etiquetas):
    """p por nivel (MLE). -> vector p_t por sorteo y nº de parámetros."""
    et = pd.Series(etiquetas).astype(str).to_numpy()
    p = np.empty(len(x))
    for n in np.unique(et):
        m = et == n
        p[m] = x[m].mean()
    return p, len(np.unique(et))


def _ajustar_cambio(x, minseg=20):
    """Cambio de régimen en τ desconocido (1 punto): máxima verosimilitud sobre τ. -> p_t, nº de parámetros (p1, p2, τ = 3), τ."""
    N = len(x)
    if N < 2 * minseg:
        return None
    c = np.cumsum(x)
    tau = np.arange(minseg, N - minseg + 1)
    p1 = c[tau - 1] / tau
    p2 = (c[-1] - c[tau - 1]) / (N - tau)
    ll = tau * (p1 * np.log(np.clip(p1, _EPS, 1)) + (1 - p1) * np.log(np.clip(1 - p1, _EPS, 1))) + \
        (N - tau) * (p2 * np.log(np.clip(p2, _EPS, 1)) + (1 - p2) * np.log(np.clip(1 - p2, _EPS, 1)))
    i = int(np.argmax(ll))
    t = int(tau[i])
    p = np.where(np.arange(N) < t, p1[i], p2[i])
    return p, 3, t


def ajustar_modelos(x, p0, particiones, minseg=20):
    """
    Ajusta todos los modelos evaluables. `particiones`: {"maquina": etiquetas|None, "conjunto": ..., "reglas": ...}. -> dict
    nombre -> {"p": p_t, "k": parámetros, "ll", "bic", "aic", "tau"?}. Un modelo sin partición válida (≤1 nivel) NO se incluye.
    """
    N = len(x)
    out = {"azar": {"p": np.full(N, p0), "k": 0}}
    out["sesgo_individual"] = {"p": np.full(N, x.mean()), "k": 1}
    for nom in ("maquina", "conjunto", "reglas"):
        et = particiones.get(nom)
        if et is None:
            continue
        if len(pd.unique(pd.Series(et).astype(str))) < 2:
            continue
        p, k = _ajustar_particion(x, et)
        out[nom] = {"p": p, "k": k}
    ch = _ajustar_cambio(x, minseg)
    if ch is not None:
        out["procedimiento"] = {"p": ch[0], "k": ch[1], "tau": ch[2]}
    for m in out.values():
        m["ll"] = _ll(x, m["p"])
        m["bic"] = -2 * m["ll"] + m["k"] * np.log(N)
        m["aic"] = -2 * m["ll"] + 2 * m["k"]
    return out


def pesos_bic(modelos):
    nom = list(modelos)
    b = np.array([modelos[n]["bic"] for n in nom])
    w = np.exp(-(b - b.min()) / 2)
    w /= w.sum()
    return dict(zip(nom, w))


def seleccionar(x, p0, particiones, minseg=20):
    m = ajustar_modelos(x, p0, particiones, minseg)
    w = pesos_bic(m)
    return max(w, key=w.get), w, m


# ----------------------------------------------------------------------------------------------
# Identificabilidad y confusión
# ----------------------------------------------------------------------------------------------
def confusion_factores(particiones, minn=30, vmax=0.95):
    """Pares de factores no separables: V de Cramér >= vmax o anidamiento (misma lógica que atribucion_sesgo)."""
    out = []
    nombres = [n for n, v in particiones.items() if v is not None]
    for i, a in enumerate(nombres):
        for b in nombres[i + 1:]:
            sa, sb = pd.Series(particiones[a]).astype(str), pd.Series(particiones[b]).astype(str)
            if len(sa) < 2 * minn:
                continue
            v = ab.cramer_v(sa, sb)
            anid = ab.anidamiento(sa, sb)
            if v >= vmax or (anid and v >= 0.8):
                out.append({"a": a, "b": b, "V_cramer": round(v, 3), "anidado": anid})
    return out


def _simular(modelo_p, etiquetas_n, rng):
    return (rng.random(len(modelo_p)) < np.clip(modelo_p, _EPS, 1 - _EPS)).astype(float)


def matriz_confusion(x, p0, particiones, modelos, R=60, seed=0, minseg=20, umbral_peso=0.05):
    """
    Para cada hipótesis plausible (peso BIC >= umbral o la elegida) simula R historiales DESDE su modelo ajustado y repite la selección.
    Devuelve filas {verdadero, elegido_como: {...}, P_correcta}. Una P_correcta baja = el mecanismo no es recuperable con estos datos.
    """
    rng = np.random.default_rng(seed)
    w = pesos_bic(modelos)
    cand = [n for n in modelos if w[n] >= umbral_peso or n == max(w, key=w.get)]
    filas = []
    for n in cand:
        cuenta = {}
        for _ in range(R):
            xs = _simular(modelos[n]["p"], None, rng)
            e, _, _ = seleccionar(xs, p0, particiones, minseg)
            cuenta[e] = cuenta.get(e, 0) + 1
        filas.append({"verdadero": n, "elegido_como": {k: v / R for k, v in sorted(cuenta.items())}, "P_correcta": cuenta.get(n, 0) / R, "R": R})
    return filas


def n_necesario(x, p0, particiones, modelos, elegido, multiplos=(1, 2, 4), R=40, seed=0, objetivo=0.8, minseg=20):
    """N aproximado para recuperar el mecanismo elegido con P(correcta) >= objetivo (re-teselando las etiquetas)."""
    rng = np.random.default_rng(seed)
    N = len(x)
    res = []
    for mlt in multiplos:
        idx = np.tile(np.arange(N), mlt)
        parts = {k: (None if v is None else np.asarray(v)[idx]) for k, v in particiones.items()}
        p = modelos[elegido]["p"][idx]
        ok = sum(seleccionar(_simular(p, None, rng), p0, parts, minseg)[0] == elegido for _ in range(R))
        res.append({"multiplo": mlt, "N": N * mlt, "P_correcta": ok / R})
        if ok / R >= objetivo:
            return {"N_necesario": N * mlt, "curva": res, "objetivo": objetivo}
    return {"N_necesario": None, "curva": res, "objetivo": objetivo, "nota": f"no se alcanza P={objetivo} ni con {multiplos[-1]}x los datos actuales"}


# ----------------------------------------------------------------------------------------------
# Validación independiente y estabilidad
# ----------------------------------------------------------------------------------------------
def validacion_fuera_de_muestra(x, p0, particiones, frac=0.6, minseg=20):
    """Ajusta en el primer `frac` y evalúa la log-verosimilitud en el resto. Ganancia vs azar por modelo (total y z)."""
    N = len(x)
    c = int(N * frac)
    tr, te = slice(0, c), slice(c, N)
    parts_tr = {k: (None if v is None else np.asarray(v)[tr]) for k, v in particiones.items()}
    m = ajustar_modelos(x[tr], p0, parts_tr, minseg)
    base = _ll_vec(x[te], np.full(N - c, p0))
    out = {}
    for n, mod in m.items():
        if n == "azar":
            continue
        if n == "sesgo_individual":
            p = np.full(N - c, x[tr].mean())
        elif n == "procedimiento":
            p = np.full(N - c, mod["p"][-1])
        else:
            et = np.asarray(particiones[n]).astype(str)
            med = {l: x[tr][et[tr] == l].mean() for l in np.unique(et[tr])}
            glob = x[tr].mean()
            p = np.array([med.get(l, glob) for l in et[te]])
        d = _ll_vec(x[te], p) - base
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
        out[n] = {"ganancia_ll": float(d.sum()), "z": float(d.mean() / se) if se and se > 0 else float("nan"), "n_test": int(N - c),
                  "replica": bool(d.sum() > 0 and se and d.mean() / se > 1.645)}
    return out


def estabilidad_seleccion(x, p0, particiones, B=100, seed=0, minseg=20):
    """Bootstrap de sorteos: proporción de remuestras donde cada hipótesis resulta la mejor por BIC (incertidumbre de la elección)."""
    rng = np.random.default_rng(seed)
    N = len(x)
    cuenta = {}
    for _ in range(B):
        i = rng.integers(0, N, N)
        parts = {k: (None if v is None else np.asarray(v)[i]) for k, v in particiones.items()}
        e, _, _ = seleccionar(x[i], p0, parts, minseg)
        cuenta[e] = cuenta.get(e, 0) + 1
    return {k: v / B for k, v in sorted(cuenta.items(), key=lambda t: -t[1])}


def p_lr_vs_azar(x, p0, mejor, B=199, seed=0, minseg=20):
    """Evidencia contra el azar (NO criterio de selección): p por bootstrap paramétrico bajo el nulo de la ganancia de BIC de la mejor."""
    if mejor["k"] == 0:
        return None
    rng = np.random.default_rng(seed)
    N = len(x)
    obs = _ll(x, mejor["p"]) - _ll(x, np.full(N, p0))
    k = 0
    for _ in range(B):
        xs = (rng.random(N) < p0).astype(float)
        mm = ajustar_modelos(xs, p0, {}, minseg)
        mx = max(mm[n]["ll"] - _ll(xs, np.full(N, p0)) for n in mm if n != "azar")
        k += mx >= obs
    return float((k + 1) / (B + 1))


# ----------------------------------------------------------------------------------------------
# Particiones y evento
# ----------------------------------------------------------------------------------------------
def p0_evento(sp, tipo):
    sp = gs.spec(sp)
    if tipo == "par" and sp.tipo == "subset":
        return sp.n * (sp.n - 1) / (sp.V * (sp.V - 1))
    return sp.p0


def particiones_de(draws, sp, registros=None):
    """{"maquina","conjunto"} desde los registros (None si faltan; los concursos fuera de todo intervalo -> 'sin_registro'); "reglas" por era."""
    sp = gs.spec(sp)
    registros = registros or {}
    d = draws.reset_index(drop=True)
    out = {"maquina": None, "conjunto": None, "reglas": None}
    for nom in ("maquina", "conjunto"):
        reg = registros.get(nom)
        if reg is not None:
            s = ab.asignar_intervalos(d["concurso"].to_numpy(), reg)
            out[nom] = s.where(s.notna(), "sin_registro").astype(str).to_numpy()
    era = np.where(d["concurso"].to_numpy() < sp.min_concurso, "previas", "vigente")
    if len(np.unique(era)) > 1:
        out["reglas"] = era
    return out


def id_hallazgo(juego, tipo, descripcion, draws):
    h = hashlib.sha256(f"{juego}|{tipo}|{descripcion}|{len(draws)}|{int(draws['concurso'].min())}|{int(draws['concurso'].max())}".encode()).hexdigest()
    return "H-" + h[:12]


# ----------------------------------------------------------------------------------------------
# Investigación de UN hallazgo
# ----------------------------------------------------------------------------------------------
def _nec_info(modelos, w, elegido, conf, discrim, particiones):
    n = []
    faltan = [h for h in ("maquina", "conjunto", "reglas") if h not in modelos]
    for h in faltan:
        n.append(f"{ETIQUETA[h]}: NO evaluable; falta {REQUIERE[h]}.")
    for c in conf:
        n.append(f"{c['a']} y {c['b']} están confundidos (V={c['V_cramer']}, anidado={c['anidado']}): hacen falta sorteos donde varíen de forma "
                 "independiente (p. ej. cambios de conjunto sin cambio de máquina) o mediciones físicas directas.")
    if "sesgo_individual" in modelos and any(h in modelos for h in ("maquina", "conjunto")):
        n.append("Distinguir sesgo de la bola de efecto de conjunto: masa/diámetro de cada bola por conjunto (mediciones_bolas.csv).")
    if "procedimiento" in modelos:
        n.append("Distinguir cambio de procedimiento de un efecto de máquina/conjunto: bitácora con fechas de mantenimiento y cambios de equipo.")
    nn = discrim.get("N_necesario")
    n.append("Datos adicionales: " + (f"≈{nn} sorteos en total para recuperar el mecanismo con P≥{discrim['objetivo']}." if nn else
                                      "más de 4x los sorteos actuales para recuperar el mecanismo con P≥0.8 (efecto demasiado pequeño)."))
    return n


def investigar_hallazgo(draws, sp, tipo, nombre, registros=None, seed=0, B_boot=100, R_conf=60, run_id="", alpha=0.05, minseg=20):
    """Informe estructurado de un hallazgo. `tipo`/`nombre` como en el motor: frecuencia[k] | par[a,b]."""
    sp = gs.spec(sp)
    ev = ab.evento_de_hipotesis(draws, sp, tipo, nombre)
    if ev is None:
        return {"id": id_hallazgo(sp.clave, tipo, nombre, draws), "hallazgo": nombre, "tipo": tipo, "estado": "NO_EVALUABLE",
                "motivo": f"el tipo '{tipo}' no define un suceso binario único por sorteo", "run_id": run_id}
    x = np.asarray(ev, float)
    p0 = p0_evento(sp, tipo)
    parts = particiones_de(draws, sp, registros)
    modelos = ajustar_modelos(x, p0, parts, minseg)
    w = pesos_bic(modelos)
    elegido = max(w, key=w.get)
    conf = confusion_factores({k: v for k, v in parts.items() if v is not None and k in modelos})
    mc = matriz_confusion(x, p0, parts, modelos, R=R_conf, seed=seed, minseg=minseg)
    disc = n_necesario(x, p0, parts, modelos, elegido, seed=seed, minseg=minseg) if elegido != "azar" else {"N_necesario": None, "objetivo": 0.8, "curva": []}
    oos = validacion_fuera_de_muestra(x, p0, parts, minseg=minseg)
    est = estabilidad_seleccion(x, p0, parts, B=B_boot, seed=seed, minseg=minseg)
    p_azar = p_lr_vs_azar(x, p0, modelos[elegido], seed=seed, minseg=minseg)
    pc_elegida = next((f["P_correcta"] for f in mc if f["verdadero"] == elegido), None)
    # --- conclusión: se limita a lo identificable
    conf_con_elegida = [c for c in conf if elegido in (c["a"], c["b"])]
    conf_top = [c for c in conf if w.get(c["a"], 0) >= 0.2 and w.get(c["b"], 0) >= 0.2]
    if conf_top and w.get("azar", 0) < 0.5:
        c0 = conf_top[0]
        nivel, txt = "NO_IDENTIFICABLE", (f"Hay desviación respecto al azar, pero '{ETIQUETA[c0['a']]}' y '{ETIQUETA[c0['b']]}' están confundidos "
                                         f"(V={c0['V_cramer']}, anidado={c0['anidado']}) y explican los datos igual de bien: no se puede separar su efecto.")
    elif elegido == "azar" or w[elegido] < 0.5:
        nivel, txt = "COMPATIBLE_CON_AZAR_O_INDETERMINADO", ("Los datos no permiten preferir con claridad ninguna explicación distinta del azar "
                                                              f"(peso BIC de la mejor: {w[elegido]:.2f}).")
    elif conf_con_elegida:
        otro = conf_con_elegida[0]["b"] if conf_con_elegida[0]["a"] == elegido else conf_con_elegida[0]["a"]
        nivel, txt = "NO_IDENTIFICABLE", (f"Hay desviación respecto al azar compatible con '{ETIQUETA[elegido]}', pero el factor está confundido con "
                                         f"'{ETIQUETA.get(otro, otro)}': los datos no permiten separarlos.")
    elif oos.get(elegido, {}).get("replica") is False:
        nivel, txt = "NO_REPLICADO_FUERA_DE_MUESTRA", (f"'{ETIQUETA[elegido]}' gana por BIC en la muestra completa pero no mejora al azar en datos "
                                                       "no usados para ajustarlo: conclusión provisional.")
    elif pc_elegida is not None and pc_elegida < 0.6:
        nivel, txt = "CANDIDATO_POCO_DISCRIMINABLE", (f"'{ETIQUETA[elegido]}' es la mejor explicación, pero si fuera cierta solo se recuperaría "
                                                     f"con probabilidad {pc_elegida:.2f}: potencia de discriminación insuficiente.")
    else:
        nivel, txt = "EXPLICACION_CANDIDATA", (f"'{ETIQUETA[elegido]}' es la explicación mejor respaldada entre las evaluables (peso BIC {w[elegido]:.2f}, "
                                              f"replicada fuera de muestra, P(recuperarla)={pc_elegida if pc_elegida is not None else float('nan'):.2f}). "
                                              "Es una asociación observacional, no una demostración de causa.")
    hip = []
    for h in HIPOTESIS:
        if h in modelos:
            m = modelos[h]
            hip.append({"hipotesis": h, "etiqueta": ETIQUETA[h], "evaluable": True, "parametros": m["k"], "logL": m["ll"], "BIC": m["bic"],
                        "peso_BIC": w[h], "estabilidad_bootstrap": est.get(h, 0.0), "fuera_de_muestra": oos.get(h),
                        **({"tau": m["tau"]} if "tau" in m else {})})
        else:
            hip.append({"hipotesis": h, "etiqueta": ETIQUETA[h], "evaluable": False, "motivo": f"falta {REQUIERE[h]}"})
    res = {"id": id_hallazgo(sp.clave, tipo, nombre, draws), "run_id": run_id, "juego": sp.clave, "hallazgo": nombre, "tipo": tipo, "estado": "EVALUADO",
           "N": int(len(x)), "frecuencia_observada": float(x.mean()), "frecuencia_esperada": float(p0),
           "hipotesis_principal": f"El suceso {nombre} ocurre con una probabilidad distinta de la del nulo físico ({p0:.4f}).",
           "hipotesis": hip, "elegida_por_BIC": elegido, "confundidos": conf, "matriz_confusion": mc, "discriminacion": disc,
           "p_contra_azar_de_la_mejor": p_azar, "nivel": nivel, "conclusion": txt,
           "informacion_adicional": _nec_info(modelos, w, elegido, conf, disc, parts),
           "criterio": "selección por BIC + validación fuera de muestra + identificabilidad; el valor p solo mide evidencia contra el azar."}
    res["informe_md"] = informe_hallazgo(res)
    return res


def informe_hallazgo(r):
    import clasificacion_forense as cl
    if r["estado"] != "EVALUADO":
        return f"# Hallazgo {r['id']} — {r['hallazgo']}\n\nNo evaluable: {r['motivo']}.\n"
    M = [f"# Hallazgo {r['id']} — {r['juego']} · {r['hallazgo']}\n",
         f"Run `{r['run_id']}` · N={r['N']} · frecuencia observada {r['frecuencia_observada']:.4f} vs esperada {r['frecuencia_esperada']:.4f}\n",
         "> " + cl.FRASE_REGLA + "\n", f"**Hipótesis principal:** {r['hipotesis_principal']}\n", f"**Conclusión ({r['nivel']}):** {r['conclusion']}\n",
         "## Explicaciones alternativas\n", "| hipótesis | evaluable | parámetros | peso BIC | estabilidad (bootstrap) | ganancia fuera de muestra | réplica |",
         "|---|---|---:|---:|---:|---:|---|"]
    for h in r["hipotesis"]:
        if not h["evaluable"]:
            M.append(f"| {h['etiqueta']} | no ({h['motivo']}) | | | | | |")
        else:
            o = h.get("fuera_de_muestra") or {}
            M.append(f"| {h['etiqueta']} | sí | {h['parametros']} | {h['peso_BIC']:.3f} | {h['estabilidad_bootstrap']:.2f} | "
                     f"{o.get('ganancia_ll', float('nan')):.2f} | {o.get('replica', '—')} |")
    M.append("\n## Identificabilidad (simulación desde cada mecanismo)\n")
    for f in r["matriz_confusion"]:
        M.append(f"- Si el mecanismo fuera **{f['verdadero']}**, se elegiría: " + ", ".join(f"{k} {v:.2f}" for k, v in f["elegido_como"].items()) + f" (R={f['R']}).")
    if r["confundidos"]:
        M.append("- Factores confundidos: " + "; ".join(f"{c['a']}~{c['b']} (V={c['V_cramer']})" for c in r["confundidos"]) + ".")
    M.append("\n## Qué información adicional se necesita\n" + "\n".join(f"- {t}" for t in r["informacion_adicional"]))
    if r["p_contra_azar_de_la_mejor"] is not None:
        M.append(f"\n*Evidencia contra el azar (no es el criterio de selección): p={r['p_contra_azar_de_la_mejor']:.3g} (bootstrap paramétrico, máximo sobre modelos).*")
    M.append("\n" + r["criterio"] + " Evidencia de desviación respecto al mecanismo nulo bajo estas pruebas y periodos.")
    return "\n".join(M)


# ----------------------------------------------------------------------------------------------
# Orquestación sobre el motor de hipótesis
# ----------------------------------------------------------------------------------------------
def investigar_candidatos(draws, sp, tabla_motor, registros=None, max_hallazgos=5, seed=0, run_id="", db=None, **kw):
    """Un informe independiente por cada candidato no descartado (los de menor p primero). Guarda en SQLite si `db`."""
    out = []
    if tabla_motor is None or not len(tabla_motor):
        return out
    t = tabla_motor[tabla_motor["estado"] != "DESCARTADA"].sort_values("p_analitico").head(max_hallazgos)
    for _, r in t.iterrows():
        res = investigar_hallazgo(draws, sp, r["tipo"], str(r["hipotesis"]), registros, seed=seed, run_id=run_id, **kw)
        out.append(res)
        if db:
            guardar(db, res)
    if db:
        try:
            import audit_db
            audit_db.registrar_paso(run_id or "sin-run", gs.spec(sp).clave, "hypothesis_lab", "COMPLETA", None, f"{len(out)} hallazgos", ruta=db)
        except Exception:
            pass
    return out


def guardar(db, res):
    import audit_db
    with audit_db.conectar(db) as con:
        con.execute("INSERT OR REPLACE INTO hipotesis_alternativas(hallazgo_id,run_id,ts,juego,hallazgo,nivel,resumen_json,informe_md) VALUES(?,?,?,?,?,?,?,?)",
                    (res["id"], res.get("run_id", ""), audit_db._ts(), res.get("juego", ""), res["hallazgo"], res.get("nivel", res["estado"]),
                     json.dumps({k: v for k, v in res.items() if k != "informe_md"}, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                     res["informe_md"]))
