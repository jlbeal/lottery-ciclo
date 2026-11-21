#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ciclo_sellado.py — LOTTERY 5.0: ciclo de predicciones SELLADAS ex-ante y su evaluación estadística.

Cada vez que se corre:
  1. Evalúa los sellos pendientes cuyo sorteo ya está en el CSV (control_center.evaluar_sellos_pendientes).
  2. Para cada juego AL DÍA sella, ANTES del sorteo siguiente (último concurso del CSV + 1), UN boleto por método del protocolo:
       · cada modelo pre-registrado (boleto que ese modelo dejó como `predicción pendiente` para ese concurso; no se elige a posteriori);
       · un control uniforme (boleto aleatorio reproducible por semilla = SHA-256(semilla|juego|concurso)).
     Un método ya sellado para ese concurso no se vuelve a sellar (idempotente). Sellar = SHA-256 + marca UTC (control_center.sellar_pronostico),
     que además rechaza cualquier concurso cuyo resultado ya esté en el CSV.
  3. `informe` compara el desempeño real contra el azar con una prueba EXACTA bajo el nulo: con un boleto fijo, los aciertos de cada sorteo
     son Hipergeométricos (subset) o Binomiales (posicional) e independientes entre sorteos; p = (1+#{S_nulo >= S_obs})/(B+1) con S = suma de aciertos.
     BH entre los métodos-juego pre-registrados; los controles se reportan aparte como chequeo de calibración.

Límite honesto: con pocos sorteos la potencia es mínima (el informe calcula cuántos se necesitan); «sin evidencia de ventaja» NO demuestra
que no exista ventaja. No es una prueba de fraude ni de manipulación.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

import audit_db as adb
import control_center as cc
import games_spec as gs
import multiplicidad as mp

PROTOCOLO_DEF = {"modelos": ["Shrink_Frec#s0", "Frec_EWM#s0", "Markov#s0", "Ridge#s0", "Hawkes_Point#s0"], "control_uniforme": True, "B": 20000, "alpha": 0.05,
                 "sesiones_del_dia": False, "zona_utc": -6, "margen_min": 30}
METODO_CONTROL = "control_uniforme"


def protocolo(cfg):
    """Protocolo vigente = defecto + cfg['ciclo_sellado']. Devuelve (dict, sha256 corto). Los métodos NO se cambian a posteriori:
    cada sello guarda este hash y el informe avisa si se mezclaron protocolos."""
    p = dict(PROTOCOLO_DEF)
    p.update({k: v for k, v in (cfg.get("ciclo_sellado") or {}).items() if k in PROTOCOLO_DEF})
    p["modelos"] = [str(m) for m in p["modelos"]]
    base = {k: p[k] for k in ("modelos", "control_uniforme")}
    if p.get("sesiones_del_dia"):                                         # regla distinta => protocolo distinto (otro hash)
        base["sesiones_del_dia"] = True
    sha = hashlib.sha256(json.dumps(base, sort_keys=True).encode()).hexdigest()[:12]
    return p, sha


def concursos_a_sellar(sp, draws, ahora, margen_min=30):
    """Concursos que se sellan en esta corrida. Juegos de 1 sesión por día: solo el siguiente (ult+1).
    Juegos con varias sesiones (Chispazo, Tris): todos los sorteos que faltan de ESE día (siguiente sesión … última), pero NUNCA un
    sorteo cuya hora (menos `margen_min`) ya pasó si es hoy, porque podría estar ya sorteado y aún sin publicar en el CSV.
    Devuelve (lista de concursos, fecha del primer concurso a sellar, concurso base = ult+1)."""
    import datetime
    ult = int(draws["concurso"].max()); ns = len(sp.sesiones)
    return_base = ult + 1
    if ns == 1 or "sesion" not in draws.columns or str(draws["sesion"].iloc[-1]) not in sp.sesiones:
        return [return_base], None, return_base
    idx_next = (list(sp.sesiones).index(str(draws["sesion"].iloc[-1])) + 1) % ns
    f_last = draws["fecha"].max().date()
    if idx_next > 0:
        f_obj = f_last
    else:
        import descargar_sorteos as dl
        dias, f_obj = dl.dias_de_sorteo(draws), f_last + datetime.timedelta(days=1)
        for _ in range(8):
            if f_obj.weekday() in dias:
                break
            f_obj += datetime.timedelta(days=1)
    out = []
    for i in range(idx_next, ns):
        if f_obj == ahora.date() and sp.horas and sp.horas[i] * 60 <= ahora.hour * 60 + ahora.minute + int(margen_min):
            continue
        out.append(ult + 1 + (i - idx_next))
    return out, f_obj, return_base


def boleto_control(juego, concurso, seed=0):
    """Boleto uniforme reproducible: depende solo de (semilla, juego, concurso)."""
    sp = gs.spec(juego)
    h = int(hashlib.sha256(f"{seed}|{sp.clave}|{int(concurso)}|{METODO_CONTROL}".encode()).hexdigest()[:16], 16)
    rng = np.random.default_rng(h)
    if sp.tipo == "subset":
        return sorted(int(x) + sp.vmin for x in rng.choice(sp.V, sp.n, replace=False))
    return [int(x) + sp.vmin for x in rng.integers(0, sp.V, size=sp.n)]


def boleto_modelo(db, juego, concurso, modelo):
    """Boleto pendiente que `modelo` dejó para (juego, concurso). None si no existe (no se inventa)."""
    with adb.conectar(db) as con:
        r = con.execute("SELECT ticket_json FROM predictions WHERE juego=? AND concurso_objetivo=? AND modelo=? AND estado='pendiente' "
                        "AND ticket_json IS NOT NULL ORDER BY id DESC LIMIT 1", (gs.spec(juego).clave, int(concurso), modelo)).fetchone()
    return None if r is None else [int(x) for x in json.loads(r["ticket_json"])]


def _ya_sellado(db, juego, concurso, metodo):
    return any(h["concurso_objetivo"] == int(concurso) and h["metodo"] == metodo for h in cc.historial_sellos(db, gs.spec(juego).clave))


def ciclo(cfg, juegos, estados=None, ahora=None):
    """Un paso del ciclo. `estados`: {juego: 'AL DÍA'|...}; si es None se calcula. Devuelve dict con evaluados, sellados, omitidos, errores."""
    import descargar_sorteos as dl
    db, data_dir, seed = cfg["db"], cfg["data_dir"], cfg.get("seed", 0)
    proto, psha = protocolo(cfg)
    run = adb.nuevo_run_id()
    out = {"run_id": run, "protocolo": proto, "protocolo_sha": psha, "evaluados": [], "sellados": [], "omitidos": [], "errores": []}
    ev = cc.evaluar_sellos_pendientes(db, data_dir)
    out["evaluados"], out["errores"] = ev["evaluados"], list(ev["errores"])
    for j in juegos:
        sp = gs.spec(j)
        est = (estados or {}).get(sp.clave) or dl.estado_datos(sp.clave, data_dir)["estado"]
        if est != "AL DÍA":
            out["omitidos"].append((sp.clave, f"datos {est}: no se sella (podría no ser ex-ante); actualiza los CSV"))
            continue
        ult = cc.ultimo_concurso_csv(data_dir, sp.clave)
        objs, base = [ult + 1], ult + 1
        if proto.get("sesiones_del_dia"):
            try:
                import datetime
                tz = datetime.timezone(datetime.timedelta(hours=float(proto.get("zona_utc", -6))))
                ah = ahora or datetime.datetime.now(tz)
                objs, _, base = concursos_a_sellar(sp, gs.cargar_sorteos(sp, data_dir, estricto=False), ah, proto.get("margen_min", 30))
                for o in range(base, (objs[0] if objs else base + 1)):          # sesiones de hoy que ya pasaron: se dicen, no se sellan
                    out["omitidos"].append((sp.clave, f"concurso {o}: su hora de sorteo ya pasó o está muy cerca; no se sella (no sería ex-ante)"))
            except Exception as e:
                out["errores"].append(f"{sp.clave}/sesiones_del_dia: {type(e).__name__}: {e}")
                objs, base = [ult + 1], ult + 1
        metodos = list(proto["modelos"]) + ([METODO_CONTROL] if proto["control_uniforme"] else [])
        for obj in objs:
            for m in metodos:
                try:
                    if _ya_sellado(db, sp.clave, obj, m):
                        out["omitidos"].append((sp.clave, f"{m}: ya sellado para el concurso {obj}"))
                        continue
                    # el boleto de un modelo es el de SU pronóstico del siguiente sorteo (base); se repite para los demás sorteos del día
                    bol = boleto_control(sp.clave, obj, seed) if m == METODO_CONTROL else boleto_modelo(db, sp.clave, base, m)
                    if bol is None:
                        out["omitidos"].append((sp.clave, f"{m}: sin predicción pendiente para el concurso {base}; corre --pronostico antes"))
                        continue
                    nota = "ciclo_sellado" + ("" if obj == base or m == METODO_CONTROL else f"; boleto del pronóstico del concurso {base}")
                    s = cc.sellar_pronostico(db, sp.clave, obj, [bol], data_dir=data_dir, config_hash=psha, seed=seed, metodo=m, run_id=run,
                                             nota=nota)
                    out["sellados"].append({"juego": sp.clave, "concurso": obj, "metodo": m, "boleto": bol, "sello_id": s["sello_id"], "ts_utc": s["ts_utc"]})
                except Exception as e:                                       # un fallo no detiene a los demás métodos/juegos
                    out["errores"].append(f"{sp.clave}/{m}: {type(e).__name__}: {e}")
    return out


# ----------------------------------------------------------------------------------------------------------------- informe
def _nulo_aciertos(sp, B, nd, rng):
    """Suma de aciertos de `nd` sorteos bajo el nulo, B réplicas. Un boleto fijo: Hipergeométrica (subset) / Binomial (posicional)."""
    if sp.tipo == "subset":
        h = stats.hypergeom.rvs(sp.V, sp.n, sp.n, size=(B, nd), random_state=rng)
    else:
        h = stats.binom.rvs(sp.n, 1.0 / sp.V, size=(B, nd), random_state=rng)
    return h.sum(axis=1)


def _momentos(sp):
    if sp.tipo == "subset":
        return float(stats.hypergeom.mean(sp.V, sp.n, sp.n)), float(stats.hypergeom.var(sp.V, sp.n, sp.n))
    return sp.n / sp.V, sp.n * (1 / sp.V) * (1 - 1 / sp.V)


def p_exacto(juego, aciertos, B=20000, seed=0):
    """p unilateral (ventaja) de la suma de aciertos de boletos fijos, exacto bajo el nulo salvo error Monte Carlo."""
    sp = gs.spec(juego)
    a = np.asarray(aciertos, int)
    if not len(a):
        return float("nan")
    nulo = _nulo_aciertos(sp, int(B), len(a), np.random.default_rng(seed))
    return float((1 + int((nulo >= a.sum()).sum())) / (int(B) + 1))


def tabla_informe(db, cfg, juegos=None):
    proto, psha = protocolo(cfg)
    B, alpha = int(proto["B"]), float(proto["alpha"])
    filas, protos = [], set()
    hist = [h for h in cc.historial_sellos(db) if h["estado"] == "EVALUADO"]
    grupos = {}
    for h in hist:
        if juegos and h["juego"] not in [gs.spec(x).clave for x in juegos]:
            continue
        P = None
        with adb.conectar(db) as con:
            r = con.execute("SELECT payload_json FROM sellos WHERE sello_id=?", (h["sello_id"],)).fetchone()
        P = json.loads(r["payload_json"])
        if not str(P.get("nota", "")).startswith("ciclo_sellado") or len(h["boletos"]) != 1:   # incluye "ciclo_sellado; boleto del pronóstico del concurso N"
            continue
        protos.add(P.get("config_hash"))
        grupos.setdefault((h["juego"], h["metodo"]), []).append(h["aciertos"][0])
    for (j, m), ac in sorted(grupos.items()):
        sp = gs.spec(j)
        mu, var = _momentos(sp)
        n = len(ac)
        tot = int(sum(ac))
        z = (tot - n * mu) / np.sqrt(n * var) if n * var > 0 else float("nan")
        sd = np.sqrt(var)
        n10 = (1.645 + 0.8416) ** 2 * var / (0.10 * mu) ** 2          # sorteos para detectar +10 % sobre lo esperado (aprox. normal, 80 % potencia)
        n_efecto = {e: int(np.ceil((1.645 + 0.8416) ** 2 * var / (e * mu) ** 2)) for e in (0.05, 0.20, 0.30)}      # n ∝ 1/efecto²
        cota = ((tot + 1.645 * np.sqrt(n * var)) / (n * mu) - 1.0) * 100 if mu > 0 else float("nan")          # cota sup. 95 % unilateral (normal)
        filas.append({"juego": j, "metodo": m, "tipo": "control" if m == METODO_CONTROL else "modelo", "n_sorteos": n,
                      "aciertos_total": tot, "esperado": round(n * mu, 3), "razon_obs_esp": round(tot / (n * mu), 3) if mu > 0 else np.nan,
                      "z": round(float(z), 3), "p_unilateral": p_exacto(j, ac, B, seed=int(hashlib.sha256(f"{j}|{m}".encode()).hexdigest()[:8], 16)),
                      "sorteos_para_detectar_+10%": int(np.ceil(n10)), "sd_por_sorteo": round(float(sd), 3),
                      "sorteos_+5%": n_efecto[0.05], "sorteos_+20%": n_efecto[0.20], "sorteos_+30%": n_efecto[0.30],
                      "ventaja_max_compatible_%": round(float(cota), 1)})
    df = pd.DataFrame(filas)
    if len(df):
        df["q_BH"] = np.nan
        mod = df["tipo"] == "modelo"
        if mod.any():
            df.loc[mod, "q_BH"] = mp.bh_q(df.loc[mod, "p_unilateral"].to_numpy())
    return df, {"protocolos_vistos": sorted(x for x in protos if x), "protocolo_vigente": psha, "alpha": alpha}


def texto_veredicto(df, meta):
    if not len(df):
        return "Aún no hay sellos evaluados: sella con --ciclo_sellado y espera a que se publiquen los sorteos."
    av = []
    if len(meta["protocolos_vistos"]) > 1:
        av.append("AVISO: hay sellos de protocolos distintos mezclados; compara solo dentro del mismo protocolo.")
    mod = df[df["tipo"] == "modelo"]
    sig = mod[mod["q_BH"] < meta["alpha"]] if len(mod) else mod
    if len(sig):
        t = ("Evidencia de desempeño superior al azar bajo este protocolo (q_BH<%.2f) en: %s. Requiere replicación en sellos posteriores; "
             "no implica capacidad predictiva general." % (meta["alpha"], ", ".join(f"{r.juego}/{r.metodo}" for r in sig.itertuples())))
    else:
        t = ("Sin evidencia de ventaja sobre el azar bajo este protocolo con los sorteos sellados hasta ahora. La potencia es limitada "
             "(ver sorteos_para_detectar_+10%): ausencia de evidencia no demuestra que no exista ventaja.")
    leyenda = ("Columnas sorteos_+5%/+10%/+20%/+30%: sorteos necesarios por método para detectar esa ventaja relativa (80 % de potencia, 5 % de falsas "
               "alarmas, un solo contraste; con corrección por múltiples comparaciones hacen falta más). ventaja_max_compatible_%: cota superior "
               "95 % de la ventaja relativa que los datos aún no permiten descartar; baja a medida que se acumulan sorteos.")
    return " ".join([t] + av + [leyenda])


def informe(db, cfg, juegos=None, salida_dir=None):
    df, meta = tabla_informe(db, cfg, juegos)
    txt = texto_veredicto(df, meta)
    md = ["# Ciclo de predicciones selladas", "", txt, ""]
    if len(df):
        try:
            tabla_txt = df.round(4).to_markdown(index=False)
        except Exception:                                                    # sin 'tabulate' instalado
            tabla_txt = df.round(4).to_string(index=False)
        md += [tabla_txt, "",
               "Los controles uniformes deben dar p ~ Uniforme(0,1): si rechazan con frecuencia, revisa el procedimiento."]
    if salida_dir:
        os.makedirs(salida_dir, exist_ok=True)
        df.to_csv(os.path.join(salida_dir, "informe_sellos.csv"), index=False)
        with open(os.path.join(salida_dir, "informe_sellos.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(md))
    return {"tabla": df, "meta": meta, "texto": txt, "md": "\n".join(md)}
