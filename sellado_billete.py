#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sellado_billete.py — LOTTERY 5.0: ciclo SELLADO ex-ante para los sorteos de billete (Superior, Mayor, Zodiaco).

Cada corrida (idempotente, pensada para GitHub Actions):
  1. ACTUALIZA el historial: baja la lista de premios (PDF oficial) del siguiente sorteo si ya existe y la lee con `listas_premios`
     (Data/billete/<juego>_historial.csv). Un PDF cuyo encabezado no coincide con el número pedido NO se acepta (no se adivina).
  2. EVALÚA los sellos pendientes cuyo sorteo ya está en el historial (verifica antes el SHA-256 del sello).
  3. SELLA, para el siguiente sorteo, `n_sellar` números por método (SHA-256 + marca UTC) SOLO si todavía es ex-ante: si por la
     cadencia de fechas el sorteo siguiente podría haber ocurrido ya, no sella (se dice, no se esconde).
  4. `informe` compara el desempeño real contra el azar con una prueba de Monte Carlo exacta bajo el nulo (números uniformes sin
     reposición entre premios); BH entre métodos×métricas; los controles aleatorios se reportan aparte como calibración.

Qué se mide (por sorteo, sobre los números sellados):
  exacto        cuántos números sellados coinciden EXACTAMENTE con un premio principal (Zodiaco: con el principal)
  terminacion2  cuántos coinciden en las 2 últimas cifras con algún premio principal
  digitos       suma de cifras coincidentes posición a posición con el premio principal que más se parezca
  exacto_7      (Zodiaco) coincidencia exacta con cualquiera de los 7 números con premio directo
  signo         (Zodiaco) 1 si el signo sellado es el del premio principal (1/12)

Límite honesto: estos sorteos son extracciones al azar; no hay razón para esperar ventaja. El informe cuantifica la potencia y NO concluye
antes de ~100 sorteos por juego. «Sin evidencia de ventaja» no prueba que no exista; y nada de esto es una prueba de fraude.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

import audit_db as adb
import multiplicidad as mp

JUEGOS_B = {
    "superior": dict(espacio=60000, cifras=5, premios=("primero", "segundo"), zodiaco=False),
    "mayor": dict(espacio=60000, cifras=5, premios=("primero", "segundo", "tercero"), zodiaco=False),
    "zodiaco": dict(espacio=10000, cifras=4, premios=("primero",), zodiaco=True),
}
SIGNOS = ["ARIES", "TAURO", "GEMINIS", "CANCER", "LEO", "VIRGO", "LIBRA", "ESCORPION", "SAGITARIO", "CAPRICORNIO", "ACUARIO", "PISCIS"]
PROTOCOLO_DEF = {"metodos": ["control_uniforme", "control_uniforme_b", "frec_digitos", "frio_digitos", "repite_ultimo"],
                 "n_sellar": 10, "B": 20000, "alpha": 0.05, "zona_utc": -6}
COLS_HIST = ["sorteo", "fecha", "variante", "primero", "segundo", "tercero", "signo", "otros"]
ESQUEMA = """
CREATE TABLE IF NOT EXISTS sellos_billete(
  id INTEGER PRIMARY KEY AUTOINCREMENT, sello_id TEXT UNIQUE, ts_utc TEXT, juego TEXT, concurso_objetivo INTEGER, metodo TEXT,
  sha256 TEXT, payload_json TEXT, estado TEXT, resultado_json TEXT, puntajes_json TEXT, ts_evaluado TEXT);
"""


def protocolo(cfg=None):
    p = dict(PROTOCOLO_DEF)
    p.update({k: v for k, v in ((cfg or {}).get("ciclo_billete") or {}).items() if k in PROTOCOLO_DEF})
    base = {"metodos": list(p["metodos"]), "n_sellar": int(p["n_sellar"])}
    return p, hashlib.sha256(json.dumps(base, sort_keys=True).encode()).hexdigest()[:12]


def _utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canon(o):
    return json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _con(db):
    cm = adb.conectar(db)
    con = cm.__enter__()
    con.executescript(ESQUEMA)
    return cm, con


# ----------------------------------------------------------------------------------------------- historial
def ruta_hist(hist_dir, juego):
    return Path(hist_dir) / f"{juego}_historial.csv"


def cargar_historial(hist_dir, juego):
    r = ruta_hist(hist_dir, juego)
    if not r.exists():
        return pd.DataFrame(columns=COLS_HIST)
    d = pd.read_csv(r, dtype=str, keep_default_na=False)
    for c in COLS_HIST:
        if c not in d:
            d[c] = ""
    d["sorteo"] = pd.to_numeric(d["sorteo"], errors="coerce")
    d = d.dropna(subset=["sorteo"])
    d["sorteo"] = d["sorteo"].astype(int)
    return d.sort_values("sorteo").drop_duplicates("sorteo").reset_index(drop=True)[COLS_HIST]


def guardar_historial(hist_dir, juego, d):
    Path(hist_dir).mkdir(parents=True, exist_ok=True)
    d = d.sort_values("sorteo").drop_duplicates("sorteo")[COLS_HIST]
    d.to_csv(ruta_hist(hist_dir, juego), index=False, encoding="utf-8")


def convertir_lectura(juego, csv_lectura):
    """CSV del lector (listas_premios.leer_carpeta) -> historial normalizado. Superior/Mayor: *_principales.csv; Zodiaco: CSV largo."""
    d = pd.read_csv(csv_lectura, dtype=str, keep_default_na=False)
    filas = []
    if juego == "zodiaco":
        for s, g in d.groupby("sorteo"):
            p = g[g["tipo"] == "principal"]
            if len(p) != 1:
                continue
            sec = g[g["tipo"] != "principal"]
            filas.append(dict(sorteo=int(s), fecha=p["fecha"].iloc[0], variante=p["variante"].iloc[0], primero=p["numero"].iloc[0].zfill(4),
                              segundo="", tercero="", signo=p["signo"].iloc[0],
                              otros=";".join(f"{n.zfill(4)}:{sg}" for n, sg in zip(sec["numero"], sec["signo"]))))
    else:
        pr = JUEGOS_B[juego]["premios"]
        for _, r in d.iterrows():
            if str(r.get("ok", "True")) not in ("True", "true", "1") or not all(re.fullmatch(r"\d{1,5}", str(r.get(c, ""))) for c in pr):
                continue
            filas.append(dict(sorteo=int(r["sorteo"]), fecha=r["fecha"], variante="", signo="", otros="",
                              **{c: str(r[c]).zfill(5) for c in ("primero", "segundo", "tercero")
                                 if c in pr}, **{c: "" for c in ("primero", "segundo", "tercero") if c not in pr}))
    out = pd.DataFrame(filas, columns=COLS_HIST).fillna("")
    return out.sort_values("sorteo").drop_duplicates("sorteo").reset_index(drop=True)


def fila_desde_lector(juego, fila, extras):
    """Convierte el resultado de listas_premios.leer_* a una fila del historial. None si la lectura no fue ok."""
    if not fila.get("ok"):
        return None
    base = dict(sorteo=int(fila["sorteo"]), fecha=fila["fecha"], variante="", primero="", segundo="", tercero="", signo="", otros="")
    if juego == "zodiaco":
        p = [x for x in extras if x["tipo"] == "principal"]
        if len(p) != 1:
            return None
        base.update(variante=fila.get("variante") or "", primero=str(p[0]["numero"]).zfill(4), signo=p[0]["signo"],
                    otros=";".join(f"{str(x['numero']).zfill(4)}:{x['signo']}" for x in extras if x["tipo"] != "principal"))
    else:
        for c in JUEGOS_B[juego]["premios"]:
            base[c] = str(fila[c]).zfill(5)
    return base


def actualizar_historial(juego, hist_dir, pdf_dir, bajar_uno=None, leer=None, mirar=3):
    """Baja y lee los sorteos nuevos. Se detiene en el primer número sin PDF salvo que existan PDFs posteriores (hueco administrativo,
    se registra en huecos). Devuelve {nuevos:[...], huecos:[...], errores:[...]}."""
    import listas_premios as lp
    bajar_uno = bajar_uno or lp._bajar_uno
    leer = leer or {"superior": lp.leer_superior, "mayor": lp.leer_mayor, "zodiaco": lp.leer_zodiaco}[juego]
    d = cargar_historial(hist_dir, juego)
    ult = int(d["sorteo"].max()) if len(d) else JUEGOS_B_DESDE[juego] - 1
    Path(pdf_dir).mkdir(parents=True, exist_ok=True)
    out = {"nuevos": [], "huecos": [], "errores": []}
    n = ult + 1
    while True:
        enc = None
        for k in range(mirar):                                              # n, n+1, n+2 ...
            m = n + k
            dest = Path(pdf_dir) / f"{juego}{m}.pdf"
            try:
                ok = bajar_uno(lp.JUEGOS[juego]["url"].format(n=m), dest)
            except Exception as e:                                          # noqa: BLE001 - falla de red: no se avanza
                out["errores"].append(f"{juego}{m}: {type(e).__name__}: {e}")
                return _cerrar(juego, hist_dir, d, out)
            if ok:
                enc = m
                break
        if enc is None:
            break
        if enc > n:
            out["huecos"] += list(range(n, enc))
        try:
            fila, ex = leer(Path(pdf_dir) / f"{juego}{enc}.pdf")
            f = fila_desde_lector(juego, fila, ex)
            if f is None or f["sorteo"] != enc:
                out["errores"].append(f"{juego}{enc}: lectura no válida o encabezado distinto ({fila.get('nota')}; sorteo leído={fila.get('sorteo')}); no se agrega")
                out["huecos"].append(enc)
            else:
                d = pd.concat([d, pd.DataFrame([f])], ignore_index=True)
                out["nuevos"].append(enc)
        except Exception as e:                                              # noqa: BLE001
            out["errores"].append(f"{juego}{enc}: {type(e).__name__}: {e}")
        n = enc + 1
    return _cerrar(juego, hist_dir, d, out)


JUEGOS_B_DESDE = {"superior": 2491, "mayor": 3602, "zodiaco": 1319}


def _cerrar(juego, hist_dir, d, out):
    if out["nuevos"]:
        guardar_historial(hist_dir, juego, d)
    if out["huecos"]:
        r = Path(hist_dir) / f"{juego}_huecos.txt"
        previos = set(r.read_text().split()) if r.exists() else set()
        r.write_text("\n".join(sorted(previos | {str(h) for h in out["huecos"]}, key=int)) + "\n")
    return out


# ----------------------------------------------------------------------------------------------- generación de números
def _rng(seed, juego, concurso, metodo):
    return np.random.default_rng(int(hashlib.sha256(f"{seed}|{juego}|{int(concurso)}|{metodo}".encode()).hexdigest()[:16], 16))


def _digitos_hist(d, juego):
    cif = JUEGOS_B[juego]["cifras"]
    cols = [c for c in JUEGOS_B[juego]["premios"]]
    M = []
    for _, r in d.iterrows():
        for c in cols:
            if r[c]:
                M.append([int(ch) for ch in r[c].zfill(cif)])
    return np.array(M, int).reshape(-1, cif), cif


def _top_numeros(score_pos, espacio, n):
    """score_pos: (cif,10) puntaje por dígito y posición (mayor = mejor). Devuelve los n números válidos de mayor suma de puntajes
    entre las combinaciones de los 4 mejores dígitos por posición (determinista; desempate: número menor)."""
    cif = score_pos.shape[0]
    mejores = [np.argsort(-score_pos[k], kind="stable")[:4] for k in range(cif)]
    cand = [()]
    for k in range(cif):
        cand = [c + (int(x),) for c in cand for x in mejores[k]]
    punt = []
    for c in cand:
        num = int("".join(map(str, c)))
        if num < espacio:
            punt.append((-sum(score_pos[k, c[k]] for k in range(cif)), num))
    punt.sort()
    return [num for _, num in punt[:n]]


def generar(juego, metodo, concurso, d, seed=0, n=10):
    """-> {'numeros': [str,...], 'signo': str|None}. Todo depende solo de (historial hasta el sorteo anterior, semilla, juego, concurso)."""
    sp = JUEGOS_B[juego]
    esp, cif = sp["espacio"], sp["cifras"]
    signo = None
    if metodo.startswith("control_uniforme"):
        rng = _rng(seed, juego, concurso, metodo)
        nums = sorted(int(x) for x in rng.choice(esp, n, replace=False))
        if sp["zodiaco"]:
            signo = SIGNOS[int(rng.integers(0, 12))]
    else:
        M, _ = _digitos_hist(d, juego)
        if metodo == "frec_digitos":
            score = np.array([np.bincount(M[:, k], minlength=10) for k in range(cif)], float)
            nums = _top_numeros(score, esp, n)
            if sp["zodiaco"]:
                c = d["signo"].value_counts()
                signo = max(SIGNOS, key=lambda s: (c.get(s, 0), -SIGNOS.index(s)))
        elif metodo == "frio_digitos":
            score = np.zeros((cif, 10))
            for k in range(cif):
                col = M[:, k]
                for dig in range(10):
                    idx = np.where(col == dig)[0]
                    score[k, dig] = len(col) - (idx[-1] if len(idx) else -1)           # pasos desde la última aparición
            nums = _top_numeros(score, esp, n)
            if sp["zodiaco"]:
                ult = {s: -1 for s in SIGNOS}
                for i, s in enumerate(d["signo"].tolist()):
                    if s in ult:
                        ult[s] = i
                signo = min(SIGNOS, key=lambda s: (ult[s], SIGNOS.index(s)))
        elif metodo == "repite_ultimo":
            r = d.iloc[-1]
            nums = [int(r[c]) for c in sp["premios"] if r[c]]
            if sp["zodiaco"]:
                signo = r["signo"]
                nums += [int(x.split(":")[0]) for x in r["otros"].split(";") if x][: max(0, n - len(nums))]
            nums = sorted(set(nums))[:n]
        else:
            raise ValueError(f"método desconocido: {metodo}")
    return {"numeros": [str(x).zfill(cif) for x in nums], "signo": signo}


# ----------------------------------------------------------------------------------------------- ex-ante
def puede_sellar(d, ahora=None, zona_utc=-6):
    """(ok, motivo). Solo se sella si el sorteo siguiente, por la cadencia de fechas, todavía no pudo ocurrir."""
    f = pd.to_datetime(d["fecha"], errors="coerce").dropna()
    if len(f) < 3:
        return False, "sin fechas suficientes para comprobar la cadencia"
    iv = f.diff().dt.days.dropna().tail(12)
    inter = float(iv.median())
    tz = datetime.timezone(datetime.timedelta(hours=float(zona_utc)))
    hoy = (ahora or datetime.datetime.now(tz)).date()
    dias = (pd.Timestamp(hoy) - f.iloc[-1]).days
    if dias >= inter:
        return False, f"han pasado {dias} días desde el sorteo del {f.iloc[-1].date()} (cadencia ~{inter:.0f}): el siguiente podría haber ocurrido; no sería ex-ante"
    return True, ""


# ----------------------------------------------------------------------------------------------- sellos
def _sellos(db, juego=None, estado=None):
    cm, con = _con(db)
    try:
        q, a = "SELECT * FROM sellos_billete WHERE 1=1", []
        if juego:
            q += " AND juego=?"; a.append(juego)
        if estado:
            q += " AND estado=?"; a.append(estado)
        return [dict(r) for r in con.execute(q + " ORDER BY id", a).fetchall()]
    finally:
        cm.__exit__(None, None, None)


def sellar(db, juego, concurso, metodo, gen, d, psha, seed=0, run_id=""):
    if len(d) and int(concurso) <= int(d["sorteo"].max()):
        raise ValueError(f"concurso {concurso} ≤ último del historial ({int(d['sorteo'].max())}): resultado ya conocido")
    payload = {"juego": juego, "concurso_objetivo": int(concurso), "metodo": metodo, "numeros": gen["numeros"], "signo": gen["signo"],
               "seed": seed, "protocolo_sha": psha, "ultimo_sorteo_historial": int(d["sorteo"].max()) if len(d) else None,
               "historial_sha256": hashlib.sha256(d.to_csv(index=False).encode()).hexdigest(), "run_id": run_id, "ts_utc": _utc()}
    sha = hashlib.sha256(_canon(payload).encode()).hexdigest()
    sid = f"SELLOB-{juego}-{int(concurso)}-{metodo}-{sha[:8]}"
    cm, con = _con(db)
    try:
        con.execute("INSERT INTO sellos_billete(sello_id,ts_utc,juego,concurso_objetivo,metodo,sha256,payload_json,estado) VALUES(?,?,?,?,?,?,?,?)",
                    (sid, payload["ts_utc"], juego, int(concurso), metodo, sha, _canon(payload), "SELLADO"))
        con.commit()
    finally:
        cm.__exit__(None, None, None)
    return {"sello_id": sid, "sha256": sha, "ts_utc": payload["ts_utc"], "payload": payload}


def verificar(db, sello_id):
    r = [s for s in _sellos(db) if s["sello_id"] == sello_id]
    if not r:
        return {"ok": False, "motivo": "sello inexistente"}
    rec = hashlib.sha256(r[0]["payload_json"].encode()).hexdigest()
    return {"ok": rec == r[0]["sha256"], "sha256_guardado": r[0]["sha256"], "sha256_recalculado": rec}


# ----------------------------------------------------------------------------------------------- métricas
METRICAS = {"superior": ("exacto", "terminacion2", "digitos"), "mayor": ("exacto", "terminacion2", "digitos"),
            "zodiaco": ("exacto", "terminacion2", "digitos", "exacto_7", "signo")}


def _arr_digitos(x, cif):
    x = np.asarray(x, np.int64)
    return np.stack([(x // 10 ** (cif - 1 - k)) % 10 for k in range(cif)], axis=-1)


def puntaje(juego, sellado, resultado):
    """sellado={'numeros','signo'}; resultado={'principales':[int...], 'otros':[int...], 'signo':str}. Devuelve dict métrica->entero."""
    cif = JUEGOS_B[juego]["cifras"]
    S = np.array([int(x) for x in sellado["numeros"]], np.int64)
    P = np.array(resultado["principales"], np.int64)
    out = {"exacto": int(np.isin(S, P).sum()), "terminacion2": int(np.isin(S % 100, P % 100).sum())}
    ds, dp = _arr_digitos(S, cif), _arr_digitos(P, cif)
    out["digitos"] = int((ds[:, None, :] == dp[None, :, :]).sum(-1).max(1).sum())
    if juego == "zodiaco":
        allp = np.array(list(resultado["principales"]) + list(resultado.get("otros", [])), np.int64)
        out["exacto_7"] = int(np.isin(S, allp).sum())
        out["signo"] = int(sellado.get("signo") == resultado.get("signo"))
    return out


def resultado_desde_fila(juego, r):
    pr = JUEGOS_B[juego]["premios"]
    res = {"principales": [int(r[c]) for c in pr if r[c]], "otros": [], "signo": r["signo"] or None}
    if r["otros"]:
        res["otros"] = [int(x.split(":")[0]) for x in r["otros"].split(";") if x]
    return res


def evaluar_pendientes(db, hist_dir):
    hechos, errores = [], []
    for s in _sellos(db, estado="SELLADO"):
        j = s["juego"]
        d = cargar_historial(hist_dir, j)
        fila = d[d["sorteo"] == s["concurso_objetivo"]]
        if not len(fila):
            huecos = Path(hist_dir) / f"{j}_huecos.txt"
            if huecos.exists() and str(s["concurso_objetivo"]) in huecos.read_text().split():
                _actualizar(db, s["sello_id"], "SIN_RESULTADO", None, None)
            continue
        v = verificar(db, s["sello_id"])
        if not v["ok"]:
            errores.append(f"{s['sello_id']}: no pasa la verificación de integridad {v}")
            continue
        P = json.loads(s["payload_json"])
        res = resultado_desde_fila(j, fila.iloc[0])
        pt = puntaje(j, {"numeros": P["numeros"], "signo": P["signo"]}, res)
        _actualizar(db, s["sello_id"], "EVALUADO", res, pt)
        hechos.append({"sello_id": s["sello_id"], "puntaje": pt})
    return {"evaluados": hechos, "errores": errores}


def _actualizar(db, sid, estado, res, pt):
    cm, con = _con(db)
    try:
        con.execute("UPDATE sellos_billete SET estado=?, resultado_json=?, puntajes_json=?, ts_evaluado=? WHERE sello_id=?",
                    (estado, json.dumps(res) if res is not None else None, json.dumps(pt) if pt is not None else None, _utc(), sid))
        con.commit()
    finally:
        cm.__exit__(None, None, None)


# ----------------------------------------------------------------------------------------------- ciclo
def ciclo(db, hist_dir, pdf_dir, juegos=None, cfg=None, ahora=None, seed=0, descargar=True, bajar_uno=None, leer=None):
    proto, psha = protocolo(cfg)
    run = adb.nuevo_run_id()
    out = {"run_id": run, "protocolo_sha": psha, "actualizados": {}, "evaluados": [], "sellados": [], "omitidos": [], "errores": []}
    for j in (juegos or list(JUEGOS_B)):
        if descargar:
            try:
                u = actualizar_historial(j, hist_dir, pdf_dir, bajar_uno, leer)
                out["actualizados"][j] = u
                out["errores"] += u["errores"]
            except Exception as e:                                         # noqa: BLE001
                out["errores"].append(f"{j}/actualizar: {type(e).__name__}: {e}")
    ev = evaluar_pendientes(db, hist_dir)
    out["evaluados"], out["errores"] = ev["evaluados"], out["errores"] + ev["errores"]
    for j in (juegos or list(JUEGOS_B)):
        d = cargar_historial(hist_dir, j)
        if descargar and (out["actualizados"].get(j) is None or out["actualizados"][j]["errores"]):
            out["omitidos"].append((j, "no se pudo comprobar si el siguiente PDF ya existe (error al actualizar): no se sella"))
            continue
        if len(d) < 30:
            out["omitidos"].append((j, "historial < 30 sorteos: no se sella"))
            continue
        ok, motivo = puede_sellar(d, ahora, proto["zona_utc"])
        if not ok:
            out["omitidos"].append((j, motivo))
            continue
        obj = int(d["sorteo"].max()) + 1
        ya = {s["metodo"] for s in _sellos(db, j) if s["concurso_objetivo"] == obj}
        for m in proto["metodos"]:
            if m in ya:
                out["omitidos"].append((j, f"{m}: ya sellado para el sorteo {obj}"))
                continue
            try:
                s = sellar(db, j, obj, m, generar(j, m, obj, d, seed, int(proto["n_sellar"])), d, psha, seed, run)
                out["sellados"].append({"juego": j, "concurso": obj, "metodo": m, "sello_id": s["sello_id"], "ts_utc": s["ts_utc"]})
            except Exception as e:                                         # noqa: BLE001
                out["errores"].append(f"{j}/{m}: {type(e).__name__}: {e}")
    return out


# ----------------------------------------------------------------------------------------------- re-auditoría periódica
def historial_a_csv_auditoria(juego, hist_dir, destino):
    """Escribe el CSV que entiende auditoria_loteria (Superior/Mayor: primero..; Zodiaco: formato largo con signo)."""
    d = cargar_historial(hist_dir, juego)
    if juego == "zodiaco":
        filas = []
        for _, r in d.iterrows():
            filas.append(dict(sorteo=r["sorteo"], fecha=r["fecha"], variante=r["variante"] or "regular", tipo="principal", numero=r["primero"], signo=r["signo"]))
            for x in [x for x in r["otros"].split(";") if x]:
                n, sg = x.split(":")
                filas.append(dict(sorteo=r["sorteo"], fecha=r["fecha"], variante=r["variante"] or "regular", tipo="secundario", numero=n, signo=sg))
        pd.DataFrame(filas).to_csv(destino, index=False, encoding="utf-8")
    else:
        cols = ["sorteo", "fecha"] + list(JUEGOS_B[juego]["premios"])
        d[cols].to_csv(destino, index=False, encoding="utf-8")
    return len(d)


def reauditar(hist_dir, salida_dir, cada_dias=28, forzar=False, ahora=None, B=5000, B_nist=1000):
    """Corre auditoria_loteria sobre el historial vigente de cada juego si la última auditoría tiene >= `cada_dias` días (o `forzar`).
    Escribe <Juego>_auditoria.md/csv y agrega una línea por juego a auditoria_billete_historial.csv (evolución de p mínima y q mínima)."""
    import tempfile
    import auditoria_loteria as al
    ahora = ahora or datetime.datetime.now(datetime.timezone.utc)
    marca = Path(salida_dir) / "auditoria_billete_historial.csv"
    previo = pd.read_csv(marca, dtype=str) if marca.exists() else pd.DataFrame(columns=["fecha_utc", "juego", "sorteos", "pruebas", "p_min", "q_min", "senales"])
    out = {"corrio": [], "omitido": None}
    if len(previo) and not forzar:
        ult = pd.to_datetime(previo["fecha_utc"], utc=True).max()
        if (ahora - ult).days < cada_dias:
            out["omitido"] = f"última re-auditoría hace {(ahora - ult).days} días (< {cada_dias})"
            return out
    Path(salida_dir).mkdir(parents=True, exist_ok=True)
    nuevas = []
    for j, nombre in (("superior", "Superior"), ("mayor", "Mayor"), ("zodiaco", "Zodiaco")):
        if len(cargar_historial(hist_dir, j)) < 30:
            continue
        with tempfile.TemporaryDirectory() as td:
            csvp = os.path.join(td, f"{j}.csv")
            n = historial_a_csv_auditoria(j, hist_dir, csvp)
            r = al.informe_zodiaco(csvp, nombre, str(salida_dir), B, B_nist) if j == "zodiaco" else al.informe(csvp, nombre, JUEGOS_B[j]["espacio"], str(salida_dir), B, B_nist)
        t = r["tabla"]
        nuevas.append(dict(fecha_utc=ahora.strftime("%Y-%m-%dT%H:%M:%SZ"), juego=j, sorteos=n, pruebas=int(t["p"].notna().sum()),
                           p_min=f"{t['p'].min():.4g}", q_min=f"{t['q_BH'].min():.4g}", senales=int(t["senal"].sum())))
        out["corrio"].append(j)
    if nuevas:
        pd.concat([previo, pd.DataFrame(nuevas)], ignore_index=True).to_csv(marca, index=False, encoding="utf-8")
    return out


# ----------------------------------------------------------------------------------------------- informe
def _sim_resultados(juego, B, rng):
    """B resultados bajo el nulo: principales sin reposición en el espacio; Zodiaco: 6 secundarios iid y signo uniforme."""
    sp = JUEGOS_B[juego]
    k, esp = len(sp["premios"]), sp["espacio"]
    P = rng.integers(0, esp, size=(B, k))
    for _ in range(50):
        bad = np.zeros(B, bool)
        for a in range(k):
            for b in range(a + 1, k):
                bad |= P[:, a] == P[:, b]
        if not bad.any():
            break
        P[bad] = rng.integers(0, esp, size=(int(bad.sum()), k))
    O = rng.integers(0, esp, size=(B, 6)) if sp["zodiaco"] else None
    sg = rng.integers(0, 12, size=B) if sp["zodiaco"] else None
    return P, O, sg


def _puntajes_nulo(juego, sellado, B, rng):
    """Puntajes bajo el nulo para UN sorteo: dict métrica -> (B,) vector."""
    sp = JUEGOS_B[juego]
    cif = sp["cifras"]
    S = np.array([int(x) for x in sellado["numeros"]], np.int64)
    P, O, sg = _sim_resultados(juego, B, rng)
    out = {"exacto": (P[:, :, None] == S[None, None, :]).any(1).sum(1),
           "terminacion2": ((S[None, :, None] % 100) == (P[:, None, :] % 100)).any(2).sum(1)}
    ds, dp = _arr_digitos(S, cif), _arr_digitos(P, cif)
    out["digitos"] = (dp[:, None, :, :] == ds[None, :, None, :]).sum(-1).max(2).sum(1)
    if sp["zodiaco"]:
        allp = np.concatenate([P, O], axis=1)
        out["exacto_7"] = (allp[:, :, None] == S[None, None, :]).any(1).sum(1)
        out["signo"] = (sg == SIGNOS.index(sellado["signo"])).astype(int) if sellado.get("signo") in SIGNOS else np.zeros(B, int)
    return out


def tabla(db, cfg=None, B=None, semilla=0):
    proto, _ = protocolo(cfg)
    B = int(B or proto["B"])
    rng = np.random.default_rng(semilla)
    filas = []
    ev = _sellos(db, estado="EVALUADO")
    grupos = {}
    for s in ev:
        grupos.setdefault((s["juego"], s["metodo"]), []).append(s)
    for (j, m), ss in sorted(grupos.items()):
        for met in METRICAS[j]:
            obs, sim = 0, np.zeros(B)
            for s in ss:
                P = json.loads(s["payload_json"])
                pt = json.loads(s["puntajes_json"])
                obs += pt[met]
                sim += _puntajes_nulo(j, {"numeros": P["numeros"], "signo": P["signo"]}, B, rng)[met]
            p = (1 + int((sim >= obs).sum())) / (1 + B)
            filas.append(dict(juego=j, metodo=m, metrica=met, sorteos=len(ss), observado=obs, esperado_nulo=float(sim.mean()), p=p,
                              control=m.startswith("control_uniforme")))
    t = pd.DataFrame(filas) if filas else pd.DataFrame(columns=["juego", "metodo", "metrica", "sorteos", "observado", "esperado_nulo", "p",
                                                                "control", "q_BH", "senal"])
    if len(t):
        t["q_BH"] = np.nan
        modelo = ~t["control"]
        if modelo.any():
            t.loc[modelo, "q_BH"] = mp.bh_q(t.loc[modelo, "p"].to_numpy(float))
        t["senal"] = (t["q_BH"] < proto["alpha"]) & modelo
    return t


def informe(db, cfg=None, salida_dir=None, B=None, semilla=0):
    proto, psha = protocolo(cfg)
    t = tabla(db, cfg, B, semilla)
    sel = _sellos(db)
    est = pd.Series([s["estado"] for s in sel]).value_counts().to_dict() if sel else {}
    L = ["# Ciclo sellado de billetes (Superior, Mayor, Zodiaco)", "",
         f"- Protocolo `{psha}`: métodos {proto['metodos']}, {proto['n_sellar']} números por método y sorteo. Estados de sellos: {est or 'ninguno aún'}.",
         "- Prueba: Monte Carlo exacto bajo el nulo (azar uniforme, sin reposición entre premios); BH entre métodos (los controles aparte).",
         "- No concluir antes de ~100 sorteos por juego: con 10 números por sorteo el acierto exacto esperado es ~0.0002 por premio y sorteo en "
         "Mayor/Superior, así que las métricas parciales (terminación, dígitos) son las que tienen alguna potencia.", ""]
    if not len(t):
        L.append("Aún no hay sellos evaluados.")
    else:
        sen = t[t["senal"].fillna(False)]
        if len(sen):
            L.append(f"**Evidencia de ventaja sobre el azar bajo estas pruebas y este periodo** en {len(sen)} caso(s) (revisar con más sorteos):")
            for _, r in sen.iterrows():
                L.append(f"- {r['juego']}/{r['metodo']}/{r['metrica']}: observado {r['observado']:.0f} vs esperado {r['esperado_nulo']:.2f}, p={r['p']:.4g}, q={r['q_BH']:.3g}")
        else:
            L.append("**Sin evidencia de ventaja sobre el azar bajo estas pruebas y este periodo.** No demuestra que no exista ventaja: con pocos sorteos la potencia es baja.")
        tt = t.copy()
        tt["p"] = tt["p"].map(lambda x: f"{x:.4g}")
        tt["q_BH"] = tt["q_BH"].map(lambda x: "" if pd.isna(x) else f"{x:.3g}")
        tt["esperado_nulo"] = tt["esperado_nulo"].map(lambda x: f"{x:.3f}")
        L += ["", "## Resultados", "", tt.drop(columns=[c for c in ("senal",) if c in tt]).to_markdown(index=False)]
    md = "\n".join(L)
    if salida_dir:
        os.makedirs(salida_dir, exist_ok=True)
        t.to_csv(os.path.join(salida_dir, "billete_resultados.csv"), index=False, encoding="utf-8")
        with open(os.path.join(salida_dir, "billete_informe.md"), "w", encoding="utf-8") as f:
            f.write(md + "\n")
        with open(os.path.join(salida_dir, "billete_sellos.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["sello_id", "ts_utc", "juego", "concurso", "metodo", "estado", "sha256"])
            for s in sel:
                w.writerow([s["sello_id"], s["ts_utc"], s["juego"], s["concurso_objetivo"], s["metodo"], s["estado"], s["sha256"]])
    return {"tabla": t, "md": md}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("accion", choices=["ciclo", "informe", "sembrar", "reauditar"])
    ap.add_argument("--db", default="registros/auditoria_ejecuciones.db")
    ap.add_argument("--hist", default="Data/billete")
    ap.add_argument("--pdfs", default="loteria_pdfs/cache")
    ap.add_argument("--salida", default="resultados/ciclo_billete")
    ap.add_argument("--lectura", help="sembrar: carpeta con superior_principales.csv, mayor_principales.csv, zodiaco_principales.csv")
    a = ap.parse_args()
    if a.accion == "sembrar":
        for j in JUEGOS_B:
            r = Path(a.lectura) / f"{j}_principales.csv"
            if r.exists():
                guardar_historial(a.hist, j, convertir_lectura(j, r))
                print(j, "sembrado")
    elif a.accion == "reauditar":
        print(reauditar(a.hist, "resultados/auditoria_billete", forzar=True))
    elif a.accion == "ciclo":
        r = ciclo(a.db, a.hist, a.pdfs)
        print(json.dumps({k: v for k, v in r.items() if k != "actualizados"}, ensure_ascii=False, indent=1, default=str))
    else:
        print(informe(a.db, None, a.salida)["md"])


if __name__ == "__main__":
    main()
