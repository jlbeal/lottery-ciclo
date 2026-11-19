"""
control_center.py — LOTTERY 5.0, Fase 6: lógica (sin Streamlit, 100 % probable) del Centro de Control.

  · config_runs: cada corrida guarda método, semilla, configuración COMPLETA (JSON), huella de config, SHA-256 de los CSV y
    concurso de corte del entrenamiento → `reproducir_config` permite repetir EXACTAMENTE esa corrida desde la UI o la CLI.
  · Caché por (csv_sha256, config_hash, acción): si ni los datos ni la configuración cambiaron, se reutiliza el resumen.
  · Ejecución en segundo plano con progreso persistente en SQLite (`progreso_runs`) que sobrevive a recargas de la página
    mientras viva el proceso del servidor; una corrida "EJECUTANDO" sin latido reciente y sin hilo vivo se marca INTERRUMPIDO.
  · Sello ex-ante ("Lock & Seal"): SHA-256 del pronóstico + marca de tiempo UTC + huellas de datos/config. Se RECHAZA sellar
    para un concurso que ya está en el CSV. Evaluación posterior con aciertos. Límite honesto: la hora es la del equipo local;
    para valor probatorio externo, publicar el hash (p.ej. en un servicio de sellado de tiempo o un repositorio público).
  · Health Check y modo sintético (verdad conocida): validan el entorno y la cadena de detección sin tocar datos reales.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import shutil
import sys
import threading
import time
import traceback

import audit_db as adb
import config_unificada as cu
import games_spec as gs

_HILOS = {}
_LOCK = threading.Lock()
TIMEOUT_LATIDO_S = 120


def _ahora():
    return datetime.datetime.now().isoformat(timespec="seconds")


def _utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


# ───────────────────────── config_runs ─────────────────────────
def registrar_config_run(db, run_id, cfg_l, cfg_f=None, juegos=None, metodo="pipeline", concurso_corte_train=None, nota="", origen=None):
    juegos = list(juegos or cfg_l.get("juegos", []))
    csvs = cu.sha256_csvs(cfg_l.get("data_dir", "Data"), juegos)
    h = cu.config_hash(cfg_l, cfg_f)
    with adb.conectar(db) as con:
        con.execute("INSERT OR REPLACE INTO config_runs(run_id,ts,origen,juegos,metodo,seed,config_hash,config_json,csv_sha256_json,"
                    "concurso_corte_train,nota) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (run_id, _ahora(), origen or adb.origen_actual(), json.dumps(juegos), metodo, int(cfg_l.get("seed", 0)), h,
                     json.dumps({"L": cfg_l, "F": cfg_f or {}}, default=str, sort_keys=True), json.dumps(csvs),
                     None if concurso_corte_train is None else int(concurso_corte_train), nota))
    return {"config_hash": h, "csv_sha256": csvs}


def reproducir_config(db, run_id):
    """Configuración EXACTA de una corrida previa: {cfg_l, cfg_f, juegos, metodo, seed, concurso_corte_train, csv_sha256,
    config_hash, datos_cambiaron:[juegos cuyo CSV actual ya no coincide]}. None si no existe."""
    with adb.conectar(db) as con:
        r = con.execute("SELECT * FROM config_runs WHERE run_id=?", (run_id,)).fetchone()
    if r is None:
        return None
    cfgs = json.loads(r["config_json"])
    csv0 = json.loads(r["csv_sha256_json"])
    juegos = json.loads(r["juegos"])
    ahora = cu.sha256_csvs(cfgs["L"].get("data_dir", "Data"), juegos)
    return {"cfg_l": cfgs["L"], "cfg_f": cfgs["F"], "juegos": juegos, "metodo": r["metodo"], "seed": r["seed"],
            "concurso_corte_train": r["concurso_corte_train"], "csv_sha256": csv0, "config_hash": r["config_hash"],
            "datos_cambiaron": [j for j in juegos if csv0.get(j) != ahora.get(j)], "origen": r["origen"], "ts": r["ts"]}


# ───────────────────────── caché ─────────────────────────
def clave_cache(accion, csv_sha256, config_hash):
    return hashlib.sha256(json.dumps([accion, csv_sha256, config_hash], sort_keys=True).encode()).hexdigest()


def cache_get(db, accion, csv_sha256, config_hash):
    k = clave_cache(accion, csv_sha256, config_hash)
    with adb.conectar(db) as con:
        r = con.execute("SELECT * FROM cache_resultados WHERE clave=?", (k,)).fetchone()
    return None if r is None else {"ts": r["ts"], "resumen": json.loads(r["resumen_json"])}


def cache_put(db, accion, csv_sha256, config_hash, resumen):
    if any(v is None for v in (csv_sha256 if isinstance(csv_sha256, (list, tuple)) else [csv_sha256])):
        return False                                    # sin huella de datos no se cachea (no se puede garantizar validez)
    k = clave_cache(accion, csv_sha256, config_hash)
    with adb.conectar(db) as con:
        con.execute("INSERT OR REPLACE INTO cache_resultados(clave,accion,csv_sha256,config_hash,ts,resumen_json) VALUES(?,?,?,?,?,?)",
                    (k, accion, json.dumps(csv_sha256, sort_keys=True), config_hash, _ahora(), json.dumps(resumen, default=str)))
    return True


def con_cache(db, accion, csv_sha256, config_hash, fn, usar_cache=True):
    """(resumen, acierto_cache). fn() debe devolver algo serializable en JSON."""
    if usar_cache:
        c = cache_get(db, accion, csv_sha256, config_hash)
        if c is not None:
            return c["resumen"], True
    r = fn()
    cache_put(db, accion, csv_sha256, config_hash, r)
    return r, False


# ───────────────────────── segundo plano con progreso persistente ─────────────────────────
def _upd(db, run_id, **kw):
    kw["ts_latido"] = _ahora()
    cols = ",".join(f"{k}=?" for k in kw)
    with adb.conectar(db) as con:
        con.execute(f"UPDATE progreso_runs SET {cols} WHERE run_id=?", (*kw.values(), run_id))


def lanzar_en_segundo_plano(db, run_id, titulo, tarea, sincrono=False):
    """tarea(progreso(fr,msg), log(txt)) → resultado serializable. Estado en `progreso_runs`. Devuelve run_id.
    Un hilo por run_id; relanzar un run_id aún vivo se rechaza."""
    with _LOCK:
        h = _HILOS.get(run_id)
        if h is not None and h.is_alive():
            raise RuntimeError(f"la corrida {run_id} ya está en ejecución")
    with adb.conectar(db) as con:
        con.execute("INSERT OR REPLACE INTO progreso_runs(run_id,titulo,estado,fraccion,mensaje,ts_inicio,ts_latido,ts_fin,log_cola,error) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?)", (run_id, titulo, "EJECUTANDO", 0.0, "iniciando", _ahora(), _ahora(), None, "", None))
    cola = []

    def prog(fr, msg=""):
        _upd(db, run_id, fraccion=float(min(1.0, max(0.0, fr))), mensaje=str(msg)[:300])

    def log(t):
        cola.append(f"[{time.strftime('%H:%M:%S')}] {t}")
        _upd(db, run_id, log_cola="\n".join(cola[-60:]))

    def correr():
        try:
            r = tarea(prog, log)
            _upd(db, run_id, estado="COMPLETA", fraccion=1.0, ts_fin=_ahora(), mensaje=str(r)[:300] if r is not None else "ok")
        except BaseException:
            _upd(db, run_id, estado="ERROR", ts_fin=_ahora(), error=traceback.format_exc()[-2000:])
    t = threading.Thread(target=correr, name=f"run-{run_id}", daemon=True)
    with _LOCK:
        _HILOS[run_id] = t
    t.start()
    if sincrono:
        t.join()
    return run_id


def leer_progreso(db, run_id=None, limite=20):
    with adb.conectar(db) as con:
        if run_id:
            rows = con.execute("SELECT * FROM progreso_runs WHERE run_id=?", (run_id,)).fetchall()
        else:
            rows = con.execute("SELECT * FROM progreso_runs ORDER BY ts_inicio DESC LIMIT ?", (limite,)).fetchall()
    return [dict(r) for r in rows]


def marcar_huerfanos(db, timeout_s=TIMEOUT_LATIDO_S):
    """EJECUTANDO sin hilo vivo en este proceso y sin latido reciente → INTERRUMPIDO. Devuelve los run_id marcados."""
    marcados = []
    ahora = datetime.datetime.now()
    for r in leer_progreso(db, limite=500):
        if r["estado"] != "EJECUTANDO":
            continue
        h = _HILOS.get(r["run_id"])
        vivo = h is not None and h.is_alive()
        edad = (ahora - datetime.datetime.fromisoformat(r["ts_latido"])).total_seconds()
        if not vivo and edad > timeout_s:
            _upd(db, r["run_id"], estado="INTERRUMPIDO", ts_fin=_ahora(), error="sin hilo vivo ni latido reciente (proceso reiniciado o cerrado)")
            marcados.append(r["run_id"])
    return marcados


# ───────────────────────── Lock & Seal ─────────────────────────
def _canon(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def ultimo_concurso_csv(data_dir, juego):
    sp = gs.spec(juego)
    ruta = os.path.join(data_dir, sp.archivo)
    if not os.path.exists(ruta):
        return None
    try:
        d = gs.cargar_sorteos(sp, data_dir=data_dir)
        return int(d["concurso"].max()) if len(d) else None
    except Exception:
        return None


def sellar_pronostico(db, juego, concurso_objetivo, boletos, data_dir="Data", config_hash="", seed=None, metodo="", run_id="",
                      nota=""):
    """Sella un pronóstico ANTES del sorteo. Rechaza si concurso_objetivo ≤ último concurso presente en el CSV (ya no sería
    ex-ante) o si faltan datos para comprobarlo. Devuelve {sello_id, sha256, ts_utc, payload}."""
    sp = gs.spec(juego)
    ult = ultimo_concurso_csv(data_dir, juego)
    if ult is None:
        raise ValueError(f"no se puede comprobar el último concurso de {juego} en {data_dir}: sin CSV legible, no se sella")
    if int(concurso_objetivo) <= ult:
        raise ValueError(f"concurso objetivo {concurso_objetivo} ≤ último concurso en el CSV ({ult}): el resultado ya es conocido, "
                         "no puede sellarse como pronóstico ex-ante")
    bol = []
    for b in boletos:
        b = [int(x) for x in b]
        if len(b) != sp.n or any(not (sp.vmin <= x < sp.vmin + sp.V) for x in b):
            raise ValueError(f"boleto inválido para {sp.clave}: {b}")
        if sp.tipo == "subset" and len(set(b)) != sp.n:
            raise ValueError(f"boleto con números repetidos: {b}")
        bol.append(sorted(b) if sp.tipo == "subset" else b)
    if not bol:
        raise ValueError("sin boletos que sellar")
    csv_sha = cu.sha256_csvs(data_dir, [sp.clave]).get(sp.clave)
    payload = {"juego": sp.clave, "concurso_objetivo": int(concurso_objetivo), "boletos": bol, "metodo": metodo, "seed": seed,
               "config_hash": config_hash, "csv_sha256": csv_sha, "ultimo_concurso_csv": ult, "run_id": run_id, "ts_utc": _utc(), "nota": nota}
    sha = hashlib.sha256(_canon(payload).encode("utf-8")).hexdigest()
    sid = f"SELLO-{sp.clave}-{int(concurso_objetivo)}-{sha[:10]}"
    with adb.conectar(db) as con:
        con.execute("INSERT INTO sellos(sello_id,ts_utc,juego,concurso_objetivo,sha256,payload_json,ultimo_concurso_csv,estado) VALUES(?,?,?,?,?,?,?,?)",
                    (sid, payload["ts_utc"], sp.clave, int(concurso_objetivo), sha, _canon(payload), ult, "SELLADO"))
    return {"sello_id": sid, "sha256": sha, "ts_utc": payload["ts_utc"], "payload": payload}


def verificar_sello(db, sello_id):
    """Recalcula el SHA-256 del payload guardado. {ok, sha256_guardado, sha256_recalculado}."""
    with adb.conectar(db) as con:
        r = con.execute("SELECT * FROM sellos WHERE sello_id=?", (sello_id,)).fetchone()
    if r is None:
        return {"ok": False, "motivo": "sello inexistente"}
    rec = hashlib.sha256(r["payload_json"].encode("utf-8")).hexdigest()
    return {"ok": rec == r["sha256"], "sha256_guardado": r["sha256"], "sha256_recalculado": rec, "ts_utc": r["ts_utc"]}


def evaluar_sello(db, sello_id, resultado):
    """Tras el sorteo: aciertos de cada boleto sellado. Verifica integridad antes. Un sello evalúa una sola vez."""
    v = verificar_sello(db, sello_id)
    if not v["ok"]:
        raise ValueError(f"el sello {sello_id} no pasa la verificación de integridad: {v}")
    with adb.conectar(db) as con:
        r = con.execute("SELECT * FROM sellos WHERE sello_id=?", (sello_id,)).fetchone()
    if r["estado"] == "EVALUADO":
        raise ValueError(f"el sello {sello_id} ya fue evaluado")
    sp = gs.spec(r["juego"])
    res = [int(x) for x in resultado]
    if len(res) != sp.n:
        raise ValueError(f"resultado con {len(res)} números; {sp.clave} requiere {sp.n}")
    P = json.loads(r["payload_json"])
    ac = [gs.aciertos(sp, b, res) for b in P["boletos"]]
    with adb.conectar(db) as con:
        con.execute("UPDATE sellos SET estado='EVALUADO', resultado_json=?, aciertos_json=?, ts_evaluado=? WHERE sello_id=?",
                    (json.dumps(res), json.dumps(ac), _ahora(), sello_id))
    return {"sello_id": sello_id, "resultado": res, "aciertos": ac, "mejor": max(ac)}


def historial_sellos(db, juego=None):
    with adb.conectar(db) as con:
        rows = con.execute("SELECT * FROM sellos" + (" WHERE juego=?" if juego else "") + " ORDER BY id DESC", (juego,) if juego else ()).fetchall()
    out = []
    for r in rows:
        P = json.loads(r["payload_json"])
        ac = json.loads(r["aciertos_json"]) if r["aciertos_json"] else None
        out.append({"sello_id": r["sello_id"], "juego": r["juego"], "concurso_objetivo": r["concurso_objetivo"], "ts_utc": r["ts_utc"],
                    "sha256": r["sha256"], "estado": r["estado"], "boletos": P["boletos"], "metodo": P.get("metodo"),
                    "run_id": P.get("run_id"), "resultado": json.loads(r["resultado_json"]) if r["resultado_json"] else None,
                    "aciertos": ac})
    return out


def mascara_aciertos(juego, boleto, resultado):
    """Lista de bool por posición del boleto (para pintar VERDE los aciertos tras el sorteo). subset: pertenece al resultado;
    posicional: coincide en la misma posición."""
    sp = gs.spec(juego)
    if sp.tipo == "subset":
        s = set(int(x) for x in resultado)
        return [int(x) in s for x in boleto]
    return [int(a) == int(b) for a, b in zip(boleto, resultado)]


# ───────────────────────── Health Check ─────────────────────────
def health_check(cfg_l, cfg_f=None, db=None, juegos=None):
    """Lista de comprobaciones {nombre, estado: OK|ADVERTENCIA|FALLO, detalle}. No modifica nada."""
    out = []

    def add(n, e, d=""):
        out.append({"nombre": n, "estado": e, "detalle": str(d)})
    add("Python", "OK" if sys.version_info >= (3, 9) else "FALLO", sys.version.split()[0])
    for m, oblig in (("numpy", 1), ("pandas", 1), ("scipy", 1), ("yaml", 1), ("sklearn", 1), ("streamlit", 0), ("torch", 0)):
        try:
            mod = __import__(m)
            add(f"Paquete {m}", "OK", getattr(mod, "__version__", ""))
        except Exception as e:
            add(f"Paquete {m}", "FALLO" if oblig else "ADVERTENCIA", f"no disponible ({type(e).__name__})" + ("" if oblig else "; opcional"))
    try:
        import torch
        add("GPU CUDA", "OK" if torch.cuda.is_available() else "ADVERTENCIA",
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else "sin CUDA: se usa CPU")
    except Exception:
        add("GPU CUDA", "ADVERTENCIA", "torch no instalado: se usa CPU")
    if cfg_f is not None:
        v = cu.validar_unificada(cfg_l, cfg_f)
        add("Configuración unificada", "OK" if v["ok"] else "FALLO",
            "coherente" if v["ok"] else "; ".join(v["errores"] + [f"conflicto {c['parametro']}: {c['valores']}" for c in v["conflictos"]]))
    data_dir = cfg_l.get("data_dir", "Data")
    for j in (juegos or cfg_l.get("juegos", [])):
        ruta = os.path.join(data_dir, gs.spec(j).archivo)
        if not os.path.exists(ruta):
            add(f"CSV {j}", "FALLO", f"no existe {ruta}")
            continue
        ult = ultimo_concurso_csv(data_dir, j)
        add(f"CSV {j}", "OK" if ult else "ADVERTENCIA", f"último concurso {ult}; sha256 {cu.sha256_archivo(ruta)[:12]}…" if ult else "ilegible")
    db = db or cfg_l.get("db")
    if db:
        try:
            adb.init_db(db)
            with adb.conectar(db) as con:
                ic = con.execute("PRAGMA integrity_check").fetchone()[0]
                faltan = [t for t in adb.TABLAS if con.execute("SELECT 1 FROM sqlite_master WHERE name=?", (t,)).fetchone() is None]
            add("SQLite integridad", "OK" if ic == "ok" else "FALLO", ic)
            add("SQLite tablas", "OK" if not faltan else "FALLO", "completas" if not faltan else f"faltan {faltan}")
        except Exception as e:
            add("SQLite", "FALLO", f"{type(e).__name__}: {e}")
    try:
        libre = shutil.disk_usage(os.path.dirname(os.path.abspath(db)) if db else ".").free / 1e9
        add("Espacio en disco", "OK" if libre > 1 else "ADVERTENCIA", f"{libre:.1f} GB libres")
    except Exception as e:
        add("Espacio en disco", "ADVERTENCIA", str(e))
    return out


def resumen_health(chk):
    return {"ok": sum(c["estado"] == "OK" for c in chk), "advertencias": sum(c["estado"] == "ADVERTENCIA" for c in chk),
            "fallos": sum(c["estado"] == "FALLO" for c in chk)}


# ───────────────────────── Modo sintético (verdad conocida) ─────────────────────────
def pipeline_sintetico(escenario="salto", juego="Chispazo", N=600, seed=0, B=99, intensidad=4.0, alpha=0.05):
    """Genera sorteos sintéticos con verdad conocida, corre la cadena de detección temporal y compara con lo esperado.
    NO toca datos reales ni el registro maestro `ejecuciones` (no contamina el Tablero). No es el pipeline de 7 modelos:
    valida la cadena de detección/multiplicidad de extremo a extremo."""
    import deteccion_temporal as dt
    sp = gs.spec(juego)
    if sp.tipo != "subset":
        raise ValueError("el modo sintético de detección temporal usa juegos de subconjunto")
    d = dt._escenario(sp, N, escenario, seed, intensidad)
    r = dt.detectar(d, sp, B=B, seed=seed, alpha=alpha)
    esperado_det = escenario in ("salto", "deriva", "burbuja")
    detecto = r["n_significativos"] > 0
    return {"escenario": escenario, "juego": sp.clave, "N": N, "seed": seed, "B": B, "esperado_detectar": esperado_det,
            "detecto": detecto, "coincide": detecto == esperado_det, "n_significativos": r["n_significativos"],
            "sin_resolucion": r["sin_resolucion"], "p_minimo_alcanzable": r["p_minimo_alcanzable"],
            "p_global": {k: v["p_bonferroni_familias"] for k, v in r["global"].items()},
            "nota": "Una sola réplica: 'coincide' no prueba calibración (ver validar_deteccion con muchas réplicas). "
                    "Con B pequeño el p mínimo es 1/(B+1) por familia."}


# ───────────────────────── utilidades para la UI ─────────────────────────
def huella_datos(data_dir, juegos):
    """Huella única de los CSV de los juegos (None si falta alguno: entonces no se usa caché)."""
    sh = cu.sha256_csvs(data_dir, juegos)
    if any(v is None for v in sh.values()):
        return None
    return hashlib.sha256(json.dumps(sh, sort_keys=True).encode()).hexdigest()


def corte_de_run(db, run_id):
    """Mayor concurso_corte_train guardado en run_meta para el run (None si no hay)."""
    with adb.conectar(db) as con:
        r = con.execute("SELECT MAX(concurso_corte_train) m FROM run_meta WHERE run_id=?", (run_id,)).fetchone()
    return None if r is None or r["m"] is None else int(r["m"])


def evaluar_sellos_pendientes(db, data_dir):
    """Evalúa los sellos SELLADO cuyo concurso objetivo ya está en el CSV. Devuelve [{sello_id, aciertos}] y errores."""
    hechos, errores = [], []
    for h in historial_sellos(db):
        if h["estado"] != "SELLADO":
            continue
        try:
            sp = gs.spec(h["juego"])
            d = gs.cargar_sorteos(sp, data_dir=data_dir)
            fila = d[d["concurso"] == h["concurso_objetivo"]]
            if not len(fila):
                continue
            res = [int(x) for x in gs.valores(fila, sp)[0]]
            hechos.append(evaluar_sello(db, h["sello_id"], res))
        except Exception as e:
            errores.append(f"{h['sello_id']}: {type(e).__name__}: {e}")
    return {"evaluados": hechos, "errores": errores}
