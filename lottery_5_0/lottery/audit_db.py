#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
audit_db.py - Registro de auditoría en SQLite (registros/auditoria_ejecuciones.db).

Tablas: db_updates, runs, predictions, tickets, evaluations, error_logs.
Los errores nunca se tragan: log_error imprime el traceback completo en stderr Y lo guarda en error_logs.
"""
import datetime
import hashlib
import json
import os
import sqlite3
import sys
import traceback
import uuid
from contextlib import contextmanager

import pandas as pd

DB_DEFECTO = os.path.join("registros", "auditoria_ejecuciones.db")

ESQUEMA = """
CREATE TABLE IF NOT EXISTS db_updates(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, juego TEXT, estado TEXT,
  filas_antes INTEGER, filas_despues INTEGER, ultimo_concurso INTEGER, detalle TEXT);
CREATE TABLE IF NOT EXISTS runs(
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT UNIQUE, ts TEXT, juego TEXT, modo TEXT,
  params_json TEXT, code_hash TEXT, resultado_json TEXT);
CREATE TABLE IF NOT EXISTS predictions(
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, ts TEXT, juego TEXT, concurso_objetivo INTEGER,
  sesion TEXT, modelo TEXT, scores_json TEXT, ticket_json TEXT, gate TEXT, estado TEXT DEFAULT 'pendiente');
CREATE TABLE IF NOT EXISTS tickets(
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, ts TEXT, juego TEXT, concurso_objetivo INTEGER,
  ticket_json TEXT, tipo TEXT);
CREATE TABLE IF NOT EXISTS evaluations(
  id INTEGER PRIMARY KEY AUTOINCREMENT, prediction_id INTEGER, ts TEXT, juego TEXT, concurso_objetivo INTEGER,
  modelo TEXT, hits INTEGER, logloss REAL, logloss_unif REAL, brier REAL, rank_pct REAL,
  e_value REAL, hedge_w REAL);
CREATE TABLE IF NOT EXISTS error_logs(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, contexto TEXT, tipo TEXT, mensaje TEXT, traceback TEXT);
CREATE TABLE IF NOT EXISTS replay_evaluations(
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, ts TEXT, juego TEXT, concurso INTEGER, sesion TEXT,
  modelo TEXT, boleto_predicho TEXT, resultado_real TEXT, hits INTEGER, logloss REAL, logloss_unif REAL,
  brier REAL, rank_pct REAL, e_value REAL, hedge_w REAL);
CREATE TABLE IF NOT EXISTS deep_audit_windows(
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, ts TEXT, juego TEXT, modelo TEXT, backend TEXT,
  ventana INTEGER, concurso_ini INTEGER, concurso_fin INTEGER, score REAL, recon REAL, kl REAL, deriva REAL,
  p_empirico REAL, q_bh REAL, anomalia INTEGER);
CREATE TABLE IF NOT EXISTS payloads(
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT UNIQUE, ts TEXT, juego TEXT, ruta TEXT, n_bytes INTEGER,
  omitidos TEXT);
CREATE TABLE IF NOT EXISTS run_meta(
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, ts TEXT, juego TEXT, concurso_objetivo INTEGER,
  concurso_corte_train INTEGER, csv_sha256 TEXT, metodo_principal TEXT, semilla INTEGER, dispositivo TEXT,
  precision TEXT, caracteristicas_avanzadas INTEGER, config_json TEXT, UNIQUE(run_id, juego));
CREATE TABLE IF NOT EXISTS run_layers(
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, juego TEXT, capa TEXT, ts TEXT, estado TEXT,
  UNIQUE(run_id, juego, capa));
CREATE TABLE IF NOT EXISTS capa4_modelos(
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, ts TEXT, juego TEXT, modelo TEXT, familia TEXT,
  hiperparametros_json TEXT, semilla INTEGER, combinacion_json TEXT, probabilidades_json TEXT, logloss REAL,
  delta_ll REAL, information_gain REAL, brier REAL, p_spa REAL, p_wrc REAL, estabilidad_binom REAL,
  honesty_gate TEXT, es_ensamble INTEGER DEFAULT 0, UNIQUE(run_id, juego, modelo));
CREATE TABLE IF NOT EXISTS capa5_boletos(
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, ts TEXT, juego TEXT, concurso_objetivo INTEGER,
  origen TEXT, boleto_json TEXT, presupuesto INTEGER, cobertura_json TEXT, indice_anticrowding REAL, ev REAL,
  detalle_json TEXT);
CREATE TABLE IF NOT EXISTS hipotesis(
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, ts TEXT, juego TEXT, descripcion TEXT, tipo TEXT, periodo TEXT,
  h0 TEXT, h1 TEXT, metodo TEXT, parametros_json TEXT, estadistico REAL, p_valor REAL, p_ajustado REAL,
  efecto_json TEXT, ic95_json TEXT, bayes_json TEXT, estabilidad INTEGER, holdout_json TEXT, prospectivo_json TEXT,
  estado TEXT, nivel_evidencia TEXT, concurso_registro INTEGER, direccion TEXT);
CREATE TABLE IF NOT EXISTS hipotesis_alternativas(
  id INTEGER PRIMARY KEY AUTOINCREMENT, hallazgo_id TEXT UNIQUE, run_id TEXT, ts TEXT, juego TEXT, hallazgo TEXT, nivel TEXT,
  resumen_json TEXT, informe_md TEXT);
CREATE TABLE IF NOT EXISTS hipotesis_familias(
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, ts TEXT, juego TEXT, m_examinadas INTEGER, periodo TEXT,
  resumen_json TEXT);
CREATE TABLE IF NOT EXISTS experimentos(
  id INTEGER PRIMARY KEY AUTOINCREMENT, exp_id TEXT UNIQUE, ts TEXT, juego TEXT, modulo TEXT, hash_datos TEXT,
  version_reglas TEXT, semilla INTEGER, config_json TEXT, metricas_json TEXT, hash_codigo TEXT, duracion_s REAL,
  estado TEXT);
CREATE TABLE IF NOT EXISTS integridad_archivos(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, juego TEXT, ruta TEXT, sha256 TEXT, tamano INTEGER, fuente TEXT,
  tipo TEXT, fecha_adquisicion TEXT, evento TEXT, nota TEXT);
CREATE TABLE IF NOT EXISTS evidencias(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, juego TEXT, concurso INTEGER, tipo TEXT, ruta TEXT, sha256 TEXT,
  evento TEXT, responsable TEXT, nota TEXT);
CREATE TABLE IF NOT EXISTS forense_resultados(
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, ts TEXT, juego TEXT, perfil TEXT, resumen_json TEXT,
  reporte_md TEXT, config_json TEXT);
CREATE TABLE IF NOT EXISTS config_runs(
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT UNIQUE, ts TEXT, origen TEXT, juegos TEXT, metodo TEXT, seed INTEGER,
  config_hash TEXT, config_json TEXT, csv_sha256_json TEXT, concurso_corte_train INTEGER, nota TEXT);
CREATE TABLE IF NOT EXISTS cache_resultados(
  id INTEGER PRIMARY KEY AUTOINCREMENT, clave TEXT UNIQUE, accion TEXT, csv_sha256 TEXT, config_hash TEXT, ts TEXT, resumen_json TEXT);
CREATE TABLE IF NOT EXISTS progreso_runs(
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT UNIQUE, titulo TEXT, estado TEXT, fraccion REAL, mensaje TEXT, ts_inicio TEXT, ts_latido TEXT,
  ts_fin TEXT, log_cola TEXT, error TEXT);
CREATE TABLE IF NOT EXISTS sellos(
  id INTEGER PRIMARY KEY AUTOINCREMENT, sello_id TEXT UNIQUE, ts_utc TEXT, juego TEXT, concurso_objetivo INTEGER,
  sha256 TEXT, payload_json TEXT, ultimo_concurso_csv INTEGER, estado TEXT, resultado_json TEXT, aciertos_json TEXT, ts_evaluado TEXT);
CREATE TABLE IF NOT EXISTS ejecuciones(
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, ts TEXT, juego TEXT, paso TEXT, estado TEXT, origen TEXT,
  ultimo_concurso INTEGER, detalle TEXT, UNIQUE(run_id, juego, paso));
CREATE INDEX IF NOT EXISTS ix_ejec ON ejecuciones(juego, paso, ts);
CREATE INDEX IF NOT EXISTS ix_pred ON predictions(juego, concurso_objetivo, estado);
CREATE INDEX IF NOT EXISTS ix_eval ON evaluations(juego, concurso_objetivo);
"""
CAPAS = ("capa_1_nulo", "capa_2_forense", "capa_3_exploracion", "capa_4_prediccion", "capa_5_economia_wheeling")
TABLAS = ("config_runs", "cache_resultados", "progreso_runs", "sellos", "ejecuciones", "integridad_archivos", "evidencias", "forense_resultados", "hipotesis", "hipotesis_alternativas", "hipotesis_familias", "experimentos", "run_meta", "run_layers", "capa4_modelos", "capa5_boletos", "db_updates", "runs", "predictions", "tickets", "evaluations", "error_logs", "replay_evaluations",
          "deep_audit_windows")


def _ts():
    return datetime.datetime.now().isoformat(timespec="seconds")


@contextmanager
def conectar(ruta=DB_DEFECTO):
    d = os.path.dirname(ruta)
    if d:
        os.makedirs(d, exist_ok=True)
    con = sqlite3.connect(ruta, timeout=120)
    con.row_factory = sqlite3.Row
    con.executescript(ESQUEMA)
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def init_db(ruta=DB_DEFECTO):
    with conectar(ruta):
        pass
    return ruta


def nuevo_run_id():
    return datetime.datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]


def hash_codigo(archivos):
    h = hashlib.sha256()
    for a in sorted(archivos):
        if os.path.exists(a):
            with open(a, "rb") as f:
                h.update(f.read())
    return h.hexdigest()[:16]


def log_error(contexto, exc=None, ruta=DB_DEFECTO, mostrar=True):
    """Imprime traceback completo en stderr y lo persiste. Seguro de llamar dentro de un except."""
    tb = traceback.format_exc() if exc is None or exc.__traceback__ is None else \
        "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    tipo = type(exc).__name__ if exc is not None else "Error"
    msg = str(exc) if exc is not None else ""
    if mostrar:
        sys.stderr.write(f"[ERROR][{contexto}] {tipo}: {msg}\n{tb}\n")
        sys.stderr.flush()
    try:
        with conectar(ruta) as con:
            con.execute("INSERT INTO error_logs(ts,contexto,tipo,mensaje,traceback) VALUES(?,?,?,?,?)",
                        (_ts(), contexto, tipo, msg, tb))
    except Exception:  # el logger jamás debe ocultar el error original
        sys.stderr.write("[ERROR][audit_db] no se pudo escribir en error_logs:\n" + traceback.format_exc())
    return tb


def log_db_update(juego, estado, filas_antes, filas_despues, ultimo_concurso, detalle="", ruta=DB_DEFECTO):
    try:
        registrar_paso("datos", juego, "datos", "ERROR" if "ERROR" in str(estado).upper() else "COMPLETA", ultimo_concurso, estado, ruta=ruta)
    except Exception:
        pass
    with conectar(ruta) as con:
        con.execute("INSERT INTO db_updates(ts,juego,estado,filas_antes,filas_despues,ultimo_concurso,detalle) "
                    "VALUES(?,?,?,?,?,?,?)",
                    (_ts(), juego, estado, filas_antes, filas_despues, ultimo_concurso, detalle))


def log_run(run_id, juego, modo, params, code_hash="", resultado=None, ruta=DB_DEFECTO):
    for j in [x for x in str(juego).split(",") if x]:                 # registro maestro común CLI/UI
        try:
            registrar_paso(run_id, j, "run:" + str(modo).split(":")[0], "INICIADA" if resultado is None else "FINALIZADA",
                           detalle=str(modo), ruta=ruta)
        except Exception:
            pass
    with conectar(ruta) as con:
        con.execute("INSERT OR REPLACE INTO runs(run_id,ts,juego,modo,params_json,code_hash,resultado_json) "
                    "VALUES(?,?,?,?,?,?,?)",
                    (run_id, _ts(), juego, modo, json.dumps(params, default=str, ensure_ascii=False), code_hash,
                     json.dumps(resultado, default=str, ensure_ascii=False) if resultado is not None else None))


def log_prediction(run_id, juego, concurso_objetivo, sesion, modelo, scores, ticket, gate="", ruta=DB_DEFECTO):
    """Persiste la predicción ANTES de conocer el sorteo objetivo. Devuelve el id."""
    with conectar(ruta) as con:
        cur = con.execute(
            "INSERT INTO predictions(run_id,ts,juego,concurso_objetivo,sesion,modelo,scores_json,ticket_json,gate,estado)"
            " VALUES(?,?,?,?,?,?,?,?,?,'pendiente')",
            (run_id, _ts(), juego, int(concurso_objetivo), sesion, modelo,
             json.dumps([float(x) for x in scores]), json.dumps([int(x) for x in ticket]), gate))
        return cur.lastrowid


def log_ticket(run_id, juego, concurso_objetivo, ticket, tipo="principal", ruta=DB_DEFECTO):
    with conectar(ruta) as con:
        con.execute("INSERT INTO tickets(run_id,ts,juego,concurso_objetivo,ticket_json,tipo) VALUES(?,?,?,?,?,?)",
                    (run_id, _ts(), juego, int(concurso_objetivo), json.dumps([int(x) for x in ticket]), tipo))


def pendientes(juego=None, ruta=DB_DEFECTO):
    q = "SELECT * FROM predictions WHERE estado='pendiente'"
    par = []
    if juego:
        q += " AND juego=?"
        par.append(juego)
    with conectar(ruta) as con:
        return [dict(r) for r in con.execute(q + " ORDER BY concurso_objetivo, id", par)]


def log_evaluation(prediction_id, juego, concurso_objetivo, modelo, hits, logloss, logloss_unif, brier, rank_pct,
                   e_value=None, hedge_w=None, ruta=DB_DEFECTO):
    with conectar(ruta) as con:
        con.execute("INSERT INTO evaluations(prediction_id,ts,juego,concurso_objetivo,modelo,hits,logloss,"
                    "logloss_unif,brier,rank_pct,e_value,hedge_w) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                    (prediction_id, _ts(), juego, int(concurso_objetivo), modelo, int(hits), float(logloss),
                     float(logloss_unif), float(brier), float(rank_pct), e_value, hedge_w))
        con.execute("UPDATE predictions SET estado='evaluada' WHERE id=?", (prediction_id,))


def log_replay(filas, ruta=DB_DEFECTO):
    """Guarda filas del REPLAY histórico (tabla aparte: nunca toca predictions/evaluations del bucle en vivo)."""
    if not filas:
        return 0
    with conectar(ruta) as con:
        con.executemany(
            "INSERT INTO replay_evaluations(run_id,ts,juego,concurso,sesion,modelo,boleto_predicho,resultado_real,"
            "hits,logloss,logloss_unif,brier,rank_pct,e_value,hedge_w) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [(f["run_id"], _ts(), f["juego"], int(f["concurso"]), f.get("sesion"), f["modelo"], f.get("boleto_predicho"),
              f.get("resultado_real"), int(f["hits"]), float(f["logloss"]), float(f["logloss_unif"]),
              float(f["brier"]), float(f["rank_pct"]), f.get("e_value"), f.get("hedge_w")) for f in filas])
    return len(filas)


def log_deep(filas, ruta=DB_DEFECTO):
    """Guarda las ventanas de la auditoría profunda (VAE+PatchTST o detector estadístico de respaldo)."""
    if not filas:
        return 0
    with conectar(ruta) as con:
        con.executemany(
            "INSERT INTO deep_audit_windows(run_id,ts,juego,modelo,backend,ventana,concurso_ini,concurso_fin,score,"
            "recon,kl,deriva,p_empirico,q_bh,anomalia) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [(f["run_id"], _ts(), f["juego"], f["modelo"], f["backend"], int(f["ventana"]), int(f["concurso_ini"]),
              int(f["concurso_fin"]), float(f["score"]), float(f["recon"]), float(f["kl"]), float(f["deriva"]),
              float(f["p_empirico"]), float(f["q_bh"]), int(f["anomalia"])) for f in filas])
    return len(filas)


def leer_tabla(nombre, ruta=DB_DEFECTO, juego=None, limite=None):
    if nombre not in TABLAS:
        raise ValueError(f"Tabla inválida: {nombre}")
    q = f"SELECT * FROM {nombre}"
    par = []
    if juego and nombre != "error_logs":
        q += " WHERE juego=?"
        par.append(juego)
    q += " ORDER BY id DESC"
    if limite:
        q += f" LIMIT {int(limite)}"
    with conectar(ruta) as con:
        return pd.read_sql_query(q, con, params=par)


def exportar(ruta_db=DB_DEFECTO, carpeta="registros", formato="csv"):
    """Exporta todas las tablas. formato: 'csv' (un archivo por tabla) o 'json' (uno solo)."""
    os.makedirs(carpeta, exist_ok=True)
    salidas = []
    datos = {t: leer_tabla(t, ruta_db) for t in TABLAS}
    if formato == "json":
        p = os.path.join(carpeta, "auditoria_export.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump({t: d.to_dict("records") for t, d in datos.items()}, f, ensure_ascii=False, indent=1,
                      default=str)
        return [p]
    for t, d in datos.items():
        p = os.path.join(carpeta, f"export_{t}.csv")
        d.to_csv(p, index=False, encoding="utf-8")
        salidas.append(p)
    return salidas


def actualizar_evaluacion(prediction_id, e_value=None, hedge_w=None, ruta=DB_DEFECTO):
    with conectar(ruta) as con:
        con.execute("UPDATE evaluations SET e_value=?, hedge_w=? WHERE prediction_id=?",
                    (e_value, hedge_w, int(prediction_id)))


def predicciones_juego(juego, solo_evaluadas=False, ruta=DB_DEFECTO):
    q = "SELECT * FROM predictions WHERE juego=?"
    if solo_evaluadas:
        q += " AND estado='evaluada'"
    with conectar(ruta) as con:
        return [dict(r) for r in con.execute(q + " ORDER BY concurso_objetivo, id", (juego,))]


# ----------------------------------------------------------------------------------------------
# Payload completo de una auditoría (para recargar la vista de resultados sin reejecutar)
# ----------------------------------------------------------------------------------------------
def guardar_payload(run_id, res, carpeta, ruta=DB_DEFECTO):
    """
    Serializa `res` ({juego: resultados}) en <carpeta>/<run_id>/payload.pkl y lo registra en `payloads`. Lo que no se
    pueda serializar (objetos de modelos, etc.) se omite clave por clave y queda anotado en `omitidos`: nunca se pierde
    toda la corrida por un objeto. pickle es seguro aquí porque el archivo lo escribe y lo lee el propio sistema en su
    carpeta local de resultados; no cargues payloads de origen desconocido.
    """
    import pickle
    limpio, omitidos = {}, []
    for j, r in (res or {}).items():
        d = {}
        for k, v in r.items():
            try:
                pickle.dumps(v, protocol=4)
                d[k] = v
            except Exception as e:
                omitidos.append(f"{j}.{k}: {type(e).__name__}")
        limpio[j] = d
    d_run = os.path.join(carpeta, run_id)
    os.makedirs(d_run, exist_ok=True)
    f = os.path.abspath(os.path.join(d_run, "payload.pkl"))
    tmp = f + ".tmp"
    import gzip
    with gzip.open(tmp, "wb", compresslevel=3) as fh:                # el payload real llega a >150 MB sin comprimir
        pickle.dump({"run_id": run_id, "ts": _ts(), "res": limpio}, fh, protocol=4)
    os.replace(tmp, f)                                           # escritura atómica: nunca queda un payload a medias
    with conectar(ruta) as con:
        con.execute("INSERT OR REPLACE INTO payloads(run_id,ts,juego,ruta,n_bytes,omitidos) VALUES(?,?,?,?,?,?)",
                    (run_id, _ts(), ",".join(limpio), f, os.path.getsize(f), "; ".join(omitidos)))
    return f


def ultimo_payload(ruta=DB_DEFECTO, carpeta_respaldo=None):
    """
    Última auditoría guardada: dict {run_id, ts, res, ruta} o None. Busca primero en la tabla `payloads` (más reciente
    cuyo archivo exista); si la tabla está vacía/borrada, busca el payload.pkl más reciente en `carpeta_respaldo`.
    Un archivo corrupto se salta (se prueba el anterior) en vez de romper la interfaz.
    """
    import glob
    import gzip
    import pickle
    cand = []
    try:
        with conectar(ruta) as con:
            cand = [r[0] for r in con.execute("SELECT ruta FROM payloads ORDER BY id DESC").fetchall()]
    except Exception:
        cand = []
    if carpeta_respaldo:
        extra = sorted(glob.glob(os.path.join(carpeta_respaldo, "*", "payload.pkl")), key=os.path.getmtime, reverse=True)
        cand += [os.path.abspath(e) for e in extra if os.path.abspath(e) not in cand]
    for f in cand:
        if not os.path.exists(f):
            continue
        try:
            with open(f, "rb") as fh:
                magia = fh.read(2)
            abre = gzip.open if magia == b"\x1f\x8b" else open      # acepta payloads viejos sin comprimir
            with abre(f, "rb") as fh:
                d = pickle.load(fh)
            d["ruta"] = f
            return d
        except Exception:
            continue
    return None


def ultimo_payload_id(ruta=DB_DEFECTO):
    """run_id del payload más reciente registrado (consulta barata para saber si hay algo más nuevo que lo cargado)."""
    try:
        with conectar(ruta) as con:
            r = con.execute("SELECT run_id FROM payloads ORDER BY id DESC LIMIT 1").fetchone()
        return r[0] if r else None
    except Exception:
        return None


# ----------------------------------------------------------------------------------------------
# Trazabilidad total: metadatos de reproducibilidad, estado de capas, Capa 4 por modelo, Capa 5 por boleto.
# Las tablas se crean con CREATE TABLE IF NOT EXISTS: una base existente se migra sola al conectar (no se borra nada).
# ----------------------------------------------------------------------------------------------
def _j(x):
    return json.dumps(x, default=str, ensure_ascii=False)


def _num(x):
    try:
        x = float(x)
        return None if x != x else x
    except Exception:
        return None


def guardar_meta(run_id, juego, concurso_objetivo=None, concurso_corte_train=None, csv_sha256="", metodo_principal="",
                 semilla=None, dispositivo="", precision="", caracteristicas_avanzadas=False, config=None,
                 ruta=DB_DEFECTO):
    with conectar(ruta) as con:
        con.execute(
            "INSERT OR REPLACE INTO run_meta(run_id,ts,juego,concurso_objetivo,concurso_corte_train,csv_sha256,"
            "metodo_principal,semilla,dispositivo,precision,caracteristicas_avanzadas,config_json) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (run_id, _ts(), juego, None if concurso_objetivo is None else int(concurso_objetivo),
             None if concurso_corte_train is None else int(concurso_corte_train), csv_sha256, metodo_principal,
             None if semilla is None else int(semilla), dispositivo, precision, int(bool(caracteristicas_avanzadas)),
             _j(config if config is not None else {})))


def leer_meta(run_id, juego, ruta=DB_DEFECTO):
    with conectar(ruta) as con:
        r = con.execute("SELECT * FROM run_meta WHERE run_id=? AND juego=?", (run_id, juego)).fetchone()
    if not r:
        return None
    d = dict(r)
    d["config"] = json.loads(d.get("config_json") or "{}")
    d["caracteristicas_avanzadas"] = bool(d["caracteristicas_avanzadas"])
    return d


def marcar_capa(run_id, juego, capa, estado="COMPLETA", ruta=DB_DEFECTO):
    if capa not in CAPAS:
        raise ValueError(f"capa desconocida: {capa}")
    if estado not in ("COMPLETA", "PENDIENTE"):
        raise ValueError("estado debe ser COMPLETA o PENDIENTE")
    with conectar(ruta) as con:
        con.execute("INSERT OR REPLACE INTO run_layers(run_id,juego,capa,ts,estado) VALUES(?,?,?,?,?)",
                    (run_id, juego, capa, _ts(), estado))
    try:
        registrar_paso(run_id, juego, capa, estado, ruta=ruta)
    except Exception:
        pass


def estado_capas(juegos, run_id=None, ruta=DB_DEFECTO):
    """
    {juego: {capa: 'COMPLETA'|'PENDIENTE'}}. Con run_id usa solo esa corrida; sin run_id toma, por juego y capa, la
    última marca COMPLETA en cualquier corrida (lo que realmente se tiene hecho del juego).
    """
    out = {j: {c: "PENDIENTE" for c in CAPAS} for j in juegos}
    q, par = "SELECT juego,capa,estado FROM run_layers", []
    if run_id:
        q += " WHERE run_id=?"
        par.append(run_id)
    with conectar(ruta) as con:
        for j, c, e in con.execute(q, par):
            if j in out and c in out[j] and e == "COMPLETA":
                out[j][c] = "COMPLETA"
    return out


def capas_faltantes(juegos, run_id=None, ruta=DB_DEFECTO):
    """{juego: [capas pendientes]} solo para los juegos con algo pendiente."""
    est = estado_capas(juegos, run_id, ruta)
    return {j: [c for c, e in v.items() if e != "COMPLETA"] for j, v in est.items()
            if any(e != "COMPLETA" for e in v.values())}


def guardar_capa4_modelo(run_id, juego, modelo, familia="", hiperparametros=None, semilla=0, combinacion=None,
                         probabilidades=None, logloss=None, delta_ll=None, information_gain=None, brier=None,
                         p_spa=None, p_wrc=None, estabilidad_binom=None, honesty_gate="", es_ensamble=False,
                         ruta=DB_DEFECTO):
    with conectar(ruta) as con:
        con.execute(
            "INSERT OR REPLACE INTO capa4_modelos(run_id,ts,juego,modelo,familia,hiperparametros_json,semilla,"
            "combinacion_json,probabilidades_json,logloss,delta_ll,information_gain,brier,p_spa,p_wrc,"
            "estabilidad_binom,honesty_gate,es_ensamble) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (run_id, _ts(), juego, modelo, familia, _j(hiperparametros or {}), None if semilla is None else int(semilla),
             None if combinacion is None else _j([int(x) for x in combinacion]),
             None if probabilidades is None else _j([float(x) for x in probabilidades]),
             _num(logloss), _num(delta_ll), _num(information_gain), _num(brier), _num(p_spa), _num(p_wrc),
             _num(estabilidad_binom), honesty_gate, int(bool(es_ensamble))))


def leer_capa4(run_id=None, juego=None, ruta=DB_DEFECTO):
    q, par = "SELECT * FROM capa4_modelos WHERE 1=1", []
    if run_id:
        q += " AND run_id=?"
        par.append(run_id)
    if juego:
        q += " AND juego=?"
        par.append(juego)
    with conectar(ruta) as con:
        return pd.DataFrame([dict(r) for r in con.execute(q + " ORDER BY id", par)])


def guardar_capa5_boletos(run_id, juego, boletos, concurso_objetivo=None, origen="", presupuesto=None, cobertura=None,
                          indices=None, evs=None, detalle=None, ruta=DB_DEFECTO):
    """Guarda cada boleto de una cobertura. `indices` y `evs` son listas paralelas a `boletos` (o None)."""
    presupuesto = len(boletos) if presupuesto is None else presupuesto
    with conectar(ruta) as con:
        for i, b in enumerate(boletos):
            con.execute(
                "INSERT INTO capa5_boletos(run_id,ts,juego,concurso_objetivo,origen,boleto_json,presupuesto,"
                "cobertura_json,indice_anticrowding,ev,detalle_json) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (run_id, _ts(), juego, None if concurso_objetivo is None else int(concurso_objetivo), origen,
                 _j([int(x) for x in b]), int(presupuesto), _j(cobertura) if cobertura is not None else None,
                 _num(indices[i]) if indices is not None else None, _num(evs[i]) if evs is not None else None,
                 _j(detalle) if detalle is not None else None))
    return len(boletos)


def leer_capa5(run_id=None, juego=None, ruta=DB_DEFECTO):
    q, par = "SELECT * FROM capa5_boletos WHERE 1=1", []
    if run_id:
        q += " AND run_id=?"
        par.append(run_id)
    if juego:
        q += " AND juego=?"
        par.append(juego)
    with conectar(ruta) as con:
        return pd.DataFrame([dict(r) for r in con.execute(q + " ORDER BY id", par)])


def ultimo_run_id(ruta=DB_DEFECTO):
    try:
        with conectar(ruta) as con:
            r = con.execute("SELECT run_id FROM run_meta ORDER BY id DESC LIMIT 1").fetchone()
            if not r:
                r = con.execute("SELECT run_id FROM payloads ORDER BY id DESC LIMIT 1").fetchone()
        return r[0] if r else None
    except Exception:
        return None


# ----------------------------------------------------------------------------------------------
# Registro permanente de hipótesis (Signal Discovery Engine) y linaje de experimentos (3.0)
# ----------------------------------------------------------------------------------------------
def registrar_familia(run_id, juego, m, resumen, periodo="", ruta=DB_DEFECTO):
    """Registra la familia completa examinada: también cuentan las hipótesis que NO dieron positivo (m total)."""
    with conectar(ruta) as con:
        con.execute("INSERT INTO hipotesis_familias(run_id,ts,juego,m_examinadas,periodo,resumen_json) VALUES(?,?,?,?,?,?)",
                    (run_id, _ts(), juego, int(m), periodo, _j(resumen)))


def registrar_hipotesis(run_id, juego, descripcion, tipo="", periodo="", h0="", h1="", metodo="", parametros=None,
                        estadistico=None, p_valor=None, p_ajustado=None, efecto=None, ic95=None, bayes=None,
                        estabilidad=None, holdout=None, prospectivo=None, estado="EXPLORATORIA_PENDIENTE",
                        nivel="DISCOVERED", concurso_registro=None, direccion="", db=DB_DEFECTO):
    with conectar(db) as con:
        cur = con.execute(
            "INSERT INTO hipotesis(run_id,ts,juego,descripcion,tipo,periodo,h0,h1,metodo,parametros_json,estadistico,"
            "p_valor,p_ajustado,efecto_json,ic95_json,bayes_json,estabilidad,holdout_json,prospectivo_json,estado,"
            "nivel_evidencia,concurso_registro,direccion) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (run_id, _ts(), juego, descripcion, tipo, periodo, h0, h1, metodo, _j(parametros or {}), _num(estadistico),
             _num(p_valor), _num(p_ajustado), _j(efecto or {}), _j(ic95 or []), _j(bayes) if bayes else None,
             None if estabilidad is None else int(bool(estabilidad)), _j(holdout or {}),
             _j(prospectivo) if prospectivo else None, estado, nivel,
             None if concurso_registro is None else int(concurso_registro), direccion))
        return cur.lastrowid


def listar_hipotesis(ruta=DB_DEFECTO, juego=None, estado=None):
    q, par = "SELECT * FROM hipotesis WHERE 1=1", []
    if juego:
        q += " AND juego=?"
        par.append(juego)
    if estado:
        q += " AND estado=?"
        par.append(estado)
    with conectar(ruta) as con:
        return pd.DataFrame([dict(r) for r in con.execute(q + " ORDER BY id", par)])


def actualizar_hipotesis(hid, estado, nivel, prospectivo=None, ruta=DB_DEFECTO):
    with conectar(ruta) as con:
        con.execute("UPDATE hipotesis SET estado=?, nivel_evidencia=?, prospectivo_json=? WHERE id=?",
                    (estado, nivel, _j(prospectivo) if prospectivo else None, int(hid)))


def registrar_experimento(exp_id, juego, modulo, hash_datos="", version_reglas="", semilla=None, config=None,
                          metricas=None, hash_codigo="", duracion_s=None, estado="OK", ruta=DB_DEFECTO):
    """Linaje de un experimento: hash de datos crudos, versión de reglas, semilla, config y métricas. También se registran
    los fallidos (estado='ERROR'): los resultados negativos no se esconden."""
    with conectar(ruta) as con:
        con.execute("INSERT OR REPLACE INTO experimentos(exp_id,ts,juego,modulo,hash_datos,version_reglas,semilla,"
                    "config_json,metricas_json,hash_codigo,duracion_s,estado) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                    (exp_id, _ts(), juego, modulo, hash_datos, version_reglas, None if semilla is None else int(semilla),
                     _j(config or {}), _j(metricas or {}), hash_codigo, _num(duracion_s), estado))


# ----------------------------------------------------------------------------------------------
# Registro maestro común (CLI y UI) y reconciliación del último estado REAL de cada juego y cada capa (4.1)
# ----------------------------------------------------------------------------------------------
PASOS = ("datos",) + CAPAS + ("signal_discovery", "forense_4_0", "produccion", "verificacion")
ORIGEN_HISTORICO = "Histórico (anterior al registro maestro)"


def origen_actual():
    """'UI' si la app Streamlit fijó LOTTERY_ORIGEN=UI; 'Consola CLI' en cualquier otro caso."""
    return "UI" if os.environ.get("LOTTERY_ORIGEN", "").upper() == "UI" else "Consola CLI"


def registrar_paso(run_id, juego, paso, estado="COMPLETA", ultimo_concurso=None, detalle="", origen=None, ruta=DB_DEFECTO):
    """UNA sola tabla (`ejecuciones`) donde CLI y UI anotan cada paso: (run_id, juego, paso) -> estado, origen y hora."""
    with conectar(ruta) as con:
        con.execute("INSERT OR REPLACE INTO ejecuciones(run_id,ts,juego,paso,estado,origen,ultimo_concurso,detalle) "
                    "VALUES(?,?,?,?,?,?,?,?)",
                    (run_id or "sin-run", _ts(), juego, paso, estado, origen or origen_actual(),
                     None if ultimo_concurso is None else int(ultimo_concurso), str(detalle)[:500]))


def _ts_archivo(ruta):
    return datetime.datetime.fromtimestamp(os.path.getmtime(ruta)).strftime("%Y-%m-%dT%H:%M:%S")


def obtener_ultima_ejecucion_completa(db_path=DB_DEFECTO, juegos=None, salida_dir="resultados", data_dir="Data",
                                      modelos_dir=None, monitor_dir=None):
    """
    Último estado REAL de cada juego y cada paso/capa, reconciliando TODAS las fuentes (en este orden de prioridad):
      1. `ejecuciones` (registro maestro: CLI y UI)   2. `run_layers`, `run_meta`, `capa4_modelos`, `capa5_boletos`,
      3. `hipotesis`/`experimentos` (Signal Discovery), `forense_resultados` (4.0), `predictions` (producción),
      4. archivos: resultados/*/<juego>_*.csv|md, modelos_entrenados/registro.json, monitor/tiempos_modelos.csv, CSV de Data/.
    A diferencia de la vista por run_id, aquí cada capa muestra la ÚLTIMA vez que se completó en CUALQUIER corrida (CLI o UI),
    con su run_id, hora, origen y de qué fuente salió. Devuelve:
      {"global": {run_id, ts, origen, ultimo_concurso_csv, estado}, "juegos": {j: {...}}, "faltantes": {j: [pasos]},
       "fuentes": {...}, "errores": [...]}
    """
    import glob
    import games_spec as gs
    juegos = list(juegos or gs.GAMES)
    modelos_dir = modelos_dir or "modelos_entrenados"
    monitor_dir = monitor_dir or os.path.join(os.path.dirname(os.path.abspath(db_path)), "monitor")
    errores = []
    out = {j: {"pasos": {p: {"estado": "PENDIENTE", "run_id": None, "ts": None, "origen": None, "fuente": None}
                         for p in PASOS}} for j in juegos}

    def poner(j, paso, estado, run_id, ts, origen, fuente, **extra):
        cur = out[j]["pasos"][paso]
        if cur["estado"] == "COMPLETA" and estado != "COMPLETA":
            return
        if cur["estado"] == "COMPLETA" and cur["ts"] and ts and str(ts) < str(cur["ts"]):
            return                                         # se queda con la más reciente
        out[j]["pasos"][paso] = {"estado": estado, "run_id": run_id, "ts": ts, "origen": origen, "fuente": fuente, **extra}

    # -- CSV de datos
    for j in juegos:
        try:
            d = gs.cargar_sorteos(j, data_dir)
            out[j]["ultimo_concurso_csv"] = int(d["concurso"].max())
            out[j]["ultima_fecha_csv"] = str(d["fecha"].iloc[-1])[:10]
            poner(j, "datos", "COMPLETA", None, _ts_archivo(os.path.join(data_dir, gs.spec(j).archivo)), None, "csv")
        except Exception as e:
            out[j]["ultimo_concurso_csv"] = None
            errores.append(f"datos:{j}: {type(e).__name__}: {e}")
    try:
        con = sqlite3.connect(db_path, timeout=30)
        con.row_factory = sqlite3.Row
        con.executescript(ESQUEMA)
        q = lambda sql, par=(): [dict(r) for r in con.execute(sql, par)]
    except Exception as e:
        return {"global": {"run_id": None, "ts": None, "origen": None, "ultimo_concurso_csv": None, "estado": "SIN BASE DE DATOS"},
                "juegos": out, "faltantes": {j: list(PASOS) for j in juegos}, "fuentes": {}, "errores": errores + [str(e)]}
    fuentes = {}
    try:
        ejec = q("SELECT * FROM ejecuciones ORDER BY ts")
        by = {(e["run_id"], e["juego"], e["paso"]): e for e in ejec}
        fuentes["ejecuciones"] = len(ejec)
        # 1. registro maestro
        for e in ejec:
            if e["juego"] in out and e["paso"] in PASOS:
                est = e["estado"] if e["estado"] in ("COMPLETA", "PENDIENTE", "ERROR") else "COMPLETA"
                poner(e["juego"], e["paso"], est, e["run_id"], e["ts"], e["origen"], "registro maestro")
        # 2. tablas de capas (corridas anteriores al registro maestro)
        for r in q("SELECT juego,capa,run_id,ts,estado FROM run_layers ORDER BY ts"):
            if r["juego"] in out and r["capa"] in PASOS and r["estado"] == "COMPLETA":
                m = by.get((r["run_id"], r["juego"], r["capa"]))
                poner(r["juego"], r["capa"], "COMPLETA", r["run_id"], r["ts"], m["origen"] if m else ORIGEN_HISTORICO, "run_layers")
        fuentes["run_layers"] = len(q("SELECT id FROM run_layers"))
        for r in q("SELECT juego,run_id,MAX(ts) ts,COUNT(*) n FROM capa5_boletos GROUP BY juego,run_id ORDER BY ts"):
            if r["juego"] in out:
                poner(r["juego"], "capa_5_economia_wheeling", "COMPLETA", r["run_id"], r["ts"], ORIGEN_HISTORICO, "capa5_boletos")
        # Capa 4 por modelo
        for j in juegos:
            c4 = q("SELECT * FROM capa4_modelos WHERE juego=? ORDER BY ts", (j,))
            if c4:
                ult = c4[-1]["run_id"]
                fila = [r for r in c4 if r["run_id"] == ult]
                poner(j, "capa_4_prediccion", "COMPLETA", ult, fila[-1]["ts"], ORIGEN_HISTORICO, "capa4_modelos")
                cand = [r for r in fila if not str(r["modelo"]).startswith(("Uniforme", "Ensamble")) and r["delta_ll"] is not None]
                gate = fila[-1]["honesty_gate"]
                best = max(cand, key=lambda r: r["delta_ll"]) if cand else None
                out[j]["honesty_gate"] = gate
                out[j]["n_modelos_capa4"] = len(fila)
                out[j]["mejor_modelo"] = (best["modelo"] if (best and gate == "ABIERTA") else "Uniforme (Honesty Gate CERRADA: sin señal)")
                out[j]["mejor_modelo_ref"] = best["modelo"] if best else None
                out[j]["delta_ll_mejor"] = best["delta_ll"] if best else None
                out[j]["p_spa"] = fila[-1]["p_spa"]
                uni = [r for r in fila if str(r["modelo"]).startswith("Uniforme")]
                comb = (best if (best and gate == "ABIERTA") else (uni[0] if uni else best))
                try:
                    out[j]["prediccion_principal"] = json.loads(comb["combinacion_json"]) if comb and comb["combinacion_json"] else None
                except Exception:
                    out[j]["prediccion_principal"] = None
                out[j]["prediccion_modelo"] = comb["modelo"] if comb else None
        # run_meta: corte de entrenamiento vs último concurso del CSV
        for j in juegos:
            mt = q("SELECT * FROM run_meta WHERE juego=? ORDER BY ts DESC LIMIT 1", (j,))
            if mt:
                out[j]["run_meta"] = {"run_id": mt[0]["run_id"], "ts": mt[0]["ts"], "concurso_objetivo": mt[0]["concurso_objetivo"],
                                      "corte_train": mt[0]["concurso_corte_train"]}
                out[j]["objetivo"] = mt[0]["concurso_objetivo"]
        # 3. Signal Discovery, Forense 4.0, producción
        for r in q("SELECT juego,run_id,MAX(ts) ts,COUNT(*) n FROM hipotesis GROUP BY juego ORDER BY ts"):
            if r["juego"] in out:
                m = by.get((r["run_id"], r["juego"], "signal_discovery"))
                poner(r["juego"], "signal_discovery", "COMPLETA", r["run_id"], r["ts"], m["origen"] if m else ORIGEN_HISTORICO, "hipotesis",
                      n_hipotesis=r["n"])
        for r in q("SELECT juego,run_id,perfil,ts,resumen_json FROM forense_resultados ORDER BY ts"):
            if r["juego"] in out:
                nivel = None
                try:
                    nivel = json.loads(r["resumen_json"]).get("nivel_global")
                except Exception:
                    pass
                m = by.get((r["run_id"], r["juego"], "forense_4_0"))
                poner(r["juego"], "forense_4_0", "COMPLETA", r["run_id"], r["ts"], m["origen"] if m else ORIGEN_HISTORICO,
                      "forense_resultados", nivel=nivel, perfil=r["perfil"])
        for r in q("SELECT juego,run_id,MAX(ts) ts,MAX(concurso_objetivo) obj,COUNT(*) n FROM predictions WHERE gate='PRODUCCION' GROUP BY juego,run_id ORDER BY ts"):
            if r["juego"] in out:
                m = by.get((r["run_id"], r["juego"], "produccion"))
                poner(r["juego"], "produccion", "COMPLETA", r["run_id"], r["ts"], m["origen"] if m else ORIGEN_HISTORICO, "predictions",
                      concurso_objetivo=r["obj"])
        for j in juegos:
            pr = q("SELECT * FROM predictions WHERE juego=? ORDER BY id DESC LIMIT 1", (j,))
            if pr:
                out[j]["ultima_prediccion"] = {"run_id": pr[0]["run_id"], "ts": pr[0]["ts"], "concurso_objetivo": pr[0]["concurso_objetivo"],
                                               "modelo": pr[0]["modelo"], "gate": pr[0]["gate"], "boleto": pr[0]["ticket_json"]}
                out[j].setdefault("objetivo", pr[0]["concurso_objetivo"])
                if not out[j].get("honesty_gate") and pr[0]["gate"] in ("ABIERTA", "CERRADA"):
                    out[j]["honesty_gate"] = pr[0]["gate"]
            ev = q("SELECT COUNT(*) n, MAX(ts) ts FROM evaluations WHERE juego=?", (j,))
            if ev and ev[0]["n"]:
                poner(j, "verificacion", "COMPLETA", None, ev[0]["ts"], ORIGEN_HISTORICO, "evaluations")
        # actualizaciones de datos (último concurso conocido por la base)
        for j in juegos:
            du = q("SELECT * FROM db_updates WHERE juego=? ORDER BY id DESC LIMIT 1", (j,))
            if du:
                out[j]["db_update"] = {"ts": du[0]["ts"], "estado": du[0]["estado"], "ultimo_concurso": du[0]["ultimo_concurso"]}
        # errores recientes por juego
        out_err = q("SELECT ts,contexto,mensaje FROM error_logs ORDER BY id DESC LIMIT 200")
        for j in juegos:
            out[j]["errores_recientes"] = [e for e in out_err if j.lower() in str(e["contexto"]).lower()][:3]
    except Exception as e:
        errores.append(f"sqlite: {type(e).__name__}: {e}")
    finally:
        con.close()
    # 4. archivos en disco
    try:
        for j in juegos:
            f = os.path.join(salida_dir, "forense_tesis", f"{j}_bateria.csv")
            if os.path.exists(f):
                for c in ("capa_1_nulo", "capa_2_forense"):
                    poner(j, c, "COMPLETA", None, _ts_archivo(f), ORIGEN_HISTORICO, "archivo CSV")
            f = os.path.join(salida_dir, "capa4", f"{j}_modelos.csv")
            if os.path.exists(f):
                poner(j, "capa_4_prediccion", "COMPLETA", None, _ts_archivo(f), ORIGEN_HISTORICO, "archivo CSV")
            f = os.path.join(salida_dir, "signal_discovery", f"{j}_hallazgos.csv")
            if os.path.exists(f):
                poner(j, "signal_discovery", "COMPLETA", None, _ts_archivo(f), "Consola CLI", "archivo CSV")
            fs = sorted(glob.glob(os.path.join(salida_dir, "forense_4_0", f"{j}_*.md")), key=os.path.getmtime)
            if fs:
                poner(j, "forense_4_0", "COMPLETA", None, _ts_archivo(fs[-1]), "Consola CLI", "archivo informe")
        reg = os.path.join(modelos_dir, "registro.json")
        if os.path.exists(reg):
            rj = json.load(open(reg, encoding="utf-8"))
            for j in juegos:
                ms = rj.get(j) or {}
                if ms:
                    ts = max((v.get("fecha") or "" for v in ms.values() if isinstance(v, dict)), default="")
                    poner(j, "produccion", "COMPLETA", None, ts or _ts_archivo(reg), ORIGEN_HISTORICO, "modelos_entrenados",
                          n_modelos_guardados=len(ms))
        tm = os.path.join(monitor_dir, "tiempos_modelos.csv")
        if os.path.exists(tm):
            import pandas as pd
            t = pd.read_csv(tm)
            fuentes["tiempos_modelos"] = len(t)
            for j in juegos:
                tj = t[t["juego"] == j]
                if len(tj):
                    r_ult = tj["run_id"].iloc[-1]
                    x = tj[tj["run_id"] == r_ult]
                    out[j]["tiempos"] = {"run_id": r_ult, "fecha": str(x["fecha"].iloc[-1]), "n_modelos": int(x["modelo"].nunique()),
                                         "seg_total": round(float(x["seg"].sum()), 1), "n_error": int((x["estado"] != "ok").sum())}
                    if out[j]["pasos"]["capa_4_prediccion"]["estado"] != "COMPLETA" and int((x["estado"] == "ok").sum()):
                        poner(j, "capa_4_prediccion", "COMPLETA", r_ult, str(x["fecha"].iloc[-1]), ORIGEN_HISTORICO, "tiempos_modelos.csv")
    except Exception as e:
        errores.append(f"archivos: {type(e).__name__}: {e}")
    # resumen por juego y global
    faltantes, ts_max, ref = {}, "", None
    for j in juegos:
        o = out[j]
        o["faltantes"] = [p for p in PASOS if o["pasos"][p]["estado"] != "COMPLETA" and p not in ("verificacion",)]
        if o["faltantes"]:
            faltantes[j] = o["faltantes"]
        rm = o.get("run_meta")
        o["datos_nuevos_tras_entrenar"] = bool(rm and rm.get("corte_train") and o.get("ultimo_concurso_csv")
                                              and o["ultimo_concurso_csv"] > rm["corte_train"])
        o["confianza"] = ("Sin evidencia de señal (Nulo/Uniforme)" if o.get("honesty_gate") != "ABIERTA" else "Exploratorio débil: validar con sorteos futuros")
        for p in PASOS:
            x = o["pasos"][p]
            if p in ("datos",):
                continue
            if x["ts"] and str(x["ts"]) >= ts_max and x["estado"] == "COMPLETA":
                ts_max, ref = str(x["ts"]), (j, p, x)
    ult_csv = [o.get("ultimo_concurso_csv") for o in out.values() if o.get("ultimo_concurso_csv")]
    glob_ = {"run_id": ref[2]["run_id"] if ref else None, "ts": ts_max or None, "origen": ref[2]["origen"] if ref else None,
             "paso": ref[1] if ref else None, "juego": ref[0] if ref else None, "ultimo_concurso_csv": max(ult_csv) if ult_csv else None,
             "estado": ("SIN EJECUCIONES" if not ref else ("COMPLETO" if not faltantes else f"INCOMPLETO: faltan pasos en {len(faltantes)} juego(s)"))}
    return {"global": glob_, "juegos": out, "faltantes": faltantes, "fuentes": fuentes, "errores": errores}
