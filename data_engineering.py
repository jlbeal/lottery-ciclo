#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
data_engineering.py - LOTTERY 3.0: data lake de 6 capas, validación de esquema y linaje en SQLite.

  Data/01_raw_inmutable/<juego>/   copia del CSV descargado (Parquet si hay pyarrow/fastparquet; si no, CSV.gz) + manifiesto
                                   JSON con SHA-256 y fecha de descarga. NUNCA se sobrescribe: si el hash ya existe se reutiliza;
                                   `verificar_raw` detecta cualquier alteración posterior.
  Data/02_validated/               solo filas que pasan el esquema (Pandera si está instalado; si no, validador nativo con
                                   las mismas reglas: columnas, rangos, duplicados, fechas, números únicos por sorteo).
  Data/03_derived/                 suma, rango, día de la semana, código de sesión.
  Data/04_features/                indicadores Y (N,K) y frecuencia reciente/gap por número (solo pasado: sin fuga).
  Data/05_predictions/             probabilidades por número emitidas ANTES del sorteo (con run_id y modelo).
  Data/06_observed_outcomes/       resultados observados posteriores, para evaluar predicciones sin tocar las capas previas.
El linaje (hash de datos crudos, versión de reglas, semilla, configuración y métricas) se registra con
audit_db.registrar_experimento. La ruta Parquet/Pandera es opcional y NO se pudo ejecutar aquí (sin pyarrow ni pandera):
los fallbacks sí están probados.
"""
import datetime as _dt
import gzip
import hashlib
import importlib
import io
import json
import os
import shutil

import numpy as np
import pandas as pd

import games_spec as gs

CAPAS = ("01_raw_inmutable", "02_validated", "03_derived", "04_features", "05_predictions", "06_observed_outcomes")
VERSION_REGLAS_DEF = "reglas-2.x-games_spec"


class ErrorValidacion(ValueError):
    pass


def disponible(mod):
    try:
        importlib.import_module(mod)
        return True
    except Exception:
        return False


def motor_columnar():
    for m in ("pyarrow", "fastparquet"):
        if disponible(m):
            return m
    return None


def crear_estructura(base="Data"):
    for c in CAPAS:
        os.makedirs(os.path.join(base, c), exist_ok=True)
    return {c: os.path.join(base, c) for c in CAPAS}


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_archivo(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def escribir_tabla(df, ruta_sin_ext):
    """Escribe Parquet si hay motor; si no, CSV.gz. Devuelve la ruta real."""
    mot = motor_columnar()
    if mot:
        ruta = ruta_sin_ext + ".parquet"
        df.to_parquet(ruta, index=False)
    else:
        ruta = ruta_sin_ext + ".csv.gz"
        df.to_csv(ruta, index=False, compression="gzip")
    return ruta


def leer_tabla(ruta):
    if ruta.endswith(".parquet"):
        return pd.read_parquet(ruta)
    return pd.read_csv(ruta, compression="gzip" if ruta.endswith(".gz") else None)


# ---- capa 1 ---------------------------------------------------------------------------------------------------
def ingestar_raw(csv_ruta, juego, base="Data", fecha_descarga=None):
    """Copia inmutable con manifiesto. El hash es el de los bytes del CSV original (no del Parquet)."""
    crear_estructura(base)
    sha = sha256_archivo(csv_ruta)
    carpeta = os.path.join(base, CAPAS[0], juego)
    os.makedirs(carpeta, exist_ok=True)
    man_ruta = os.path.join(carpeta, f"{sha[:16]}.manifest.json")
    if os.path.exists(man_ruta):                                 # ya ingerida: no se sobrescribe
        with open(man_ruta, encoding="utf-8") as f:
            return json.load(f)
    df = pd.read_csv(csv_ruta)
    ruta = escribir_tabla(df, os.path.join(carpeta, sha[:16]))
    man = {"juego": juego, "archivo_origen": os.path.basename(csv_ruta), "sha256_csv": sha, "ruta_raw": ruta,
           "sha256_raw": sha256_archivo(ruta), "filas": int(len(df)), "columnas": list(map(str, df.columns)),
           "fecha_descarga": fecha_descarga or _dt.datetime.now().isoformat(timespec="seconds"),
           "formato": "parquet" if ruta.endswith(".parquet") else "csv.gz"}
    with open(man_ruta, "w", encoding="utf-8") as f:
        json.dump(man, f, indent=2, ensure_ascii=False)
    return man


def verificar_raw(man):
    """True si el archivo raw sigue idéntico al manifiesto."""
    return os.path.exists(man["ruta_raw"]) and sha256_archivo(man["ruta_raw"]) == man["sha256_raw"]


# ---- capa 2 ---------------------------------------------------------------------------------------------------
def esquema_pandera(sp):
    if not disponible("pandera"):
        return None
    import pandera as pa
    cols = {"concurso": pa.Column(int, pa.Check.ge(0), unique=True),
            "fecha": pa.Column(pa.DateTime, nullable=False)}
    for i in range(1, sp.n + 1):
        cols[f"n{i}"] = pa.Column(int, pa.Check.in_range(sp.vmin, sp.vmin + sp.V - 1))
    return pa.DataFrameSchema(cols, coerce=True)


def validar_nativo(df, sp):
    """Devuelve (df_valido, errores:list[str]). Reglas = las del esquema Pandera."""
    err = []
    cols = ["concurso", "fecha"] + [f"n{i}" for i in range(1, sp.n + 1)]
    faltan = [c for c in cols if c not in df.columns]
    if faltan:
        return df.iloc[0:0], [f"columnas faltantes: {faltan}"]
    d = df.copy()
    d["fecha"] = pd.to_datetime(d["fecha"], errors="coerce")
    mal = d["fecha"].isna()
    if mal.any():
        err.append(f"{int(mal.sum())} fechas no parseables")
    num = d[cols[2:]].apply(pd.to_numeric, errors="coerce")
    nonum = num.isna().any(axis=1)
    if nonum.any():
        err.append(f"{int(nonum.sum())} filas con valores no numéricos")
    rango = ((num < sp.vmin) | (num > sp.vmin + sp.V - 1)).any(axis=1)
    if rango.any():
        err.append(f"{int(rango.sum())} filas fuera de rango [{sp.vmin},{sp.vmin + sp.V - 1}]")
    dup_c = d["concurso"].duplicated(keep="first")
    if dup_c.any():
        err.append(f"{int(dup_c.sum())} concursos duplicados")
    rep = pd.Series(False, index=d.index)
    if sp.tipo == "subset":
        v = num.to_numpy()
        rep = pd.Series([len(set(r)) != len(r) for r in v], index=d.index)
        if rep.any():
            err.append(f"{int(rep.sum())} sorteos con números repetidos (sin reemplazo)")
    mala = mal | nonum | rango | dup_c | rep
    ok = d.loc[~mala].copy()
    ok[cols[2:]] = num.loc[~mala].astype(int)
    if len(ok) > 1 and not ok.sort_values("concurso")["fecha"].is_monotonic_increasing:
        err.append("fechas no monótonas respecto al concurso")
    return ok, err


def _a_formato_canonico(df, juego):
    """CSV oficial (CONCURSO, R1..Rn, FECHA…) → columnas canónicas (concurso, fecha, n1..nn). Si ya es canónico no cambia nada.
    Usa la misma normalización y era vigente que el resto del sistema (games_spec), para que todas las capas vean lo mismo."""
    sp = gs.spec(juego)
    canon = ["concurso", "fecha"] + [f"n{i}" for i in range(1, sp.n + 1)]
    if all(c in df.columns for c in canon):
        return df
    d, _ = gs.descartar_formato_previo(df, sp)
    d = gs.normalizar_df(d, sp, estricto=False)
    d, _ = gs.recortar_era_vigente(d, sp)
    return d


def validar(df, juego, estricto=False):
    sp = gs.spec(juego)
    esquema = esquema_pandera(sp)
    motor = "pandera" if esquema is not None else "nativo"
    ok, err = validar_nativo(df, sp)                              # el nativo filtra; pandera confirma si está
    if esquema is not None and len(ok):
        try:
            esquema.validate(ok, lazy=True)
        except Exception as e:                                    # pragma: no cover (ruta no ejecutada aquí)
            err.append(f"pandera: {str(e)[:300]}")
    if err and estricto:
        raise ErrorValidacion("; ".join(err))
    return ok.reset_index(drop=True), {"errores": err, "filas_entrada": int(len(df)), "filas_validas": int(len(ok)),
                                       "motor": motor}


# ---- capas 3-4 ---------------------------------------------------------------------------------------------------
def derivar(ok, juego):
    sp = gs.spec(juego)
    vals = ok[[f"n{i}" for i in range(1, sp.n + 1)]].to_numpy(int)
    d = ok.copy()
    d["suma"] = vals.sum(1)
    d["rango"] = vals.max(1) - vals.min(1)
    d["dia_semana"] = pd.to_datetime(d["fecha"]).dt.dayofweek
    try:
        d["sesion_cod"] = gs.sesion_codes(ok, sp)
    except Exception:
        d["sesion_cod"] = 0
    return d


def features(ok, juego, vida=50):
    """Indicadores Y y señales de pasado (EWMA, gap) alineadas al sorteo t usando solo sorteos < t."""
    sp = gs.spec(juego)
    Y = gs.indicadores(ok, sp)
    N, K = Y.shape
    a = 1 - 0.5 ** (1.0 / vida)
    e = np.full(K, sp.p0)
    ew = np.zeros((N, K))
    gap = np.zeros((N, K))
    g = np.zeros(K)
    for t in range(N):
        ew[t], gap[t] = e, g
        e = e + a * (Y[t] - e)
        g = np.where(Y[t] > 0, 0, g + 1)
    cols = {}
    for k in range(K):
        cols[f"y_{k}"] = Y[:, k].astype(np.int8)
        cols[f"ewma_{k}"] = ew[:, k].astype(np.float32)
        cols[f"gap_{k}"] = gap[:, k].astype(np.int32)
    out = pd.DataFrame(cols)
    out.insert(0, "concurso", ok["concurso"].to_numpy())
    return out


# ---- capas 5-6 ---------------------------------------------------------------------------------------------------
def guardar_predicciones(P, concursos, juego, run_id, modelo, base="Data"):
    crear_estructura(base)
    df = pd.DataFrame(np.asarray(P, np.float32), columns=[f"p_{k}" for k in range(np.asarray(P).shape[1])])
    df.insert(0, "concurso_objetivo", np.asarray(concursos))
    df["modelo"], df["run_id"], df["ts_emision"] = modelo, run_id, _dt.datetime.now().isoformat(timespec="seconds")
    return escribir_tabla(df, os.path.join(base, CAPAS[4], f"{juego}_{run_id}_{modelo}"))


def guardar_resultados_observados(ok_nuevos, juego, base="Data"):
    crear_estructura(base)
    sp = gs.spec(juego)
    ult = int(ok_nuevos["concurso"].max()) if len(ok_nuevos) else 0
    return escribir_tabla(ok_nuevos[["concurso", "fecha"] + [f"n{i}" for i in range(1, sp.n + 1)]],
                          os.path.join(base, CAPAS[5], f"{juego}_hasta_{ult}"))


# ---- orquestador + linaje ------------------------------------------------------------------------------------------
def correr_pipeline(csv_ruta, juego, base="Data", db=None, semilla=0, config=None, version_reglas=VERSION_REGLAS_DEF,
                    estricto=False, exp_id=None):
    """Ejecuta las capas 1-4 y registra el linaje. Devuelve dict con rutas, validación y hash."""
    import time
    t0 = time.time()
    man = ingestar_raw(csv_ruta, juego, base)
    raw = leer_tabla(man["ruta_raw"])
    raw = _a_formato_canonico(raw, juego)                          # el raw queda intacto; solo se normaliza lo que entra a la capa 2
    ok, rep = validar(raw, juego, estricto)
    if not len(ok):
        raise ErrorValidacion(f"{juego}: ninguna fila válida tras la validación ({'; '.join(rep['errores']) or 'sin detalle'})")
    p2 = escribir_tabla(ok, os.path.join(base, CAPAS[1], f"{juego}_{man['sha256_csv'][:16]}"))
    der = derivar(ok, juego)
    p3 = escribir_tabla(der, os.path.join(base, CAPAS[2], f"{juego}_{man['sha256_csv'][:16]}"))
    feat = features(ok, juego)
    p4 = escribir_tabla(feat, os.path.join(base, CAPAS[3], f"{juego}_{man['sha256_csv'][:16]}"))
    res = {"manifiesto": man, "validacion": rep, "rutas": {"raw": man["ruta_raw"], "validated": p2, "derived": p3,
                                                          "features": p4}, "hash_datos": man["sha256_csv"]}
    if db:
        import audit_db
        audit_db.init_db(db)
        audit_db.registrar_experimento(exp_id or f"DE_{juego}_{man['sha256_csv'][:12]}", juego, "data_engineering",
                                       hash_datos=man["sha256_csv"], version_reglas=version_reglas, semilla=semilla,
                                       config=config or {"formato": man["formato"], "validador": rep["motor"]},
                                       metricas={"filas_entrada": rep["filas_entrada"], "filas_validas": rep["filas_validas"],
                                                 "n_errores": len(rep["errores"])}, duracion_s=time.time() - t0,
                                       estado="OK" if not rep["errores"] else "OK_CON_ADVERTENCIAS", ruta=db)
    return res
