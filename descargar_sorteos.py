#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
descargar_sorteos.py - Descarga/actualiza los históricos oficiales de 7 juegos y verifica frescura.

  Melate, Revancha, Revanchita, Melate-Retro, Chispazo, Tris, Gana-Gato  ->  Data/<Juego>.csv

Mecanismo (Melate/Retro verificados en entregas anteriores): Home/Historicos?ARHP=<base64 UTF-16LE del nombre>
devuelve el CSV. Para Chispazo, Tris y Gana Gato el nombre ARHP y las páginas son SUPUESTOS (no verificados
desde el entorno de desarrollo, que no tiene salida a ese sitio): si el enlace no se encuentra en la página se
construye con el mismo esquema y, si el servidor responde otra cosa, el error se muestra completo (no se oculta).

Protecciones antes de sobrescribir: CSV real (no HTML), columnas válidas por juego (R1.. o F1..: Revanchita
usa F1..F6), sin retroceso de CONCURSO, sin copia de otro juego (misma_serie), respaldo fechado y os.replace.

API principal:  verificar_y_actualizar_datos(juegos, auto_actualizar=True)  -> lista de dicts
   estado: 'AL DÍA' | 'DESACTUALIZADO' | 'SIN ARCHIVO' | 'ERROR'
"""
import argparse
import base64
import datetime
import io
import os
import shutil
import sys
import tempfile
import time
import traceback
from urllib.parse import parse_qs, quote, unquote, urlparse

import pandas as pd

import audit_db
import games_spec as gs

try:
    import requests
    from bs4 import BeautifulSoup
except Exception:  # se informa de forma explícita al intentar descargar
    requests = None
    BeautifulSoup = None

BASE = "https://www.loterianacional.gob.mx"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/122.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,text/csv,*/*;q=0.8",
    "Accept-Language": "es-MX,es;q=0.9,en;q=0.8",
}
PAGINAS = {  # páginas donde buscar los enlaces; Chispazo/Tris/Gana-Gato son supuestos
    "Melate": "/Melate/Resultados", "Revancha": "/Melate/Resultados", "Revanchita": "/Melate/Resultados",
    "Melate-Retro": "/MelateRetro/Resultados", "Chispazo": "/Chispazo/Resultados", "Tris": "/Tris/Resultados",
    "Gana-Gato": "/GanaGato/Resultados",
}
FAMILIA_MELATE = ("Revancha", "Revanchita")


# ----------------------------------------------------------------------------------------------
# Funciones puras (se prueban sin red)
# ----------------------------------------------------------------------------------------------
def codificar_arhp(nombre):
    return base64.b64encode(nombre.encode("utf-16le")).decode("ascii")


def decodificar_arhp(valor):
    try:
        return base64.b64decode(unquote(valor)).decode("utf-16le")
    except Exception:
        return None


def url_historico(nombre):
    return f"{BASE}/Home/Historicos?ARHP={quote(codificar_arhp(nombre), safe='')}"


def _normaliza(txt):
    return "".join(ch for ch in str(txt).lower() if ch.isalnum())


def enlaces_historicos(html):
    if BeautifulSoup is None:
        raise RuntimeError("falta beautifulsoup4 (pip install beautifulsoup4)")
    out = {}
    for a in BeautifulSoup(html, "html.parser").find_all("a", href=True):
        href = a["href"].strip()
        if "historicos" not in href.lower() or "arhp" not in href.lower():
            continue
        url = href if href.startswith("http") else BASE + (href if href.startswith("/") else "/" + href)
        arhp = parse_qs(urlparse(url).query).get("ARHP", [None])[0]
        nombre = decodificar_arhp(arhp) if arhp else None
        if nombre:
            out[nombre] = url
    return out


def es_csv_valido(contenido):
    inicio = contenido[:300].lower()
    return not (b"<!doctype html" in inicio or b"<html" in inicio or b"<head" in inicio)


def validar_csv(contenido, juego):
    """DataFrame crudo si el CSV sirve para `juego`; si no, ValueError con el motivo.
    Revanchita se acepta con F1..F6 (y R1..R6): lo decide games_spec.detectar_columnas."""
    sp = gs.spec(juego)
    if not es_csv_valido(contenido):
        raise ValueError("el servidor devolvió una página HTML (no un CSV)")
    try:
        df = pd.read_csv(io.StringIO(contenido.decode("utf-8-sig", errors="replace")))
    except Exception as e:
        raise ValueError(f"no se pudo leer como CSV: {e}")
    gs.detectar_columnas(df, sp)  # lanza ValueError con las columnas presentes
    cc = gs._col(df, ["CONCURSO", "SORTEO", "NUM_SORTEO"])
    cf = gs._col(df, ["FECHA", "FECHA_SORTEO", "DATE"])
    if cc is None or cf is None:
        raise ValueError(f"faltan CONCURSO/FECHA (columnas recibidas: {list(df.columns)[:10]})")
    df = df.copy()
    df[cc] = pd.to_numeric(df[cc], errors="coerce")
    df = df.dropna(subset=[cc])
    if df.empty:
        raise ValueError("el CSV no tiene sorteos")
    if cc != "CONCURSO":
        df = df.rename(columns={cc: "CONCURSO"})
    return df


def misma_serie(df_a, juego_a, df_b, juego_b, n=20):
    """True si los últimos n concursos comunes tienen los mismos números (copia de otro juego).
    Funciona aunque los prefijos difieran (R1..R6 vs F1..F6)."""
    try:
        ca = gs.detectar_columnas(df_a, juego_a)
        cb = gs.detectar_columnas(df_b, juego_b)
    except ValueError:
        return False
    a = df_a.sort_values("CONCURSO").tail(n).set_index("CONCURSO")[ca]
    b = df_b.sort_values("CONCURSO").tail(n).set_index("CONCURSO")[cb]
    com = a.index.intersection(b.index)
    if len(com) < 5:
        return False
    return bool((a.loc[com].to_numpy() == b.loc[com].to_numpy()).all())


def ultimo_sorteo(df):
    d = df.sort_values("CONCURSO").iloc[-1]
    cf = gs._col(df, ["FECHA", "FECHA_SORTEO", "DATE"])
    return int(d["CONCURSO"]), str(d[cf]) if cf else ""


# ----------------------------------------------------------------------------------------------
# Frescura
# ----------------------------------------------------------------------------------------------
def dias_de_sorteo(draws, ultimos=60):
    """Días de la semana (0=lunes) en que hay sorteo, inferidos de los últimos `ultimos` días con datos."""
    f = draws["fecha"].dropna().dt.date.drop_duplicates().tail(ultimos)
    if f.empty:
        return set(range(7))
    cnt = pd.Series([x.weekday() for x in f]).value_counts(normalize=True)
    dias = set(int(k) for k, v in cnt.items() if v >= 0.10)
    return dias or set(range(7))


def fecha_esperada(draws, sp, ahora=None):
    """Fecha del sorteo más reciente que YA debería estar publicado a `ahora` (hora local)."""
    sp = gs.spec(sp)
    ahora = ahora or datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=-6))).replace(tzinfo=None)
    dias = dias_de_sorteo(draws)
    h_pub = (max(sp.horas) + 2) if sp.horas else 23  # margen de publicación tras el último sorteo del día
    d = ahora.date()
    if ahora.hour < h_pub:
        d -= datetime.timedelta(days=1)
    for _ in range(10):
        if d.weekday() in dias:
            return d
        d -= datetime.timedelta(days=1)
    return d


def estado_datos(juego, data_dir="Data", ahora=None):
    sp = gs.spec(juego)
    ruta = os.path.join(data_dir, sp.archivo)
    if not os.path.exists(ruta):
        return {"juego": juego, "estado": "SIN ARCHIVO", "ultimo_concurso": None, "ultima_fecha": None,
                "esperada": None, "dias_atraso": None, "filas": 0, "detalle": f"no existe {ruta}"}
    try:
        d = gs.cargar_sorteos(sp, data_dir, estricto=False)
        esp = fecha_esperada(d, sp, ahora)
        ult = d["fecha"].max().date()
        atraso = (esp - ult).days
        return {"juego": juego, "estado": "AL DÍA" if atraso <= 0 else "DESACTUALIZADO",
                "ultimo_concurso": int(d["concurso"].max()), "ultima_fecha": str(ult), "esperada": str(esp),
                "dias_atraso": max(0, atraso), "filas": int(len(d)), "detalle": ""}
    except Exception as e:
        return {"juego": juego, "estado": "ERROR", "ultimo_concurso": None, "ultima_fecha": None,
                "esperada": None, "dias_atraso": None, "filas": 0,
                "detalle": f"{type(e).__name__}: {e}\n{traceback.format_exc()}"}


# ----------------------------------------------------------------------------------------------
# Red
# ----------------------------------------------------------------------------------------------
def _get(session, url, reintentos=3, timeout=30):
    ultimo = None
    for i in range(reintentos):
        try:
            r = session.get(url, timeout=timeout)
            r.raise_for_status()
            return r
        except Exception as e:
            ultimo = e
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"no se pudo descargar {url}: {ultimo}")


def _reemplazar_archivo(tmp, destino, intentos=6, espera=1.0):
    """
    os.replace atómico con reintentos. En Windows falla con PermissionError [WinError 5] si el archivo destino
    está abierto (Excel, vista previa) o lo está escaneando el antivirus justo en ese instante.
    Si tras los reintentos sigue bloqueado, borra el temporal y lanza un error con instrucciones claras.
    """
    ultimo = None
    for i in range(intentos):
        try:
            os.replace(tmp, destino)
            return
        except PermissionError as e:
            ultimo = e
            time.sleep(espera * (i + 1))
    try:
        os.remove(tmp)
    except OSError:
        pass
    raise PermissionError(f"No se pudo escribir {destino} tras {intentos} intentos (Windows lo tiene bloqueado). "
                          f"Cierra el archivo si lo tienes abierto en Excel y vuelve a intentar. Detalle: {ultimo}")


def descargar_juego(juego, data_dir="Data", session=None, cache_paginas=None, backup=True, forzar=False,
                    descargados=None, db=audit_db.DB_DEFECTO):
    """Descarga un juego. Devuelve dict con estado 'ok'|'error'. Los errores se registran con traceback."""
    sp = gs.spec(juego)
    cache_paginas = {} if cache_paginas is None else cache_paginas
    descargados = {} if descargados is None else descargados
    destino = os.path.join(data_dir, sp.archivo)
    filas_antes = 0
    try:
        if requests is None:
            raise RuntimeError("falta la librería requests (pip install requests beautifulsoup4)")
        os.makedirs(data_dir, exist_ok=True)
        if session is None:
            session = requests.Session()
            session.headers.update(HEADERS)
        pag = BASE + PAGINAS[juego]
        if pag not in cache_paginas:
            try:
                cache_paginas[pag] = enlaces_historicos(_get(session, pag).text)
            except Exception as e:  # la página puede no existir: se usa el enlace construido
                sys.stderr.write(f"[AVISO] {juego}: no se pudo leer {pag}: {e}\n")
                cache_paginas[pag] = {}
        url = next((u for n, u in cache_paginas[pag].items() if _normaliza(n) == _normaliza(sp.arhp)), None)
        if url is None:
            url = url_historico(sp.arhp)
        df = validar_csv(_get(session, url, timeout=60).content, juego)
        if juego in FAMILIA_MELATE and "Melate" in descargados and \
                misma_serie(df, juego, descargados["Melate"], "Melate"):
            raise ValueError("el archivo es idéntico a Melate (el servidor no distinguió el juego); se conserva el tuyo")
        descargados[juego] = df
        viejo = pd.read_csv(destino) if os.path.exists(destino) else None
        n_nuevos = len(df)
        if viejo is not None and "CONCURSO" in viejo.columns:
            filas_antes = len(viejo)
            viejo["CONCURSO"] = pd.to_numeric(viejo["CONCURSO"], errors="coerce")
            uv, un = int(viejo["CONCURSO"].max()), int(df["CONCURSO"].max())
            if un < uv and not forzar:
                raise ValueError(f"el archivo nuevo termina en {un} y el tuyo en {uv}; no se sobrescribe (--forzar)")
            if len(df) < 0.98 * len(viejo) and not forzar:
                raise ValueError(f"el archivo nuevo tiene {len(df)} filas y el tuyo {len(viejo)}; no se sobrescribe")
            n_nuevos = max(0, un - uv)
            if un == uv and len(df) == len(viejo) and not forzar:
                # sin cambios: no se hace backup ni se sobrescribe (evita PermissionError con el CSV abierto y
                # backups idénticos)
                uc, uf = ultimo_sorteo(df)
                audit_db.log_db_update(juego, "sin_cambios", filas_antes, filas_antes, uc,
                                       f"nuevos=0; {url}", db)
                return {"juego": juego, "estado": "ok", "ultimo_concurso": uc, "fecha": uf, "nuevos": 0,
                        "filas": len(df)}
        if backup and os.path.exists(destino):
            os.makedirs(os.path.join(data_dir, "backup"), exist_ok=True)
            marca = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            shutil.copy2(destino, os.path.join(data_dir, "backup", f"{sp.archivo}.{marca}.csv"))
        fd, tmp = tempfile.mkstemp(suffix=".csv", dir=data_dir)
        os.close(fd)
        df.to_csv(tmp, index=False)
        _reemplazar_archivo(tmp, destino)
        uc, uf = ultimo_sorteo(df)
        audit_db.log_db_update(juego, "descargado", filas_antes, len(df), uc, f"nuevos={n_nuevos}; {url}", db)
        return {"juego": juego, "estado": "ok", "ultimo_concurso": uc, "fecha": uf, "nuevos": n_nuevos,
                "filas": len(df)}
    except Exception as e:
        tb = audit_db.log_error(f"descargar:{juego}", e, db)
        try:
            audit_db.log_db_update(juego, "error", filas_antes, filas_antes, None, f"{type(e).__name__}: {e}", db)
        except Exception:
            pass
        return {"juego": juego, "estado": "error", "motivo": f"{type(e).__name__}: {e}", "traceback": tb}


def descargar_todo(data_dir="Data", solo=None, backup=True, forzar=False, db=audit_db.DB_DEFECTO):
    juegos = list(solo) if solo else list(gs.GAMES)
    # Melate primero: Revancha/Revanchita se comparan contra él
    juegos.sort(key=lambda j: 0 if j == "Melate" else 1)
    res, cache, desc = {}, {}, {}
    session = None
    if requests is not None:
        session = requests.Session()
        session.headers.update(HEADERS)
    for j in juegos:
        print(f"== {j}")
        res[j] = descargar_juego(j, data_dir, session, cache, backup, forzar, desc, db)
        r = res[j]
        print("  [OK]" if r["estado"] == "ok" else "  [ERROR]",
              {k: v for k, v in r.items() if k != "traceback"})
    return res


def verificar_y_actualizar_datos(juegos=None, auto_actualizar=True, data_dir="Data", ahora=None,
                                 db=audit_db.DB_DEFECTO, backup=True):
    """
    Verificación de arranque. Para cada juego: lee el CSV, compara su último sorteo con el esperado y, si está
    DESACTUALIZADO (o SIN ARCHIVO) y auto_actualizar=True, descarga y vuelve a verificar.
    Devuelve lista de dicts: juego, estado, ultimo_concurso, ultima_fecha, esperada, dias_atraso, actualizado, detalle.
    """
    juegos = list(juegos) if juegos else list(gs.GAMES)
    out = []
    por_bajar = []
    previo = {}
    for j in juegos:
        e = estado_datos(j, data_dir, ahora)
        previo[j] = e
        if e["estado"] in ("DESACTUALIZADO", "SIN ARCHIVO", "ERROR") and auto_actualizar:
            por_bajar.append(j)
    descarga = {}
    if por_bajar:
        descarga = descargar_todo(data_dir, por_bajar, backup, False, db)
    for j in juegos:
        e = estado_datos(j, data_dir, ahora) if j in descarga else previo[j]
        e = dict(e)
        e["actualizado"] = bool(j in descarga and descarga[j]["estado"] == "ok" and descarga[j].get("nuevos", 0) > 0)
        if j in descarga and descarga[j]["estado"] != "ok":
            e["detalle"] = (e.get("detalle", "") + " | descarga falló: " + descarga[j]["motivo"]).strip(" |")
        try:
            audit_db.log_db_update(j, e["estado"], previo[j].get("filas", 0), e.get("filas", 0),
                                   e.get("ultimo_concurso"), e.get("detalle", "")[:500], db)
        except Exception as ex:
            audit_db.log_error(f"verificar:{j}", ex, db)
        out.append(e)
    return out


def main():
    ap = argparse.ArgumentParser(description="Descarga/verifica históricos de los 7 juegos")
    ap.add_argument("--data_dir", default="Data")
    ap.add_argument("--solo", nargs="+", choices=list(gs.GAMES))
    ap.add_argument("--sin_backup", action="store_true")
    ap.add_argument("--forzar", action="store_true")
    ap.add_argument("--revisar", action="store_true", help="solo comprobar frescura, sin descargar")
    a = ap.parse_args()
    if a.revisar:
        for e in verificar_y_actualizar_datos(a.solo, False, a.data_dir):
            print(e["juego"], e["estado"], e["ultimo_concurso"], e["ultima_fecha"], "esperada:", e["esperada"])
        return
    res = descargar_todo(a.data_dir, a.solo, not a.sin_backup, a.forzar)
    sys.exit(1 if all(r["estado"] != "ok" for r in res.values()) else 0)


if __name__ == "__main__":
    main()
