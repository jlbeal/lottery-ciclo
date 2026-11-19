#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
integridad_datos.py - DATA_INTEGRITY (LOTTERY 4.0): integridad, trazabilidad, reglas históricas y orden de extracción.

No inventa nada: las versiones de reglas salen de lo que el proyecto ya declara (games_spec: universo vigente y
`min_concurso`) y de un YAML opcional que TÚ completas; todo lo que no está verificado se marca `verificada=False`.

  * registrar_archivo / verificar_archivos : SHA-256, fuente, fecha de adquisición, tipo (oficial | reconstruido) e historial
    append-only en SQLite (un cambio de hash del mismo archivo queda como evento MODIFICADO).
  * registrar_evidencia / verificar_evidencias : cadena de custodia de video/acta/publicación (hash + eventos).
  * diagnosticar_integridad : duplicados, concursos faltantes, fechas anómalas, sesiones por día incoherentes.
  * comparar_fuentes : inconsistencias entre dos fuentes del mismo juego.
  * reglas_historicas / segmentar_por_reglas / detectar_cambio_universo : versiones de reglas; nunca mezcla eras sin avisar.
  * diagnosticar_orden : ¿los números publicados conservan el orden físico de extracción? (subset ordenado => NO).
"""
import datetime as _dt
import hashlib
import math
import os

import numpy as np
import pandas as pd

import audit_db
import games_spec as gs


class ErrorReglas(ValueError):
    pass


def _ts():
    return _dt.datetime.now().isoformat(timespec="seconds")


def sha256_archivo(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------- archivos y evidencia
def registrar_archivo(ruta, juego, fuente="", tipo="oficial", fecha_adquisicion=None, nota="", db=audit_db.DB_DEFECTO):
    """Registra el archivo con su hash. tipo ∈ {oficial, reconstruido}. Devuelve dict con el evento (NUEVO|SIN_CAMBIO|MODIFICADO)."""
    if tipo not in ("oficial", "reconstruido"):
        raise ValueError("tipo debe ser 'oficial' o 'reconstruido'")
    sha = sha256_archivo(ruta)
    with audit_db.conectar(db) as con:
        prev = con.execute("SELECT sha256 FROM integridad_archivos WHERE ruta=? AND juego=? ORDER BY id DESC LIMIT 1",
                           (os.path.abspath(ruta), juego)).fetchone()
        evento = "NUEVO" if prev is None else ("SIN_CAMBIO" if prev["sha256"] == sha else "MODIFICADO")
        if evento != "SIN_CAMBIO":
            con.execute("INSERT INTO integridad_archivos(ts,juego,ruta,sha256,tamano,fuente,tipo,fecha_adquisicion,evento,nota)"
                        " VALUES(?,?,?,?,?,?,?,?,?,?)",
                        (_ts(), juego, os.path.abspath(ruta), sha, os.path.getsize(ruta), fuente, tipo,
                         fecha_adquisicion or _ts(), evento, nota))
    return {"ruta": ruta, "sha256": sha, "evento": evento, "tipo": tipo}


def verificar_archivos(juego=None, db=audit_db.DB_DEFECTO):
    """Re-hashea el último registro de cada archivo: devuelve DataFrame con estado OK | MODIFICADO | AUSENTE."""
    with audit_db.conectar(db) as con:
        filas = [dict(r) for r in con.execute(
            "SELECT * FROM integridad_archivos WHERE id IN (SELECT MAX(id) FROM integridad_archivos GROUP BY ruta, juego)"
            + (" AND juego=?" if juego else ""), ([juego] if juego else []))]
    for f in filas:
        if not os.path.exists(f["ruta"]):
            f["estado"] = "AUSENTE"
        else:
            f["estado"] = "OK" if sha256_archivo(f["ruta"]) == f["sha256"] else "MODIFICADO"
    return pd.DataFrame(filas)


def registrar_evidencia(ruta, juego, concurso, tipo="video", responsable="", nota="", evento="REGISTRO",
                        db=audit_db.DB_DEFECTO):
    """Cadena de custodia de evidencia audiovisual/documental: guarda hash + evento. El archivo original NO se modifica."""
    sha = sha256_archivo(ruta)
    with audit_db.conectar(db) as con:
        con.execute("INSERT INTO evidencias(ts,juego,concurso,tipo,ruta,sha256,evento,responsable,nota) VALUES(?,?,?,?,?,?,?,?,?)",
                    (_ts(), juego, int(concurso), tipo, os.path.abspath(ruta), sha, evento, responsable, nota))
    return {"sha256": sha, "evento": evento}


def verificar_evidencias(juego=None, db=audit_db.DB_DEFECTO):
    with audit_db.conectar(db) as con:
        filas = [dict(r) for r in con.execute(
            "SELECT * FROM evidencias WHERE id IN (SELECT MAX(id) FROM evidencias GROUP BY ruta, juego)"
            + (" AND juego=?" if juego else ""), ([juego] if juego else []))]
    for f in filas:
        f["estado"] = "AUSENTE" if not os.path.exists(f["ruta"]) else (
            "OK" if sha256_archivo(f["ruta"]) == f["sha256"] else "ALTERADA")
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------------------------- integridad del historial
def diagnosticar_integridad(draws, sp, tolerancia_hueco=0):
    """Duplicados, faltantes y fechas anómalas. No corrige nada: reporta."""
    sp = gs.spec(sp)
    d = draws.copy()
    out = {"juego": sp.clave, "n": int(len(d)), "problemas": []}
    dup = d["concurso"].duplicated(keep=False)
    out["concursos_duplicados"] = sorted(map(int, d.loc[dup, "concurso"].unique()))
    cols = [f"n{i}" for i in range(1, sp.n + 1)]
    iguales = d.duplicated(subset=["fecha"] + cols + (["sesion"] if "sesion" in d.columns else []), keep=False)
    out["filas_identicas_en_fecha"] = int(iguales.sum())
    c = np.sort(d["concurso"].drop_duplicates().to_numpy(int))
    huecos = []
    if len(c) > 1:
        dif = np.diff(c)
        for a, g in zip(c[:-1][dif > 1 + tolerancia_hueco], dif[dif > 1 + tolerancia_hueco]):
            huecos.append({"despues_de": int(a), "faltan": int(g - 1)})
    out["huecos"] = huecos
    out["n_faltantes"] = int(sum(h["faltan"] for h in huecos))
    f = pd.to_datetime(d.sort_values("concurso")["fecha"], errors="coerce")
    out["fechas_invalidas"] = int(f.isna().sum())
    out["fechas_no_monotonas"] = int((f.diff().dt.days < 0).sum())
    out["fechas_futuras"] = int((f > pd.Timestamp.now()).sum())
    if sp.sorteos_por_dia and sp.sorteos_por_dia > 1:
        por_dia = d.groupby(pd.to_datetime(d["fecha"]).dt.date).size()
        out["dias_con_mas_sorteos_de_los_declarados"] = int((por_dia > sp.sorteos_por_dia).sum())
    for k, txt in (("concursos_duplicados", "concursos duplicados"), ("huecos", "huecos en la numeración"),
                   ("fechas_invalidas", "fechas inválidas"), ("fechas_no_monotonas", "fechas fuera de orden")):
        if out[k]:
            out["problemas"].append(f"{len(out[k]) if isinstance(out[k], list) else out[k]} {txt}")
    out["ok"] = not out["problemas"]
    return out


def comparar_fuentes(a, b, sp, nombre_a="A", nombre_b="B"):
    """Inconsistencias entre dos fuentes (por concurso). Devuelve dict con solo_en_a, solo_en_b, distintos (DataFrame)."""
    sp = gs.spec(sp)
    cols = [f"n{i}" for i in range(1, sp.n + 1)]
    m = a[["concurso"] + cols].merge(b[["concurso"] + cols], on="concurso", how="outer", suffixes=("_a", "_b"), indicator=True)
    solo_a = m.loc[m["_merge"] == "left_only", "concurso"].astype(int).tolist()
    solo_b = m.loc[m["_merge"] == "right_only", "concurso"].astype(int).tolist()
    amb = m[m["_merge"] == "both"]
    dif = amb[(amb[[c + "_a" for c in cols]].to_numpy() != amb[[c + "_b" for c in cols]].to_numpy()).any(axis=1)]
    return {"fuentes": (nombre_a, nombre_b), "n_comunes": int(len(amb)), "solo_en_a": solo_a, "solo_en_b": solo_b,
            "distintos": dif, "consistente": not (solo_a or solo_b or len(dif))}


# ---------------------------------------------------------------------------------------------- reglas históricas
def reglas_historicas(juego, extra=None):
    """
    Versiones de reglas conocidas por el proyecto + las que aportes (`extra`: lista de dicts o ruta YAML).
    Campos: version, desde_concurso, hasta_concurso, universo, extracciones, modalidad, adicional, fuente, verificada.
    Los límites de eras anteriores del Melate NO se conocen con certeza aquí: desde_concurso=None y verificada=False.
    """
    sp = gs.spec(juego)
    mod = "sin_reemplazo" if sp.tipo == "subset" else "con_reemplazo"
    vig = {"version": "vigente", "desde_concurso": int(sp.min_concurso), "hasta_concurso": None, "universo": int(sp.V),
           "extracciones": int(sp.n), "modalidad": mod, "adicional": bool(sp.adicional),
           "fuente": "games_spec.py (declarado en el proyecto)", "verificada": False}
    out = [vig]
    if sp.min_concurso > 1:
        out.insert(0, {"version": "previas (universos menores)", "desde_concurso": None,
                       "hasta_concurso": int(sp.min_concurso) - 1, "universo": None, "extracciones": int(sp.n),
                       "modalidad": mod, "adicional": None,
                       "fuente": "comentario de games_spec.recortar_era_vigente (39→44→49→56); fechas/concursos exactos no verificados",
                       "verificada": False})
    if extra:
        if isinstance(extra, (str, os.PathLike)):
            import yaml
            with open(extra, encoding="utf-8") as f:
                extra = (yaml.safe_load(f) or {}).get(sp.clave, [])
        for e in extra:
            out.append({**{"verificada": False, "fuente": "aportada por el usuario"}, **e})
    return out


def detectar_cambio_universo(draws, sp, p_umbral=1e-9):
    """Evidencia en los DATOS de un universo menor al inicio: primer concurso donde aparece el valor máximo y su probabilidad."""
    sp = gs.spec(sp)
    A = gs.valores(draws, sp)
    tope = sp.vmin + sp.V - 1
    idx = np.where((A == tope).any(axis=1))[0]
    q = (1 - sp.n / sp.V) if sp.tipo == "subset" else (1 - 1.0 / sp.V) ** sp.n
    if len(idx) == 0:
        return {"cambio_universo_probable": True, "primer_indice_con_maximo": None, "p_sin_aparecer": 0.0,
                "texto": f"El valor máximo {tope} nunca aparece."}
    i0 = int(idx[0])
    p = float(q ** i0)
    return {"cambio_universo_probable": p < p_umbral, "primer_indice_con_maximo": i0,
            "primer_concurso_con_maximo": int(draws["concurso"].iloc[i0]), "p_sin_aparecer": p,
            "texto": f"El máximo {tope} aparece por primera vez en el sorteo {i0}; P(no verlo antes | juego justo)={p:.3g}."}


def segmentar_por_reglas(draws, sp, politica="rechazar", reglas=None):
    """
    Devuelve (draws_de_la_era_vigente, informe). Política: 'rechazar' (lanza ErrorReglas si hay sorteos de eras previas),
    'avisar' (usa solo la vigente y avisa) o 'permitir' (usa todo; marca mezcla). Nunca trata eras distintas como equivalentes
    en silencio.
    """
    sp = gs.spec(sp)
    reglas = reglas or reglas_historicas(sp.clave)
    vig = [r for r in reglas if r["version"] == "vigente"][0]
    previos = draws[draws["concurso"] < vig["desde_concurso"]]
    cam = detectar_cambio_universo(draws[draws["concurso"] >= vig["desde_concurso"]], sp)
    info = {"juego": sp.clave, "regla_vigente_desde": vig["desde_concurso"], "n_previos": int(len(previos)),
            "n_vigentes": int(len(draws) - len(previos)), "politica": politica, "cambio_universo_en_vigente": cam,
            "mezcla": bool(len(previos)), "advertencias": []}
    if len(previos) and politica == "rechazar":
        raise ErrorReglas(f"{sp.clave}: {len(previos)} sorteos son anteriores a la regla vigente (concurso {vig['desde_concurso']}); "
                          "mezclar universos distintos invalida las pruebas. Quita esos sorteos o cambia la política.")
    if len(previos):
        info["advertencias"].append(f"{len(previos)} sorteos de reglas previas " + ("excluidos" if politica == "avisar" else "INCLUIDOS (mezcla)"))
    if cam["cambio_universo_probable"]:
        info["advertencias"].append("los datos sugieren un universo menor al inicio de la era vigente: " + cam["texto"])
    out = draws if politica == "permitir" else draws[draws["concurso"] >= vig["desde_concurso"]].reset_index(drop=True)
    out.attrs.update(draws.attrs)
    return out, info


# ---------------------------------------------------------------------------------------------- orden de extracción
def diagnosticar_orden(draws, sp, umbral=0.99):
    """
    ¿Se dispone del orden FÍSICO de extracción? En juegos subset, si ≥99 % de los sorteos tiene las columnas en orden creciente, son
    números ORDENADOS (con un orden real, la probabilidad de estar ordenado es 1/n!). Entonces se deshabilitan Plackett-Luce,
    Bradley-Terry y toda conclusión por secuencia física. En juegos posicionales (Tris, Gana-Gato) la posición sí es dato real.
    """
    sp = gs.spec(sp)
    if sp.tipo != "subset":
        return {"orden_fisico_disponible": True, "tipo": "posicional", "fraccion_ordenados": None,
                "analisis_habilitados": ["posicion"], "analisis_deshabilitados": [],
                "texto": "Juego posicional: cada columna es una posición/casilla real; el análisis por posición es válido."}
    A = gs.valores(draws, sp)
    frac = float((np.diff(A, axis=1) > 0).all(axis=1).mean())
    esperado = 1.0 / math.factorial(sp.n)
    ordenado = frac >= umbral
    return {"orden_fisico_disponible": not ordenado, "tipo": "subset", "fraccion_ordenados": frac,
            "fraccion_esperada_con_orden_real": esperado,
            "analisis_habilitados": [] if ordenado else ["plackett_luce", "bradley_terry", "secuencia_extraccion"],
            "analisis_deshabilitados": ["plackett_luce", "bradley_terry", "secuencia_extraccion"] if ordenado else [],
            "texto": (f"{frac:.1%} de los sorteos tiene los números en orden creciente (con orden físico real se esperaría "
                      f"{esperado:.3%}): son números ORDENADOS, no el orden de salida. Conclusiones de secuencia física deshabilitadas."
                      if ordenado else "Las columnas NO están sistemáticamente ordenadas: puede existir orden de extracción real "
                                       "(verifica con la fuente antes de usarlo).")}


def validar_rankings(rankings, sp):
    """Un array de orden de extracción aportado por el usuario se acepta solo si NO es el orden numérico disfrazado."""
    sp = gs.spec(sp)
    R = np.asarray(rankings)
    if R.ndim != 2 or R.shape[1] != sp.n:
        raise ValueError(f"rankings debe tener forma (N, {sp.n})")
    frac = float((np.diff(R, axis=1) > 0).all(axis=1).mean())
    if sp.tipo == "subset" and frac >= 0.99:
        raise ErrorReglas("Los 'rankings' están ordenados de menor a mayor: no son el orden físico de extracción.")
    return True
