#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
forense_fisico.py - Forense físico (LOTTERY 4.0, OBJ04) SIN inventar mediciones.

Lo que SÍ hace (solo si el usuario aporta datos reales en registros_forense/):
  * Asociación entre propiedades medidas de las bolas (masa, diámetro) y su frecuencia de salida (juegos subset):
    Spearman con p de permutación; bolas atípicas por MAD robusto (descriptivo, sin tolerancias inventadas).
  * Asociación entre variables ambientales por concurso y un estadístico del sorteo (suma de números), con p de permutación.
  * Con orden físico real de salida: Plackett-Luce / Bradley-Terry contra el nulo ordenado (fisica_estadistica).
Lo que NO hace (queda como interfaz documentada, estado PENDIENTE_DE_INSTRUMENTACION): CFD, DEM, visión por computadora,
análisis de video/audio, ajuste de modelos de rebote. Sin datos → estado explícito, jamás un valor simulado.
"""
import os
import numpy as np
import pandas as pd

import games_spec as gs

PENDIENTE = "PENDIENTE_DE_INSTRUMENTACION"

INTERFACES = [
    {"modulo": "cfd_aerodinamica", "estado": PENDIENTE, "requiere": "geometría de la tómbola, flujo de aire medido, solver CFD externo"},
    {"modulo": "dem_colisiones", "estado": PENDIENTE, "requiere": "masa/diámetro/coeficiente de restitución por bola y geometría; solver DEM externo"},
    {"modulo": "vision_computadora", "estado": PENDIENTE, "requiere": "video original con cadena de custodia; trayectorias extraídas"},
    {"modulo": "audio_forense", "estado": PENDIENTE, "requiere": "audio original del sorteo"},
    {"modulo": "rebote_bolas", "estado": PENDIENTE, "requiere": "mediciones de rebote por bola y superficie"},
]


def _spearman(x, y):
    rx, ry = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    if rx.std() == 0 or ry.std() == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def _perm_corr(x, y, B, rng):
    obs = abs(_spearman(x, y))
    k = sum(abs(_spearman(rng.permutation(x), y)) >= obs - 1e-12 for _ in range(B))
    return obs, (k + 1) / (B + 1)


def _mad_outliers(v, z=3.5):
    v = np.asarray(v, float)
    med = np.median(v)
    mad = np.median(np.abs(v - med))
    if mad == 0:
        return np.zeros(len(v), bool)
    return np.abs(0.6745 * (v - med) / mad) > z


def disponibilidad_fisica(juego, carpeta="registros_forense", archivos=None):
    """Qué datos físicos reales hay. Cada ausencia queda como PENDIENTE_DE_INSTRUMENTACION."""
    archivos = archivos or {"mediciones": "mediciones_bolas.csv", "ambiente": "ambiente.csv", "orden": "orden_fisico.csv"}
    out = {}
    for k, nom in archivos.items():
        r = nom if os.path.isabs(nom) or os.path.exists(nom) else os.path.join(carpeta, nom)
        n = 0
        if os.path.exists(r):
            try:
                df = pd.read_csv(r)
                if "juego" in df.columns:
                    df = df[df["juego"].astype(str).str.lower() == str(juego).lower()]
                n = len(df)
            except Exception:
                n = 0
        out[k] = {"ruta": r, "filas": n, "estado": "DISPONIBLE" if n else PENDIENTE}
    return out


def _leer(ruta, juego):
    if not ruta or not os.path.exists(ruta):
        return None
    df = pd.read_csv(ruta)
    if "juego" in df.columns:
        df = df[df["juego"].astype(str).str.lower() == str(juego).lower()]
    return df if len(df) else None


def asociacion_bolas(draws, sp, mediciones, B=999, seed=0, min_bolas=8, propiedades=("masa_g", "diametro_mm")):
    """Spearman entre propiedad y frecuencia de salida, por conjunto de bolas. Solo juegos subset."""
    sp = gs.spec(sp)
    if sp.tipo != "subset":
        return {"estado": "NO_APLICA", "motivo": "juego posicional: no hay bolas numeradas con frecuencia propia"}
    if mediciones is None:
        return {"estado": PENDIENTE, "motivo": "sin mediciones_bolas.csv con filas de este juego"}
    Y = gs.indicadores(draws.reset_index(drop=True), sp)
    freq = Y.sum(0) / max(len(Y), 1)
    rng = np.random.default_rng(seed)
    res, avisos = [], []
    for conj, g in mediciones.groupby(mediciones["conjunto"].astype(str) if "conjunto" in mediciones.columns else pd.Series("unico", index=mediciones.index)):
        g = g.drop_duplicates("bola")
        g = g[(g["bola"] >= sp.vmin) & (g["bola"] < sp.vmin + sp.V)]
        if len(g) < min_bolas:
            avisos.append(f"conjunto {conj}: {len(g)} bolas medidas < mínimo {min_bolas}; sin potencia, no se prueba")
            continue
        f = freq[(g["bola"].to_numpy(int) - sp.vmin)]
        for prop in propiedades:
            if prop not in g.columns or g[prop].isna().all():
                continue
            m = g[prop].notna().to_numpy()
            if m.sum() < min_bolas:
                continue
            x = g[prop].to_numpy(float)[m]
            rho_abs, p = _perm_corr(x, f[m], B, rng)
            rho = _spearman(x, f[m])
            out = _mad_outliers(x)
            res.append({"conjunto": conj, "propiedad": prop, "n_bolas": int(m.sum()), "rho_spearman": round(rho, 4), "p_perm": p,
                        "bolas_atipicas_MAD": [int(b) for b in g["bola"].to_numpy()[m][out]]})
    if res:
        import multiplicidad as mp
        for r_, ph in zip(res, mp.holm_bonferroni(np.array([r_["p_perm"] for r_ in res]))):
            r_["p_holm"] = float(ph)
    estado = "SIN_DATOS_SUFICIENTES" if not res else "ANALIZADO"
    return {"estado": estado, "resultados": res, "avisos": avisos,
            "nota": "Correlación entre propiedad medida y frecuencia: asociación, no causalidad. Atípicas por MAD son descriptivas."}


def asociacion_ambiente(draws, sp, ambiente, B=999, seed=0, variables=("temperatura_c", "humedad_pct", "presion_hpa"), min_sorteos=60):
    """Spearman entre variable ambiental por concurso y la suma de números del sorteo (subset) o de dígitos (posicional)."""
    sp = gs.spec(sp)
    if ambiente is None:
        return {"estado": PENDIENTE, "motivo": "sin ambiente.csv con filas de este juego"}
    d = draws.reset_index(drop=True)
    est = pd.DataFrame({"concurso": d["concurso"], "suma": gs.valores(d, sp).sum(1)})
    m = est.merge(ambiente.drop_duplicates("concurso"), on="concurso")
    rng = np.random.default_rng(seed)
    res = []
    for v in variables:
        if v not in m.columns:
            continue
        mm = m[m[v].notna()]
        if len(mm) < min_sorteos:
            continue
        _, p = _perm_corr(mm[v].to_numpy(float), mm["suma"].to_numpy(float), B, rng)
        res.append({"variable": v, "n": len(mm), "rho_spearman": round(_spearman(mm[v], mm["suma"]), 4), "p_perm": p})
    if res:
        import multiplicidad as mp
        for r_, ph in zip(res, mp.holm_bonferroni(np.array([r_["p_perm"] for r_ in res]))):
            r_["p_holm"] = float(ph)
    return {"estado": "ANALIZADO" if res else "SIN_DATOS_SUFICIENTES", "resultados": res,
            "nota": "Asociación con la suma del sorteo; no prueba mecanismo físico."}


def prueba_orden_real(orden, sp, B=100, seed=0):
    """PL/BT sobre el orden físico REAL (CSV juego,concurso,orden_salida con 'a-b-c'). None → PENDIENTE."""
    sp = gs.spec(sp)
    if orden is None:
        return {"estado": PENDIENTE, "motivo": "sin orden_fisico.csv: los CSV oficiales suelen traer números ordenados"}
    try:
        R = np.array([[int(x) - sp.vmin for x in str(s).replace(",", "-").split("-")] for s in orden["orden_salida"]])
    except Exception as e:
        return {"estado": "ERROR_FORMATO", "motivo": f"orden_salida ilegible: {e}"}
    if R.ndim != 2 or R.shape[1] != sp.n:
        return {"estado": "ERROR_FORMATO", "motivo": f"se esperaban {sp.n} números por fila"}
    import fisica_estadistica as fe
    return {"estado": "ANALIZADO", "resultado": fe.prueba_sesgo_ordenado(R, sp, B=B, seed=seed)}


def forense_fisico(draws, sp, cfg=None, carpeta="registros_forense", seed=0):
    """Ejecuta lo que los datos reales permiten; el resto queda PENDIENTE. cfg = sección physical_forensics."""
    sp = gs.spec(sp)
    cfg = cfg or {}
    if not cfg.get("activar", True):
        return {"juego": sp.clave, "activo": False, "interfaces": INTERFACES}
    def _r(k, d):
        v = cfg.get(k) or ""
        return v if v else os.path.join(carpeta, d)
    B = int(cfg.get("B", 999))
    med = _leer(_r("archivo_mediciones", "mediciones_bolas.csv"), sp.clave)
    amb = _leer(_r("archivo_ambiente", "ambiente.csv"), sp.clave)
    ordn = _leer(_r("archivo_orden", "orden_fisico.csv"), sp.clave)
    return {"juego": sp.clave, "activo": True,
            "disponibilidad": disponibilidad_fisica(sp.clave, carpeta, {"mediciones": _r("archivo_mediciones", "mediciones_bolas.csv"),
                                                                     "ambiente": _r("archivo_ambiente", "ambiente.csv"),
                                                                     "orden": _r("archivo_orden", "orden_fisico.csv")}),
            "bolas": asociacion_bolas(draws, sp, med, B=B, seed=seed, min_bolas=int(cfg.get("min_bolas_medidas", 8))),
            "ambiente": asociacion_ambiente(draws, sp, amb, B=B, seed=seed),
            "orden_real": prueba_orden_real(ordn, sp, B=min(B, 200), seed=seed),
            "interfaces": INTERFACES}
