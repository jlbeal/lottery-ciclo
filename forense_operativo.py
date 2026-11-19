"""
forense_operativo.py — LOTTERY 5.0, Fase 5: forense físico y operativo con datos REALES aportados por el usuario.

Extiende forense_fisico.py (no lo duplica: aquel hace Spearman propiedad↔frecuencia y ambiente↔suma). Aquí:
  1. Contratos de datos (ESQUEMAS) para máquinas, juegos de bolas, mediciones con incertidumbre, mantenimiento, ambiente
     y trayectorias de video. Toda fila declara `procedencia` ∈ {medido, simulado, declarado}; los análisis físicos usan
     SOLO filas "medido" y reportan cuántas se excluyeron. Nada simulado entra como evidencia física.
  2. Mediciones con incertidumbre: una bola se marca atípica solo si se aparta de la mediana del conjunto más de lo que
     explican su incertidumbre de medida y la dispersión robusta (z combinado); asociación ponderada con la frecuencia.
  3. Eventos operativos (cambio de máquina/juego de bolas/mantenimiento) vs puntos de cambio detectados: prueba de
     permutación de la distancia al evento más cercano frente a la misma cantidad de cambios ubicados al azar.
  4. Diseño experimental: tamaño de muestra necesario (sorteos para detectar un sesgo de bola; bolas a medir para detectar
     una correlación) con las fórmulas explícitas. Es planificación, no evidencia.
  5. Trayectorias de video ya extraídas (CSV frame,bola,x_mm,y_mm,t_s): resumen medido por bola. CFD/DEM/visión por
     computadora NO se ejecutan aquí: `interfaz_externa` valida el contrato del archivo que esos solvers deberían entregar.
Sin datos → estado explícito PENDIENTE_DE_INSTRUMENTACION; jamás un valor inventado.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PENDIENTE = "PENDIENTE_DE_INSTRUMENTACION"
PROCEDENCIAS = ("medido", "simulado", "declarado")

ESQUEMAS = {
    "maquinas": {"req": ["juego", "maquina", "fecha_inicio", "procedencia"], "opc": ["fecha_fin", "modelo", "notas"], "unidades": {}},
    "juegos_bolas": {"req": ["juego", "conjunto", "fecha_inicio", "procedencia"], "opc": ["fecha_fin", "fabricante", "notas"], "unidades": {}},
    "mediciones_bolas": {"req": ["juego", "conjunto", "bola", "propiedad", "valor", "unidad", "incertidumbre", "procedencia"],
                         "opc": ["fecha", "instrumento"], "unidades": {"masa": ("g", "mg"), "diametro": ("mm", "cm"),
                                                                        "rugosidad": ("um",), "restitucion": ("1",)}},
    "mantenimiento": {"req": ["juego", "fecha", "evento", "procedencia"], "opc": ["maquina", "notas"], "unidades": {}},
    "ambiente": {"req": ["juego", "concurso", "variable", "valor", "unidad", "procedencia"], "opc": ["incertidumbre"],
                 "unidades": {"temperatura": ("c",), "humedad": ("pct",), "presion": ("hpa",)}},
    "trayectorias": {"req": ["juego", "concurso", "frame", "bola", "x_mm", "y_mm", "t_s", "procedencia"], "opc": ["fuente_video", "sha256_video"],
                     "unidades": {}},
}
CONVERSION = {("masa", "mg"): 1e-3, ("diametro", "cm"): 10.0}     # a g y mm respectivamente
UNIDAD_CANONICA = {"masa": "g", "diametro": "mm", "rugosidad": "um", "restitucion": "1"}

INTERFACES_EXTERNAS = {
    "cfd": {"esquema": ["t_s", "x_mm", "y_mm", "z_mm", "u_ms", "v_ms", "w_ms"], "requiere": "geometría de la tómbola y solver CFD externo; salida con unidades y malla declaradas"},
    "dem": {"esquema": ["t_s", "bola", "x_mm", "y_mm", "z_mm", "vx_ms", "vy_ms", "vz_ms"], "requiere": "masa, diámetro y coeficiente de restitución MEDIDOS por bola + solver DEM externo"},
    "video": {"esquema": ESQUEMAS["trayectorias"]["req"], "requiere": "video original con cadena de custodia (SHA-256) y trayectorias extraídas con calibración px→mm"},
}


# ───────────────────────── 1. Contratos de datos ─────────────────────────
def validar_tabla(df, tipo):
    """Valida columnas, procedencia y unidades. Devuelve dict con ok, errores y df normalizado (a unidades canónicas)."""
    if tipo not in ESQUEMAS:
        raise ValueError(f"tipo desconocido {tipo!r}; válidos: {sorted(ESQUEMAS)}")
    sc = ESQUEMAS[tipo]
    err = []
    falt = [c for c in sc["req"] if c not in df.columns]
    if falt:
        return {"ok": False, "errores": [f"faltan columnas: {falt}"], "df": None, "excluidas_no_medidas": 0}
    d = df.copy()
    mal = ~d["procedencia"].isin(PROCEDENCIAS)
    if mal.any():
        err.append(f"{int(mal.sum())} filas con procedencia inválida (válidas: {PROCEDENCIAS})")
    if tipo == "mediciones_bolas":
        d["propiedad"] = d["propiedad"].astype(str).str.lower().str.replace("_g", "").str.replace("_mm", "")
        d["unidad"] = d["unidad"].astype(str).str.lower()
        d["valor"] = pd.to_numeric(d["valor"], errors="coerce").astype(float)
        d["incertidumbre"] = pd.to_numeric(d["incertidumbre"], errors="coerce").astype(float)
        for i, r in d.iterrows():
            ok_u = sc["unidades"].get(r["propiedad"])
            if ok_u is None:
                err.append(f"fila {i}: propiedad {r['propiedad']!r} no reconocida")
            elif r["unidad"] not in ok_u:
                err.append(f"fila {i}: unidad {r['unidad']!r} no válida para {r['propiedad']} (válidas: {ok_u})")
        if (pd.to_numeric(d["incertidumbre"], errors="coerce") < 0).any() or d["incertidumbre"].isna().any():
            err.append("incertidumbre faltante o negativa: toda medición debe declarar su incertidumbre (≥0)")
        if not err:
            for (p, u), k in CONVERSION.items():
                m = (d["propiedad"] == p) & (d["unidad"] == u)
                d.loc[m, ["valor", "incertidumbre"]] = d.loc[m, ["valor", "incertidumbre"]] * k
                d.loc[m, "unidad"] = UNIDAD_CANONICA[p]
    if tipo == "ambiente" and not err:
        d["variable"] = d["variable"].astype(str).str.lower()
        for i, r in d.iterrows():
            ok_u = sc["unidades"].get(r["variable"])
            if ok_u is not None and str(r["unidad"]).lower() not in ok_u:
                err.append(f"fila {i}: unidad {r['unidad']!r} no válida para {r['variable']} (válidas: {ok_u})")
    for c in ("fecha", "fecha_inicio", "fecha_fin"):
        if c in d.columns:
            d[c] = pd.to_datetime(d[c], errors="coerce")
            if c != "fecha_fin" and d[c].isna().any():
                err.append(f"{c} con valores no interpretables")
    nm = int((d["procedencia"] != "medido").sum()) if tipo in ("mediciones_bolas", "ambiente", "trayectorias") else 0
    return {"ok": not err, "errores": err, "df": d if not err else None, "excluidas_no_medidas": nm}


def interfaz_externa(nombre, df=None):
    """Contrato de salida de un solver/pipeline externo (CFD, DEM, video). No ejecuta nada. Sin archivo → PENDIENTE."""
    if nombre not in INTERFACES_EXTERNAS:
        raise ValueError(f"interfaz desconocida {nombre!r}; válidas: {sorted(INTERFACES_EXTERNAS)}")
    sc = INTERFACES_EXTERNAS[nombre]
    if df is None:
        return {"estado": PENDIENTE, "requiere": sc["requiere"], "esquema": sc["esquema"]}
    falt = [c for c in sc["esquema"] if c not in df.columns]
    return {"estado": "ERROR_FORMATO" if falt else "CONTRATO_VALIDO", "faltan": falt, "filas": int(len(df)),
            "nota": "Validez de formato; no valida la física del solver ni la calibración."}


# ───────────────────────── 2. Mediciones con incertidumbre ─────────────────────────
def bolas_atipicas_con_incertidumbre(med, propiedad, z_umbral=3.5):
    """Por conjunto: z combinado = (x − mediana)/√(σ_i² + s²) con s = 1.4826·MAD del conjunto. Marca |z|>z_umbral.
    Solo filas 'medido'. Devuelve DataFrame y conteo de excluidas."""
    d = med[(med["propiedad"] == propiedad)]
    excl = int((d["procedencia"] != "medido").sum())
    d = d[d["procedencia"] == "medido"]
    filas = []
    for conj, g in d.groupby("conjunto"):
        x = g["valor"].to_numpy(float)
        if len(x) < 5:
            continue
        med_ = np.median(x)
        s = 1.4826 * np.median(np.abs(x - med_))
        z = (x - med_) / np.sqrt(g["incertidumbre"].to_numpy(float) ** 2 + s ** 2 + 1e-18)
        for b, xi, zi, ui in zip(g["bola"], x, z, g["incertidumbre"]):
            filas.append({"conjunto": conj, "bola": int(b), "valor": float(xi), "incertidumbre": float(ui), "z": float(zi),
                          "atipica": bool(abs(zi) > z_umbral)})
    return {"tabla": pd.DataFrame(filas), "excluidas_no_medidas": excl, "z_umbral": z_umbral,
            "nota": "Atípica = se aparta más de lo explicado por su incertidumbre de medida y la dispersión del conjunto. Descriptivo."}


def asociacion_ponderada(med, propiedad, freq_por_bola, B=999, seed=0):
    """Correlación de Pearson ponderada (peso 1/σ²) entre valor medido y frecuencia, p por permutación de las frecuencias.
    freq_por_bola: dict bola→frecuencia observada. Solo 'medido'."""
    d = med[(med["propiedad"] == propiedad) & (med["procedencia"] == "medido") & med["bola"].isin(list(freq_por_bola))]
    if len(d) < 8:
        return {"estado": "SIN_DATOS_SUFICIENTES", "n": int(len(d))}
    x = d["valor"].to_numpy(float)
    f = np.array([freq_por_bola[int(b)] for b in d["bola"]], float)
    w = 1.0 / np.maximum(d["incertidumbre"].to_numpy(float), 1e-9) ** 2
    w = w / w.sum()

    def r_w(f_):
        mx, mf = (w * x).sum(), (w * f_).sum()
        c = (w * (x - mx) * (f_ - mf)).sum()
        v = np.sqrt((w * (x - mx) ** 2).sum() * (w * (f_ - mf) ** 2).sum())
        return float(c / v) if v > 0 else 0.0
    obs = r_w(f)
    rng = np.random.default_rng(seed)
    nul = np.array([r_w(rng.permutation(f)) for _ in range(B)])
    p = float((1 + (np.abs(nul) >= abs(obs)).sum()) / (B + 1))
    return {"estado": "ANALIZADO", "n": int(len(d)), "r_ponderada": obs, "p_perm": p, "B": B,
            "nota": "Asociación (no causalidad); frecuencia por bola observada, permutada bajo H0 de independencia."}


# ───────────────────────── 3. Eventos operativos vs cambios detectados ─────────────────────────
def eventos_vs_cambios(fechas_cambio, fechas_eventos, fecha_ini, fecha_fin, B=2000, seed=0):
    """Distancia mediana (días) de cada cambio detectado al evento operativo más cercano; p de permutación: mismos nº de
    cambios ubicados uniformemente en [ini, fin]. p pequeño = los cambios caen más cerca de eventos de lo esperado al azar.
    Asociación temporal, no causa. Si hay pocos eventos/cambios se dice explícitamente."""
    ch = pd.to_datetime(pd.Series(fechas_cambio)).dropna()
    ev = pd.to_datetime(pd.Series(fechas_eventos)).dropna()
    if len(ch) == 0 or len(ev) == 0:
        return {"estado": PENDIENTE if len(ev) == 0 else "SIN_CAMBIOS", "motivo": "faltan eventos operativos o cambios detectados"}
    t0, t1 = pd.Timestamp(fecha_ini).value / 8.64e13, pd.Timestamp(fecha_fin).value / 8.64e13
    c = ch.map(lambda x: x.value / 8.64e13).to_numpy()
    e = np.sort(ev.map(lambda x: x.value / 8.64e13).to_numpy())

    def dist(cs):
        return float(np.median(np.abs(cs[:, None] - e[None, :]).min(1)))
    obs = dist(c)
    rng = np.random.default_rng(seed)
    nul = np.array([dist(rng.uniform(t0, t1, len(c))) for _ in range(B)])
    p = float((1 + (nul <= obs).sum()) / (B + 1))
    return {"estado": "ANALIZADO", "distancia_mediana_dias": obs, "nula_mediana_dias": float(np.median(nul)), "p_perm": p, "B": B,
            "n_cambios": int(len(c)), "n_eventos": int(len(e)),
            "nota": "Coincidencia temporal; no identifica causa. Con pocos eventos la prueba tiene poca potencia."}


# ───────────────────────── 4. Diseño experimental ─────────────────────────
def n_sorteos_para_sesgo(p0, razon, alpha=0.05, potencia=0.8):
    """Sorteos necesarios para detectar que la prob. de una bola pasa de p0 a razon·p0 (aprox. normal, una proporción,
    bilateral, sin multiplicidad: con K bolas usar alpha/K)."""
    from scipy.stats import norm
    p1 = min(razon * p0, 0.999999)
    za, zb = norm.ppf(1 - alpha / 2), norm.ppf(potencia)
    n = ((za * np.sqrt(p0 * (1 - p0)) + zb * np.sqrt(p1 * (1 - p1))) / (p1 - p0)) ** 2
    return int(np.ceil(n))


def n_bolas_para_correlacion(rho, alpha=0.05, potencia=0.8):
    """Bolas a medir para detectar correlación rho entre propiedad y frecuencia (transformación de Fisher)."""
    from scipy.stats import norm
    if not 0 < abs(rho) < 1:
        raise ValueError("rho debe estar en (0,1) en valor absoluto")
    za, zb = norm.ppf(1 - alpha / 2), norm.ppf(potencia)
    return int(np.ceil(((za + zb) / np.arctanh(abs(rho))) ** 2 + 3))


def diseno_experimental(p0, razones=(1.5, 2, 3), rhos=(0.3, 0.5, 0.7), alpha=0.05, potencia=0.8, K=1):
    return {"sorteos_por_razon": {str(r): n_sorteos_para_sesgo(p0, r, alpha / max(K, 1), potencia) for r in razones},
            "bolas_por_rho": {str(r): n_bolas_para_correlacion(r, alpha, potencia) for r in rhos},
            "supuestos": f"α={alpha}{' (Bonferroni /K=%d en sorteos)' % K if K > 1 else ''}, potencia={potencia}; aproximación normal. Planificación, no evidencia."}


# ───────────────────────── 5. Trayectorias medidas ─────────────────────────
def resumen_trayectorias(tr):
    """Por (concurso, bola): longitud de trayectoria (mm), rapidez media (mm/s) y duración (s). Solo 'medido'."""
    d = tr[tr["procedencia"] == "medido"].sort_values(["concurso", "bola", "t_s"])
    excl = int((tr["procedencia"] != "medido").sum())
    filas = []
    for (c, b), g in d.groupby(["concurso", "bola"]):
        if len(g) < 2:
            continue
        dx, dy, dt_ = np.diff(g["x_mm"].to_numpy(float)), np.diff(g["y_mm"].to_numpy(float)), np.diff(g["t_s"].to_numpy(float))
        if (dt_ <= 0).any():
            continue
        L = float(np.hypot(dx, dy).sum())
        T = float(g["t_s"].iloc[-1] - g["t_s"].iloc[0])
        filas.append({"concurso": int(c), "bola": int(b), "longitud_mm": L, "duracion_s": T, "rapidez_media_mm_s": L / T})
    return {"tabla": pd.DataFrame(filas), "excluidas_no_medidas": excl}


# ───────────────────────── Orquestación ─────────────────────────
def forense_operativo(draws, sp, tablas=None, cambios_fechas=None, seed=0, B=999):
    """tablas: dict tipo→DataFrame (opcional). Cada tabla se valida; lo que falta queda PENDIENTE_DE_INSTRUMENTACION."""
    import games_spec as gs
    sp = gs.spec(sp)
    tablas = tablas or {}
    out = {"juego": sp.clave, "validacion": {}, "estado": {}}
    val = {}
    for tipo in ESQUEMAS:
        if tipo in tablas and tablas[tipo] is not None:
            v = validar_tabla(tablas[tipo], tipo)
            out["validacion"][tipo] = {k: v[k] for k in ("ok", "errores", "excluidas_no_medidas")}
            val[tipo] = v["df"]
        else:
            out["validacion"][tipo] = {"ok": None, "errores": [], "excluidas_no_medidas": 0}
            out["estado"][tipo] = PENDIENTE
    med = val.get("mediciones_bolas")
    if med is not None and sp.tipo == "subset":
        Y = gs.indicadores(draws.reset_index(drop=True), sp)
        freq = {int(b) + sp.vmin: float(Y[:, b].mean()) for b in range(sp.K)}
        out["atipicas"] = {p: bolas_atipicas_con_incertidumbre(med[med["juego"].astype(str).str.lower() == sp.clave.lower()], p)
                           for p in sorted(set(med["propiedad"]))}
        out["asociacion"] = {p: asociacion_ponderada(med[med["juego"].astype(str).str.lower() == sp.clave.lower()], p, freq, B=B, seed=seed)
                             for p in sorted(set(med["propiedad"]))}
    ev = []
    for tipo in ("maquinas", "juegos_bolas"):
        if val.get(tipo) is not None:
            ev += list(val[tipo]["fecha_inicio"])
    if val.get("mantenimiento") is not None:
        ev += list(val["mantenimiento"]["fecha"])
    if cambios_fechas is not None and len(draws) and "fecha" in draws.columns:
        out["eventos_vs_cambios"] = eventos_vs_cambios(cambios_fechas, ev, draws["fecha"].min(), draws["fecha"].max(), B=min(B, 2000), seed=seed)
    if val.get("trayectorias") is not None:
        out["trayectorias"] = resumen_trayectorias(val["trayectorias"])
    out["interfaces_externas"] = {k: interfaz_externa(k) for k in INTERFACES_EXTERNAS}
    out["advertencia"] = "Solo datos 'medido' sirven de evidencia física; asociación ≠ causalidad; lo ausente queda PENDIENTE_DE_INSTRUMENTACION."
    return out
