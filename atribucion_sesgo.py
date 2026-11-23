#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
atribucion_sesgo.py - Motor de atribución de sesgo (LOTTERY 4.0, OBJ07).

Pregunta: dada una desviación respecto al nulo, ¿qué factor (sesión, época, día, máquina, conjunto de bolas, operador)
la explica? Diseño estadístico (honesto sobre qué se puede y qué no identificar):
  * Efecto MARGINAL de un factor F: estadístico chi² del reparto de salidas por nivel de F; p por permutación de las
    etiquetas de F (válida porque bajo el nulo los sorteos son intercambiables).
  * Efecto CONDICIONAL de F dado G: permutación de F DENTRO de cada estrato de G (preserva G, rompe F).
  * CONFUSIÓN: si dos factores no se pueden separar (V de Cramér ≥ umbral, o anidamiento total), NO se atribuye:
    estado NO_IDENTIFICABLE. Un factor que se alinea 1-a-1 con otro (p.ej. máquina = época) no admite atribución causal.
  * Correcciones: Holm sobre los factores analizados.
Sin registros (máquina/conjunto/operador) el factor se omite con aviso; nunca se inventan.

LOTTERY 5.0 (Fase 1) - atribución POR HALLAZGO (este módulo cumple el rol de "forensic_attribution_engine"):
  * `atribuir(..., Y=...)` acepta la matriz de salidas a explicar. Antes siempre se usaba la matriz completa y su resultado GLOBAL se
    copiaba a todos los hallazgos (transferencia indebida: un sesgo de la bola 7 "atribuía" un cambio de régimen).
  * `atribuir_evento` explica UN evento concreto (p. ej. la frecuencia de la bola 12, o la co-ocurrencia del par 7-14) y
    `atribuciones_para_motor` lo hace para cada candidato del motor de hipótesis; cada hallazgo tiene su propia atribución,
    sus propios confusores y su propia incertidumbre.
  * Incertidumbre: IC95 de Clopper-Pearson del p de permutación y menor p alcanzable 1/(B+1).
  * Asociación != causalidad: todo resultado lleva `inferencia="ASOCIACION"` y una nota; datos observacionales sin intervención
    no identifican causas, y un factor confundido con otro queda NO_IDENTIFICABLE.
"""
import os
import numpy as np
import pandas as pd

import games_spec as gs
import multiplicidad as mp

FACTORES_BASE = ("sesion", "periodo", "dia_semana", "maquina", "conjunto", "operador")

PLANTILLAS = {
    "maquinas.csv": "juego,concurso_desde,concurso_hasta,valor,fuente,nota\n",
    "conjuntos_bolas.csv": "juego,concurso_desde,concurso_hasta,valor,fuente,nota\n",
    "operadores.csv": "juego,concurso_desde,concurso_hasta,valor,fuente,nota\n",
    "mediciones_bolas.csv": "juego,conjunto,bola,masa_g,diametro_mm,fecha_medicion,instrumento,incertidumbre,fuente,nota\n",
    "ambiente.csv": "juego,concurso,temperatura_c,humedad_pct,presion_hpa,fuente,nota\n",
    "orden_fisico.csv": "juego,concurso,orden_salida,fuente\n",
}


def crear_plantillas(carpeta="registros_forense"):
    """Crea CSV vacíos (solo encabezados) para que el usuario los llene con datos REALES. No sobrescribe."""
    os.makedirs(carpeta, exist_ok=True)
    creados = []
    for n, h in PLANTILLAS.items():
        r = os.path.join(carpeta, n)
        if not os.path.exists(r):
            with open(r, "w", encoding="utf-8") as f:
                f.write(h)
            creados.append(r)
    return creados


def cargar_registro(ruta, juego):
    """Lee un registro de intervalos (concurso_desde, concurso_hasta, valor). None si no existe o no hay filas del juego."""
    if not ruta or not os.path.exists(ruta):
        return None
    df = pd.read_csv(ruta)
    if "juego" in df.columns:
        df = df[df["juego"].astype(str).str.lower() == str(juego).lower()]
    if df.empty or not {"concurso_desde", "concurso_hasta", "valor"} <= set(df.columns):
        return None
    return df.reset_index(drop=True)


def asignar_intervalos(concursos, reg):
    """Etiqueta por concurso según el registro de intervalos; concursos fuera de todo intervalo -> NaN."""
    out = np.full(len(concursos), None, dtype=object)
    c = np.asarray(concursos)
    for _, r in reg.iterrows():
        m = (c >= r["concurso_desde"]) & (c <= r["concurso_hasta"])
        out[m] = str(r["valor"])
    return pd.Series(out)


def construir_factores(draws, sp, cfg=None, registros=None):
    """DataFrame de factores por sorteo + lista de avisos de los omitidos. registros: dict nombre->DataFrame de intervalos."""
    cfg = cfg or {}
    registros = registros or {}
    d = draws.reset_index(drop=True)
    F, avisos = {}, []
    if "sesion" in d.columns and d["sesion"].nunique() > 1:
        F["sesion"] = d["sesion"].astype(str)
    elif "sesion" in cfg.get("factores", FACTORES_BASE):
        avisos.append("sesion: el juego no tiene más de una sesión en los datos")
    ne = int(cfg.get("n_epocas", 4))
    N = len(d)
    if N >= ne * 2:
        F["periodo"] = pd.Series(np.minimum((np.arange(N) * ne) // N, ne - 1)).astype(str)
    if "fecha" in d.columns:
        f = pd.to_datetime(d["fecha"], errors="coerce")
        if f.notna().all():
            F["dia_semana"] = f.dt.dayofweek.astype(str)
    for nom in ("maquina", "conjunto", "operador"):
        reg = registros.get(nom)
        if reg is None:
            avisos.append(f"{nom}: sin registro de intervalos (registros_forense/); NO se atribuye a este factor")
        else:
            et = asignar_intervalos(d["concurso"].to_numpy(), reg)
            if et.isna().any():
                avisos.append(f"{nom}: {int(et.isna().sum())} sorteos fuera de todo intervalo registrado (se excluyen de ese factor)")
            F[nom] = et
    fact = cfg.get("factores", FACTORES_BASE)
    F = {k: v for k, v in F.items() if k in fact}
    return pd.DataFrame(F), avisos


def _stat(L, Y, nl, p0):
    """χ² de HOMOGENEIDAD entre niveles: cada nivel se compara con la frecuencia agrupada de la muestra (no con p0), de modo que
    un sesgo global (igual en todos los niveles) no se confunda con un efecto del factor. L (N,m) one-hot, Y (N,K)."""
    pb = Y.mean(0)
    C = L.T @ Y
    E = nl[:, None] * pb[None, :]
    v = np.maximum(E * (1 - pb)[None, :], 1e-12)
    ok = (pb > 0) & (pb < 1)
    return float((((C - E) ** 2) / v)[:, ok].sum())


def _ic_p(p, B):
    """IC95 de Clopper-Pearson del p verdadero de permutación, a partir de p=(k+1)/(B+1)."""
    from scipy import stats
    k = int(round(p * (B + 1) - 1))
    lo = 0.0 if k <= 0 else float(stats.beta.ppf(0.025, k, B - k + 1))
    hi = 1.0 if k >= B else float(stats.beta.ppf(0.975, k + 1, B - k))
    return (round(lo, 5), round(hi, 5))


def _onehot(codigos, m):
    L = np.zeros((len(codigos), m))
    L[np.arange(len(codigos)), codigos] = 1.0
    return L


def cramer_v(a, b):
    t = pd.crosstab(a, b).to_numpy().astype(float)
    n = t.sum()
    if n == 0 or min(t.shape) < 2:
        return 0.0
    e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / n
    chi = ((t - e) ** 2 / np.maximum(e, 1e-12)).sum()
    return float(np.sqrt(chi / (n * (min(t.shape) - 1))))


def anidamiento(a, b):
    """True si cada nivel de a cae en un único nivel de b (a anidado en b) o viceversa."""
    t = pd.crosstab(a, b).to_numpy()
    return bool(((t > 0).sum(1) == 1).all() or ((t > 0).sum(0) == 1).all())


def _perm_p(cod, m, Y, p0, B, rng, estratos=None):
    """p de permutación (k+1)/(B+1) del χ² por nivel. estratos: códigos; permuta dentro de cada estrato."""
    nl = np.bincount(cod, minlength=m).astype(float)
    obs = _stat(_onehot(cod, m), Y, nl, p0)
    k = 0
    idx_est = [np.where(estratos == s)[0] for s in np.unique(estratos)] if estratos is not None else None
    for _ in range(B):
        if idx_est is None:
            pc = rng.permutation(cod)
        else:
            pc = cod.copy()
            for ix in idx_est:
                pc[ix] = cod[rng.permutation(ix)]
        if _stat(_onehot(pc, m), Y, nl, p0) >= obs - 1e-12:
            k += 1
    return obs, (k + 1) / (B + 1)


def atribuir(draws, sp, cfg=None, registros=None, seed=0, B=None, alpha=0.05, Y=None):
    """Atribución por factor. `Y` (N,E) opcional: salidas a explicar (por defecto todas las indicadoras del juego). Devuelve dict con 'factores' (lista por factor), 'confusion', 'avisos', 'resumen'."""
    sp = gs.spec(sp)
    cfg = cfg or {}
    B = int(B or cfg.get("B", 999))
    minn = int(cfg.get("min_sorteos_por_nivel", 30))
    vmax = float(cfg.get("max_cramer_v_confusion", 0.95))
    rechazar = bool(cfg.get("rechazar_confundidos", True))
    Fdf, avisos = construir_factores(draws, sp, cfg, registros)
    Y = gs.indicadores(draws.reset_index(drop=True), sp) if Y is None else np.asarray(Y, float).reshape(len(draws), -1)
    p0 = sp.p0
    rng = np.random.default_rng(seed)
    use = {}
    for nom in Fdf.columns:
        s = Fdf[nom]
        ok = s.notna()
        vc = s[ok].value_counts()
        validos = vc[vc >= minn].index
        if len(validos) < 2:
            avisos.append(f"{nom}: <2 niveles con ≥{minn} sorteos; factor omitido")
            continue
        use[nom] = s.where(s.isin(validos))
    nombres = list(use)
    # confusión por pares (sobre sorteos con ambos definidos)
    conf, confundidos = [], {n: set() for n in nombres}
    for i, a in enumerate(nombres):
        for b in nombres[i + 1:]:
            m = use[a].notna() & use[b].notna()
            if m.sum() < 2 * minn:
                continue
            v = cramer_v(use[a][m], use[b][m])
            anid = anidamiento(use[a][m], use[b][m])
            if v >= vmax or anid and v >= 0.8:
                conf.append({"a": a, "b": b, "V_cramer": round(v, 4), "anidado": anid})
                confundidos[a].add(b)
                confundidos[b].add(a)
    filas = []
    for nom in nombres:
        s = use[nom]
        m = s.notna().to_numpy()
        niv = pd.Categorical(s[m])
        cod, mm = niv.codes.astype(int), len(niv.categories)
        Ym = Y[m]
        obs, pm = _perm_p(cod, mm, Ym, p0, B, rng)
        g = {"factor": nom, "niveles": [str(x) for x in niv.categories], "n": int(m.sum()), "chi2": round(obs, 3),
             "gl": int((mm - 1) * Y.shape[1]), "efecto_por_gl": round(obs / max((mm - 1) * Y.shape[1], 1), 4), "p_marginal": pm,
             "p_min_posible": 1.0 / (B + 1.0), "IC95_p_marginal": _ic_p(pm, B), "inferencia": "ASOCIACION",
             "condicional": {}, "confundido_con": sorted(confundidos[nom])}
        for otro in nombres:
            if otro == nom or otro in confundidos[nom]:
                continue
            mo = m & use[otro].notna().to_numpy()
            if mo.sum() < 2 * minn:
                continue
            so = use[nom][mo]
            nv = pd.Categorical(so)
            cd = nv.codes.astype(int)
            est = pd.Categorical(use[otro][mo]).codes.astype(int)
            _, pc = _perm_p(cd, len(nv.categories), Y[mo], p0, B, rng, estratos=est)
            g["condicional"][otro] = pc
        filas.append(g)
    ps = np.array([g["p_marginal"] for g in filas]) if filas else np.array([])
    ph = mp.holm_bonferroni(ps) if len(ps) else ps
    for g, p in zip(filas, ph):
        g["p_marginal_holm"] = float(p)
        cond = g["condicional"]
        pcond_ok = all(v <= alpha for v in cond.values()) if cond else True
        if g["confundido_con"] and rechazar:
            g["estado"] = "NO_IDENTIFICABLE"
            g["nota"] = ("No separable de " + ", ".join(g["confundido_con"]) +
                         ": la atribución causal exige datos donde los factores varíen de forma independiente.")
        elif g["p_marginal_holm"] <= alpha and pcond_ok:
            g["estado"] = "ATRIBUIBLE"
            g["nota"] = ("Evidencia de desviación ASOCIADA a este factor, también tras controlar los demás factores disponibles. Es una "
                         "asociación observacional: no demuestra que el factor sea la causa.")
        elif g["p_marginal_holm"] <= alpha:
            g["estado"] = "EXPLICADO_POR_OTRO_FACTOR"
            g["nota"] = "Asociación marginal que desaparece al condicionar por otro factor."
        else:
            g["estado"] = "SIN_EVIDENCIA"
            g["nota"] = "Sin evidencia de efecto bajo esta prueba y periodo."
    filas.sort(key=lambda g: g["p_marginal_holm"])
    atr = [g["factor"] for g in filas if g["estado"] == "ATRIBUIBLE"]
    return {"juego": sp.clave, "B": B, "alpha": alpha, "factores": filas, "confusion": conf, "avisos": avisos,
            "resumen": {"atribuibles": atr, "no_identificables": [g["factor"] for g in filas if g["estado"] == "NO_IDENTIFICABLE"],
                        "analizados": nombres, "texto": ("Factores con evidencia de desviación: " + ", ".join(atr)) if atr
                        else "Sin factor con evidencia de desviación atribuible bajo estas pruebas y periodos."}}


# ----------------------------------------------------------------------------------------------
# LOTTERY 5.0: atribución independiente por hallazgo
# ----------------------------------------------------------------------------------------------
def resumen_atribucion(res):
    """Estado resumido de UNA atribución: ATRIBUIBLE > NO_IDENTIFICABLE > SIN_EVIDENCIA; con factor y confusores."""
    fs = res.get("factores", []) if res else []
    at = [f for f in fs if f["estado"] == "ATRIBUIBLE"]
    ni = [f for f in fs if f["estado"] == "NO_IDENTIFICABLE"]
    if at:
        f = min(at, key=lambda g: g["p_marginal_holm"])
        return {"estado": "ATRIBUIBLE", "factor": f["factor"], "p_holm": f["p_marginal_holm"], "IC95_p": f["IC95_p_marginal"],
                "confundido_con": f["confundido_con"], "inferencia": "ASOCIACION"}
    if ni:
        return {"estado": "NO_IDENTIFICABLE", "factor": None, "p_holm": min(g["p_marginal_holm"] for g in ni),
                "confundido_con": sorted({c for g in ni for c in g["confundido_con"]}), "inferencia": "ASOCIACION"}
    return {"estado": "SIN_EVIDENCIA" if fs else "NO_EVALUADA", "factor": None, "p_holm": None, "confundido_con": [],
            "inferencia": "ASOCIACION"}


def atribuir_evento(draws, sp, evento, nombre="evento", cfg=None, registros=None, seed=0, B=None, alpha=0.05):
    """Atribución de UN hallazgo: `evento` es el vector binario (N,) (o matriz (N,E)) del suceso que se quiere explicar."""
    e = np.asarray(evento, float)
    e = e.reshape(len(draws), -1)
    r = atribuir(draws, sp, cfg, registros, seed, B, alpha, Y=e)
    r["hallazgo"] = nombre
    r["resumen_hallazgo"] = resumen_atribucion(r)
    return r


def evento_de_hipotesis(draws, sp, tipo, nombre):
    """Vector binario del suceso de una hipótesis del motor: frecuencia[k] -> indicadora de la salida k; par[a,b] -> co-ocurrencia
    de las salidas a y b. Otros tipos (p. ej. sesion[s,k], que depende de la ventana de sesión) -> None (no se inventa un evento)."""
    import re
    sp = gs.spec(sp)
    Y = gs.indicadores(draws.reset_index(drop=True), sp)
    m = re.match(r"^(\w+)\[(\d+)(?:,(\d+))?\]$", str(nombre))
    if not m:
        return None
    if tipo == "frecuencia" and m.group(3) is None and int(m.group(2)) < Y.shape[1]:
        return Y[:, int(m.group(2))]
    if tipo == "par" and m.group(3) is not None and max(int(m.group(2)), int(m.group(3))) < Y.shape[1]:
        return Y[:, int(m.group(2))] * Y[:, int(m.group(3))]
    return None


def _perm_estadistico(Y, estadistico, B, rng, estratos=None):
    """p de permutación (k+1)/(B+1) de un estadístico de ventana/omnibus. Sin estratos: permuta las FILAS de Y (rompe todo el orden temporal);
    con estratos: permuta filas solo dentro de cada estrato (conserva la mezcla de ese factor y rompe lo demás)."""
    obs = float(estadistico(Y))
    idx_est = [np.where(estratos == v)[0] for v in np.unique(estratos)] if estratos is not None else None
    k = 0
    for _ in range(B):
        if idx_est is None:
            Yp = Y[rng.permutation(len(Y))]
        else:
            Yp = Y.copy()
            for ix in idx_est:
                Yp[ix] = Y[ix[rng.permutation(len(ix))]]
        if float(estadistico(Yp)) >= obs - 1e-12:
            k += 1
    return obs, (k + 1) / (B + 1)


def _veredicto_estratos(pg, filas, alpha):
    """(estado, factor, texto) a partir del p global y de las filas por factor de una re-prueba estratificada."""
    expl = [g["factor"] for g in filas if g["estado"] == "EXPLICADO_POR_FACTOR"]
    if not filas:
        return "NO_EVALUADA", None, "ningún factor con ≥2 niveles de tamaño suficiente"
    if pg > alpha:
        return "SIN_EVIDENCIA", None, "el estadístico del hallazgo no supera al azar en esta prueba: no hay nada que atribuir"
    if expl:
        return "ATRIBUIBLE", (expl[0] if len(expl) == 1 else expl), "el hallazgo desaparece al conservar la mezcla de: " + ", ".join(expl)
    return "NO_EXPLICADO", None, "el hallazgo persiste al estratificar por todos los factores disponibles"


def atribuir_estadistico(draws, sp, estadistico, nombre="hallazgo", cfg=None, registros=None, seed=0, B=None, alpha=0.05, Y=None):
    """Atribución de un hallazgo que NO es un suceso binario (ventana[k], omnibus): se vuelve a calcular SU PROPIO estadístico
    `estadistico(Y)->float` (mayor = más raro) bajo una permutación ESTRATIFICADA por cada factor.
      p_global    : permutación libre (es el p del hallazgo mismo).
      p_estratos  : permutación dentro de los niveles del factor F. Si el hallazgo desaparece (p_estratos > alpha) F lo explica;
                    si persiste (p_estratos <= alpha) queda algo que F no explica.
    Estados por factor: EXPLICADO_POR_FACTOR | NO_EXPLICADO_POR_FACTOR | SIN_HALLAZGO (p_global > alpha: nada que explicar).
    Límites: la estratificación solo puede absorber estructura GRUESA (un factor de niveles contiguos, como época); un factor intercalado
    (día de la semana) no puede explicar una ventana local. Asociación, no causalidad. Sin registros de máquina/conjunto/operador esos
    factores no existen y no se inventan."""
    sp = gs.spec(sp)
    cfg = cfg or {}
    B = int(B or cfg.get("B", 499))
    minn = int(cfg.get("min_sorteos_por_nivel", 30))
    d = draws.reset_index(drop=True)
    Y = gs.indicadores(d, sp) if Y is None else np.asarray(Y, float).reshape(len(d), -1)
    Fdf, avisos = construir_factores(d, sp, cfg, registros)
    rng = np.random.default_rng(seed)
    obs, pg = _perm_estadistico(Y, estadistico, B, rng)
    filas = []
    for nom in Fdf.columns:
        s = Fdf[nom]
        vc = s.dropna().value_counts()
        validos = vc[vc >= minn].index
        if len(validos) < 2:
            avisos.append(f"{nom}: <2 niveles con ≥{minn} sorteos; factor omitido")
            continue
        m = s.isin(validos).to_numpy()
        if m.sum() < len(d):                                       # sorteos sin nivel válido: se excluyen de este factor
            Ym, est = Y[m], pd.Categorical(s[m]).codes.astype(int)
            _, pe = _perm_estadistico(Ym, estadistico, B, rng, est)
            _, pgm = _perm_estadistico(Ym, estadistico, B, rng)
        else:
            est = pd.Categorical(s).codes.astype(int)
            _, pe = _perm_estadistico(Y, estadistico, B, rng, est)
            pgm = pg
        if pgm > alpha:
            estado = "SIN_HALLAZGO"
        elif pe > alpha:
            estado = "EXPLICADO_POR_FACTOR"
        else:
            estado = "NO_EXPLICADO_POR_FACTOR"
        filas.append({"factor": nom, "n": int(m.sum()), "niveles": [str(x) for x in validos], "p_global": pgm, "p_estratos": pe,
                      "estado": estado, "p_min_posible": 1.0 / (B + 1.0), "inferencia": "ASOCIACION"})
    est_g, fac, txt = _veredicto_estratos(pg, filas, alpha)
    return {"hallazgo": nombre, "estado": est_g, "factor": fac,
            "p_global": pg, "estadistico": obs, "B": B, "factores": filas, "avisos": avisos, "inferencia": "ASOCIACION",
            "p_holm": None, "confundido_con": [], "resumen": txt}


def estadistico_ventana(sp, k, ventanas=None):
    """Estadístico de `ventana[k]` (el del motor): máximo de LR de la salida k sobre las ventanas del scan."""
    import signal_discovery as sd
    sp = gs.spec(sp)
    vent = tuple(ventanas or sd.VENTANAS)

    def est(Y):
        v = tuple(w for w in vent if w < len(Y))
        return float(sd.scan_por_salida(Y[:, [int(k)]], sp.p0, v)[0][0]) if v else 0.0
    return est


def estadistico_omnibus(sp, tipo="scan_multivariado", ventanas=None):
    """Estadísticos omnibus re-evaluables: 'scan_multivariado' (Σ_k LR máx.) y 'chi2_frecuencias' (χ² de frecuencias por salida)."""
    import signal_discovery as sd
    sp = gs.spec(sp)
    vent = tuple(ventanas or sd.VENTANAS)
    if tipo == "scan_multivariado":
        def est(Y):
            v = tuple(w for w in vent if w < len(Y))
            return float(sd.scan_multivariado(Y, sp.p0, v)[0]) if v else 0.0
        return est
    if tipo == "chi2_frecuencias":
        def est(Y):
            n = len(Y)
            e = n * sp.p0
            return float((((Y.sum(0) - e) ** 2) / (e * (1 - sp.p0))).sum())
        return est
    raise ValueError(f"omnibus desconocido: {tipo}")


def _tabla_obs(df, col):
    return {str(r[col]): float(r["obs"]) for _, r in df.iterrows() if np.isfinite(float(r["obs"]))}


def _obs_evt(d, sp, seed):
    import evt_avanzado as ev
    return _tabla_obs(ev.correr_evt(d, sp, B=2, seed=seed), "medida")


def _obs_ising(d, sp, seed):
    import fisica_estadistica as fe
    return _tabla_obs(fe.prueba_ising(d, sp, B=2, seed=seed), "estadistico")


def _obs_geometria(d, sp, seed):
    import geometria_info as gi
    return _tabla_obs(gi.prueba_geometrica(d, sp, B=2, seed=seed), "estadistico")


def _obs_wavelet(d, sp, seed):
    import espectral_wavelet as ew
    return _tabla_obs(ew.correr_wavelet(d, sp, B=2, seed=seed)["tabla"], "estadistico")


def _obs_tda(d, sp, seed):
    import tda_avanzado as ta
    return _tabla_obs(ta.correr_tda_avanzado(d, sp, B=2, seed=seed)["tabla"], "resumen")


def _obs_kernel(d, sp, seed):
    import cambios_kernel as ck
    return {"ganancia máx. 1 corte (RBF)": float(ck.correr_kernel_cpd(d, sp, B=2, seed=seed)["ganancia_obs"])}


def _obs_crt(d, sp, seed):
    import signal_discovery as sd
    return {"crt_ewma|frecuencia": float(sd.crt_ewma_dado_frecuencia(d, sp, B=2, seed=seed)["estadistico"]),
            "crt_gap|frecuencia": float(sd.crt_gap_dado_frecuencia(d, sp, B=2, seed=seed)["estadistico"])}


# módulo -> (función que devuelve {prueba: estadístico observado}, lado de la prueba: 'der' o 'bilateral' como en el propio módulo)
MODULOS_OMNIBUS = {"evt": (_obs_evt, "der"), "ising": (_obs_ising, "bilateral"), "geometria": (_obs_geometria, "der"),
                   "wavelet": (_obs_wavelet, "der"), "tda": (_obs_tda, "bilateral"), "kernel_cpd": (_obs_kernel, "der"),
                   "crt": (_obs_crt, "der")}


def _rareza(obs, mu, lado):
    return obs if lado == "der" else abs(obs - mu)


def atribuir_modulo(draws, sp, modulo, cfg=None, registros=None, seed=0, B=None, alpha=0.05, obs_fn=None, lado=None):
    """Atribución de TODOS los estadísticos de un módulo omnibus (EVT, Ising, geometría, wavelet, TDA, KernelCPD, CRT) con una sola serie de
    re-pruebas: el módulo se vuelve a calcular sobre historiales con el orden permutado (a) libremente y (b) dentro de los niveles de cada
    factor. Devuelve {prueba: resumen} con el mismo formato que `atribuir_estadistico`.
    Si el hallazgo persiste al conservar la mezcla del factor, el factor NO lo explica; si desaparece, queda asociado a él (asociación, no causa).
    Costo: (1 + nº de factores) · B ejecuciones del módulo con B interno mínimo. Límite: solo estructura GRUESA (época, sesión) puede ser absorbida."""
    if obs_fn is None:
        if modulo not in MODULOS_OMNIBUS:
            raise ValueError(f"módulo omnibus desconocido: {modulo}")
        obs_fn, lado_def = MODULOS_OMNIBUS[modulo]
        lado = lado or lado_def
    lado = lado or "der"
    sp = gs.spec(sp)
    cfg = cfg or {}
    B = int(B or cfg.get("B_omnibus", 99))
    minn = int(cfg.get("min_sorteos_por_nivel", 30))
    d = draws.reset_index(drop=True)
    N = len(d)
    rng = np.random.default_rng(seed)
    obs0 = obs_fn(d, sp, seed)
    pruebas = sorted(obs0)
    Fdf, avisos = construir_factores(d, sp, cfg, registros)

    def corrida(perm_fun):
        v = {p: [] for p in pruebas}
        for b in range(B):
            o = obs_fn(d.iloc[perm_fun()].reset_index(drop=True), sp, seed + 1 + b)
            for p in pruebas:
                v[p].append(o.get(p, np.nan))
        return {p: np.asarray(x, float) for p, x in v.items()}

    libre = corrida(lambda: rng.permutation(N))
    mu = {p: float(np.nanmean(libre[p])) for p in pruebas}
    r_obs = {p: _rareza(obs0[p], mu[p], lado) for p in pruebas}

    def pval(nula, p):
        x = np.array([_rareza(v, mu[p], lado) for v in nula[p] if np.isfinite(v)])
        return (1 + int((x >= r_obs[p] - 1e-12).sum())) / (len(x) + 1)

    pg = {p: pval(libre, p) for p in pruebas}
    filas = {p: [] for p in pruebas}
    for nom in Fdf.columns:
        s = Fdf[nom]
        vc = s.dropna().value_counts()
        validos = vc[vc >= minn].index
        if len(validos) < 2:
            avisos.append(f"{nom}: <2 niveles con ≥{minn} sorteos; factor omitido")
            continue
        ok = s.isin(validos).to_numpy()
        idx_ok = np.where(ok)[0]
        est = pd.Categorical(s[ok]).codes.astype(int)
        grupos = [idx_ok[est == v] for v in np.unique(est)]

        def perm_est(grupos=grupos, idx_ok=idx_ok):
            perm = np.arange(N)
            for ix in grupos:
                perm[ix] = ix[rng.permutation(len(ix))]
            return perm
        nula = corrida(perm_est)
        for p in pruebas:
            pe = pval(nula, p)
            estado = "SIN_HALLAZGO" if pg[p] > alpha else ("EXPLICADO_POR_FACTOR" if pe > alpha else "NO_EXPLICADO_POR_FACTOR")
            filas[p].append({"factor": nom, "n": int(ok.sum()), "niveles": [str(x) for x in validos], "p_global": pg[p], "p_estratos": pe,
                             "estado": estado, "inferencia": "ASOCIACION"})
    out = {}
    for p in pruebas:
        est_g, fac, txt = _veredicto_estratos(pg[p], filas[p], alpha)
        out[p] = {"estado": est_g, "factor": fac, "p_holm": None, "confundido_con": [], "inferencia": "ASOCIACION", "resumen": txt,
                  "p_global": pg[p], "B": B, "factores": filas[p], "avisos": avisos}
    return out


def atribuciones_para_modulos(draws, sp, hallazgos, cfg=None, registros=None, seed=0, B=None, alpha=0.05):
    """{'modulo|prueba': resumen} para los hallazgos omnibus de la tabla unificada. Solo se re-calcula un módulo si alguno de sus hallazgos
    primarios tiene p crudo ≤ alpha (para el resto no hay nada que atribuir: SIN_EVIDENCIA sin costo). Módulos sin re-prueba definida
    (bayes, conformal...) no aparecen y quedan NO_EVALUADA."""
    out = {}
    if hallazgos is None or not len(hallazgos):
        return out
    for mod, g in hallazgos.groupby("modulo"):
        if mod not in MODULOS_OMNIBUS:
            continue
        sig = g[(g["p_mc"].astype(float) <= alpha) & (g.get("primaria", True) != False) & (g.get("estado", "") != "DESCARTADA")]  # noqa: E712
        for _, r in g.iterrows():
            if r["p_mc"] == r["p_mc"] and float(r["p_mc"]) > alpha:
                out[f"{mod}|{r['prueba']}"] = {"estado": "SIN_EVIDENCIA", "factor": None, "p_holm": None, "confundido_con": [],
                                               "inferencia": "ASOCIACION", "resumen": "p crudo > alpha: nada que atribuir"}
        if not len(sig):
            continue
        try:
            res = atribuir_modulo(draws, sp, mod, cfg, registros, seed, B, alpha)
        except Exception as e:                                        # un módulo que falla no tumba el resto
            for _, r in sig.iterrows():
                out[f"{mod}|{r['prueba']}"] = {"estado": "NO_EVALUADA", "factor": None, "p_holm": None, "confundido_con": [],
                                               "inferencia": "ASOCIACION", "motivo": f"{type(e).__name__}: {e}"}
            continue
        for _, r in sig.iterrows():
            k = str(r["prueba"])
            out[f"{mod}|{k}"] = res.get(k) or {"estado": "NO_EVALUADA", "factor": None, "p_holm": None, "confundido_con": [],
                                               "inferencia": "ASOCIACION", "motivo": "la prueba no es re-evaluable"}
    return out


MIN_SORTEOS_SESION = 60


def atribuir_sesion(draws, sp, s, k, nombre=None, cfg=None, registros=None, seed=0, B=None, alpha=0.05):
    """Atribución de la hipótesis sesion[s,k] (P(k | sesión s) != p0). El suceso solo existe DENTRO de la sesión s, así que los factores
    (época, día, máquina, conjunto, operador) se prueban únicamente entre los sorteos de esa sesión; el factor 'sesion' queda constante
    (no se atribuye a sí mismo). Devuelve el resumen del hallazgo, o NO_EVALUADA con el motivo si hay pocos sorteos."""
    sp = gs.spec(sp)
    d = draws.reset_index(drop=True)
    nombres = list(sp.sesiones)
    base = {"estado": "NO_EVALUADA", "factor": None, "p_holm": None, "confundido_con": [], "inferencia": "ASOCIACION"}
    if not (0 <= int(s) < len(nombres)) or "sesion" not in d.columns:
        return {**base, "motivo": "la sesión no existe en los datos o los sorteos no traen la columna 'sesion'"}
    sub = d[d["sesion"].astype(str) == str(nombres[int(s)])].reset_index(drop=True)
    if len(sub) < MIN_SORTEOS_SESION:
        return {**base, "motivo": f"solo {len(sub)} sorteos de la sesión {nombres[int(s)]} (< {MIN_SORTEOS_SESION}); no se atribuye"}
    Y = gs.indicadores(sub, sp)
    if not (0 <= int(k) < Y.shape[1]):
        return {**base, "motivo": "salida fuera de rango"}
    r = atribuir_evento(sub, sp, Y[:, int(k)], nombre or f"sesion[{s},{k}]", cfg, registros, seed, B, alpha)
    res = dict(r["resumen_hallazgo"])
    res["alcance"] = f"solo sorteos de la sesión {nombres[int(s)]} (n={len(sub)})"
    return res


def atribuciones_para_motor(draws, sp, tabla_motor, cfg=None, registros=None, seed=0, B=None, alpha=0.05, solo_no_descartadas=True):
    """
    Una atribución INDEPENDIENTE por cada hipótesis candidata del motor (frecuencia/par). Devuelve {hipotesis: resumen_hallazgo}.
    sesion[s,k] se atribuye solo con los sorteos de esa sesión (`atribuir_sesion`). ventana[k] se atribuye con `atribuir_estadistico` (re-prueba estratificada de su propio estadístico; los omnibus con `estadistico_omnibus`). los omnibus de módulos (EVT, Ising, geometría, wavelet, TDA, KernelCPD, CRT) con `atribuciones_para_modulos`. Los tipos no mapeables quedan 'NO_EVALUADA' (nunca heredan la atribución de otro hallazgo).
    """
    out = {}
    if tabla_motor is None or not len(tabla_motor):
        return out
    for _, r in tabla_motor.iterrows():
        nom = str(r["hipotesis"])
        if solo_no_descartadas and str(r.get("estado")) == "DESCARTADA":
            continue
        ev = evento_de_hipotesis(draws, sp, r.get("tipo"), nom)
        if ev is None and str(r.get("tipo")) == "ventana":
            import re
            m = re.match(r"^ventana\[(\d+)\]$", nom)
            if m and int(m.group(1)) < gs.indicadores(draws.reset_index(drop=True).head(2), gs.spec(sp)).shape[1]:
                res = atribuir_estadistico(draws, sp, estadistico_ventana(sp, int(m.group(1))), nom, cfg, registros, seed, B, alpha)
                out[nom] = {k: res[k] for k in ("estado", "factor", "p_holm", "confundido_con", "inferencia", "resumen", "p_global")}
                continue
        if ev is None and str(r.get("tipo")) == "sesion":
            import re
            m = re.match(r"^sesion\[(\d+),(\d+)\]$", nom)
            if m:
                out[nom] = atribuir_sesion(draws, sp, int(m.group(1)), int(m.group(2)), nom, cfg, registros, seed, B, alpha)
                continue
        if ev is None:
            out[nom] = {"estado": "NO_EVALUADA", "factor": None, "p_holm": None, "confundido_con": [], "inferencia": "ASOCIACION",
                        "motivo": f"el tipo '{r.get('tipo')}' no define un evento binario único"}
            continue
        res = atribuir_evento(draws, sp, ev, nom, cfg, registros, seed, B, alpha)
        out[nom] = res["resumen_hallazgo"]
    return out
