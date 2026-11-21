#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
multiplicidad.py - Control de multiplicidad sobre TODA la batería de pruebas (no reglas ad hoc tipo "fallan >= 2").

* bh_q / by_q          : q-valores de Benjamini-Hochberg (independencia / dependencia positiva) y de
                         Benjamini-Yekutieli (dependencia arbitraria, factor c(m) = sum 1/i).
* westfall_young_maxT  : p ajustados por FWER con la distribución permutacional del máximo (maxT, paso a paso).
* fdr_jerarquico       : FDR jerárquico por niveles (p.ej. juego -> familia -> prueba): se prueba cada grupo con el
                         p de Simes de sus hijos, BH entre grupos, y los grupos seleccionados se prueban por dentro
                         con q ajustado por la fracción seleccionada (Benjamini-Bogomolov 2014).
* FAMILIAS / ajuste_por_familias / evaluar_dependencia / CONDICIONES_VALIDEZ  (LOTTERY 5.0, Fase 1): familias de hipótesis
                         EXPLÍCITAS, control dentro de cada familia y entre familias/juegos/ventanas, diagnóstico de dependencia
                         entre pruebas y condiciones de validez documentadas de cada corrección.
* clasificar_evidencia : regla formal por proporción de rechazos R/m: R=0 compatible con azar; 0<R/m<5% débil;
                         5% <= R/m <= 15% moderada; R/m > 15% fuerte. Es evidencia de DESVIACIÓN respecto al nulo bajo
                         estas pruebas y periodos, nunca una afirmación de fraude.
"""
import numpy as np
import pandas as pd


def _validos(p):
    p = np.asarray(p, float)
    return p, ~np.isnan(p)


def p_mc(obs, nula, lado="der"):
    """p Monte Carlo con suavizado +1 (nunca 0): 'der' = P(nula >= obs), 'izq' = P(nula <= obs), 'bilateral' = min(1, 2·min(der, izq)).
    Ignora valores no finitos de la distribución nula. Fuente única (antes `anomalias._mc_p` y su 2·min repetido en cada llamada)."""
    nula = np.asarray(nula, float)
    nula = nula[np.isfinite(nula)]
    n = len(nula)
    der = (1 + int((nula >= obs).sum())) / (n + 1)
    izq = (1 + int((nula <= obs).sum())) / (n + 1)
    if lado == "der":
        return der
    if lado == "izq":
        return izq
    if lado == "bilateral":
        return float(min(1.0, 2.0 * min(der, izq)))
    raise ValueError(f"lado desconocido: {lado!r} (der|izq|bilateral)")


def bh_q(p):
    p, ok = _validos(p)
    q = np.full_like(p, np.nan)
    if ok.sum() == 0:
        return q
    pv = p[ok]
    m = len(pv)
    o = np.argsort(pv)
    r = pv[o] * m / (np.arange(m) + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    out = np.empty(m)
    out[o] = np.clip(r, 0, 1)
    q[ok] = out
    return q


def by_q(p):
    p, ok = _validos(p)
    m = int(ok.sum())
    if m == 0:
        return np.full_like(p, np.nan)
    c = float(np.sum(1.0 / np.arange(1, m + 1)))
    return np.clip(bh_q(p) * c, 0, 1)


def holm_bonferroni(p):
    """p ajustados de Holm-Bonferroni (FWER, paso descendente con monotonía). NaN se ignora."""
    p, ok = _validos(p)
    out = np.full_like(p, np.nan)
    q = p[ok]
    m = len(q)
    if m == 0:
        return out
    o = np.argsort(q)
    adj = np.minimum(1.0, (m - np.arange(m)) * q[o])
    adj = np.maximum.accumulate(adj)
    r = np.empty(m)
    r[o] = adj
    out[ok] = r
    return out


def westfall_young_maxT(stat_obs, stat_perm):
    """
    stat_obs: (m,) estadísticos observados (mayor = más raro). stat_perm: (B, m) estadísticos bajo la nula (permutación
    o simulación). Devuelve p ajustados (FWER, paso descendente con monotonía).
    """
    s = np.asarray(stat_obs, float)
    P = np.asarray(stat_perm, float)
    B, m = P.shape
    o = np.argsort(-s)
    padj = np.empty(m)
    # máximos sucesivos desde la hipótesis menos significativa hacia la más
    mx = np.maximum.accumulate(P[:, o][:, ::-1], axis=1)[:, ::-1]
    for r in range(m):
        padj[o[r]] = (1 + int((mx[:, r] >= s[o[r]]).sum())) / (B + 1)
    padj[o] = np.maximum.accumulate(padj[o])
    return np.clip(padj, 0, 1)


def westfall_young_minP(stat_obs, stat_null):
    """
    Westfall-Young minP de un solo paso, EXACTO bajo intercambiabilidad y sin estudentizar con momentos estimados (que
    descalibra el máximo cuando B es pequeño: la fila observada no participa en la estimación y sus réplicas sí).
    stat_obs (m,), stat_null (B, m): mayor = más raro. Cada columna se convierte en p empírico dentro del conjunto
    {observada} ∪ {B réplicas}; el estadístico de familia es el mínimo p de cada fila. Devuelve (p_raw, p_ajustado)
    con piso 1/(B+1).
    """
    from scipy.stats import rankdata
    A = np.vstack([np.asarray(stat_obs, float)[None, :], np.asarray(stat_null, float)])
    n = A.shape[0]
    ge = n - rankdata(A, axis=0, method="min") + 1            # #filas con valor >= (incluye la propia)
    P = ge / n
    minp = P.min(1)
    padj = np.array([(minp <= P[0, j] + 1e-15).sum() / n for j in range(A.shape[1])])
    return P[0], np.clip(padj, 0, 1)


def simes(p):
    p = np.sort(np.asarray(p, float)[~np.isnan(p)])
    m = len(p)
    return float(np.min(p * m / (np.arange(m) + 1))) if m else float("nan")


def fdr_jerarquico(df, niveles, col_p="p_value", q=0.05):
    """
    df: una fila por prueba con columnas `niveles` (lista de columnas de agrupación de lo general a lo particular, p.ej.
    ["juego", "familia"]) y `col_p`. Devuelve df con `rechaza_jerarquico` (bool) y `q_nivel` por nivel.
    Procedimiento: a cada nivel, p_grupo = Simes(p hijos); BH entre los grupos DENTRO del grupo seleccionado del nivel
    previo, usando q_ajustado = q * (rechazados / total) acumulado (Benjamini-Bogomolov).
    """
    d = df.copy()
    d["rechaza_jerarquico"] = False

    def recursivo(idx, nivel, q_act):
        if nivel == len(niveles):                              # hojas: pruebas individuales
            p = d.loc[idx, col_p].to_numpy(float)
            rech = bh_q(p) <= q_act
            d.loc[idx, "rechaza_jerarquico"] = np.where(np.isnan(p), False, rech)
            return
        grupos = d.loc[idx].groupby(niveles[nivel], sort=False)
        nombres = list(grupos.groups.keys())
        pg = np.array([simes(d.loc[grupos.groups[g], col_p].to_numpy(float)) for g in nombres])
        rech = (bh_q(pg) <= q_act) & ~np.isnan(pg)
        n_sel, n_tot = int(rech.sum()), max(1, int((~np.isnan(pg)).sum()))
        for g, r in zip(nombres, rech):
            if r:
                recursivo(list(grupos.groups[g]), nivel + 1, q_act * n_sel / n_tot)

    recursivo(list(d.index), 0, q)
    return d


def clasificar_evidencia(p, q=0.05, metodo="BH"):
    """Devuelve dict: m, R, R_sobre_m, clase ('compatible con azar' | 'evidencia débil' | 'moderada' | 'fuerte'),
    q (vector de q-valores)."""
    p = np.asarray(p, float)
    qv = bh_q(p) if metodo == "BH" else by_q(p)
    m = int((~np.isnan(p)).sum())
    R = int((qv <= q).sum())
    frac = R / m if m else 0.0
    if R == 0:
        clase = "compatible con azar"
    elif frac < 0.05:
        clase = "evidencia débil"
    elif frac <= 0.15:
        clase = "evidencia moderada"
    else:
        clase = "evidencia fuerte"
    return {"m": m, "R": R, "R_sobre_m": frac, "clase": clase, "q": qv, "metodo": metodo,
            "texto": (f"{R} de {m} pruebas rechazan al controlar FDR ({metodo}, q={q}): {clase}. Se interpreta como "
                      f"evidencia de desviación respecto al mecanismo nulo bajo estas pruebas y periodos; no es "
                      f"una prueba de manipulación.")}


# ==============================================================================================
# LOTTERY 5.0 · Fase 1: familias explícitas, dependencia y condiciones de validez
# ==============================================================================================
CONDICIONES_VALIDEZ = {
    "BH": "FDR <= q·m0/m si los p son independientes o con dependencia positiva (PRDS). Con dependencia arbitraria/negativa use BY.",
    "BY": "FDR <= q con CUALQUIER dependencia; es conservador (factor c(m)=sum 1/i): pierde potencia con m grande.",
    "Holm": "FWER <= alfa con cualquier dependencia; no requiere independencia. Más potente que Bonferroni, más conservador que maxT/minP.",
    "Westfall-Young maxT": "FWER <= alfa (subaditividad de la distribución del máximo) si los estadísticos son COMPARABLES (misma escala; estandarizar "
                           "antes) y las réplicas simulan la conjunta nula completa, incluida la dependencia. Sin réplicas conjuntas no es válido.",
    "Westfall-Young minP": "FWER <= alfa bajo intercambiabilidad de la fila observada con las réplicas (nula conjunta exacta). Un solo paso.",
    "Simes / FDR jerárquico": "Simes es válido con independencia o dependencia positiva; con dependencia arbitraria el nivel del grupo puede exceder q.",
    "clasificar_evidencia": "Heurística DESCRIPTIVA por proporción de rechazos R/m; los cortes 5% y 15% NO están calibrados contra un modelo: "
                            "no es una prueba, solo un resumen legible del número de rechazos tras controlar FDR.",
}

# Familias de hipótesis del sistema (un q por familia, definido ANTES de ver los datos). "unidad" documenta sobre qué se corrige.
FAMILIAS = {
    "omnibus_signal_discovery": {"metodo": "BH", "unidad": "pruebas primarias de Signal Discovery 3.0 por juego (12 pruebas)",
                                 "nota": "Una familia por juego; entre juegos use ajuste_por_familias(..., entre='juego')."},
    "frecuencias_por_bola": {"metodo": "Holm", "unidad": "una prueba por bola/posición dentro de un juego", "nota": "FWER: se quiere señalar bolas concretas."},
    "ventanas_temporales": {"metodo": "maxT", "unidad": "ventanas de scan estadístico (selección retrospectiva de ventana)",
                            "nota": "Obligatorio maxT/minP: elegir la mejor ventana a posteriori infla el error tipo I."},
    "atribucion_factores": {"metodo": "Holm", "unidad": "factores (máquina, conjunto, época, día...) de un hallazgo", "nota": "Holm marginal por hallazgo."},
    "bateria_nist_dieharder": {"metodo": "BH", "unidad": "pruebas NIST SP 800-22 / Dieharder por juego", "nota": "BY si se sospecha dependencia fuerte."},
}


def evaluar_dependencia(P_nula):
    """
    Diagnóstico de dependencia entre pruebas a partir de una matriz (B, m) de estadísticos (o p) simulados bajo la nula conjunta.
    Devuelve correlación de Spearman media absoluta, número efectivo de pruebas (Galwey 2009: (sum sqrt(lambda))^2 / sum lambda con
    lambda>0 de la matriz de correlación) y una recomendación honesta: BH si todas las correlaciones >= -0.05 (PRDS plausible),
    BY si hay correlaciones negativas apreciables.
    """
    from scipy.stats import spearmanr
    P = np.asarray(P_nula, float)
    B, m = P.shape
    if m < 2:
        return {"m": m, "m_efectivo": float(m), "corr_media_abs": 0.0, "corr_min": 0.0, "recomendacion": "BH", "nota": "una sola prueba"}
    R = spearmanr(P).correlation
    R = np.atleast_2d(R)
    iu = np.triu_indices(m, 1)
    off = R[iu]
    lam = np.clip(np.linalg.eigvalsh(R), 0, None)
    m_ef = float((np.sqrt(lam).sum() ** 2) / lam.sum()) if lam.sum() > 0 else float(m)
    neg = float(off.min())
    rec = "BH" if neg >= -0.05 else "BY"
    return {"m": m, "m_efectivo": m_ef, "corr_media_abs": float(np.abs(off).mean()), "corr_min": neg, "recomendacion": rec,
            "nota": ("Dependencia positiva o nula: BH es válido (PRDS plausible)." if rec == "BH"
                     else "Hay correlaciones negativas: BH no está garantizado; use BY (conservador) o maxT con nula conjunta.")}


def ajuste_por_familias(df, col_p="p_value", col_familia="familia", col_grupo=None, q=0.05, metodo=None):
    """
    Controla multiplicidad en TRES niveles y devuelve df con columnas:
      q_familia  : p ajustado DENTRO de cada familia (y de cada grupo, p. ej. juego o ventana, si col_grupo) con el método de FAMILIAS.
      q_global   : BH sobre TODAS las pruebas (entre juegos, periodos, ventanas y familias) - el control más estricto de la lista.
      q_holm_global : Holm sobre todas (FWER entre todo).
      rechaza_familia, rechaza_global (q <= q).
    `metodo` fuerza un método ("BH"|"BY"|"Holm") para todas las familias; si no, el de FAMILIAS (maxT se trata como Holm aquí: maxT
    necesita la matriz de réplicas; use westfall_young_maxT directamente).
    """
    d = df.copy()
    d["q_familia"] = np.nan
    llaves = [col_familia] + ([col_grupo] if col_grupo else [])
    for _, ix in d.groupby(llaves, sort=False).groups.items():
        fam = d.loc[ix, col_familia].iloc[0]
        met = metodo or FAMILIAS.get(fam, {}).get("metodo", "BH")
        p = d.loc[ix, col_p].to_numpy(float)
        d.loc[ix, "q_familia"] = {"BH": bh_q, "BY": by_q}.get(met, holm_bonferroni)(p)
    p_all = d[col_p].to_numpy(float)
    d["q_global"] = bh_q(p_all)
    d["q_holm_global"] = holm_bonferroni(p_all)
    d["rechaza_familia"] = d["q_familia"] <= q
    d["rechaza_global"] = d["q_global"] <= q
    return d
