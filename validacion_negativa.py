#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
validacion_negativa.py - Suite de validación negativa y curvas de potencia (2.0-thesis).

Objetivo: demostrar, con datos cuyo mecanismo CONOCEMOS, que el sistema (a) NO rechaza cuando no hay nada
(tasa de falsos positivos ~ alfa), (b) SÍ detecta defectos inyectados y (c) distingue qué detecta cada prueba. Ocho
escenarios: 1 justo, 2 sesgo de bola, 3 deriva (cambio de régimen), 4 repetición/dependencia, 5 etiquetas permutadas,
6 placebo temporal, 7 integridad de datos, 8 cambio de reglas.

Se usa una batería RÁPIDA (4 pruebas con p calibrado) con corrección de Bonferroni (m=4) a nivel alfa: marginal chi2,
e-proceso (Ville), barrido de cortes (cambio de régimen) y repetición entre sorteos consecutivos. No sustituye a la
batería completa (forense_tesis): es el banco de pruebas para medir tamaño y potencia con costo bajo.
"""
import numpy as np
import pandas as pd
from scipy import stats

import anomalias as an
import fisica_estadistica as fe
import games_spec as gs
import pruebas_extra as px

PRUEBAS = ("chi2_marginal", "eproceso", "cambio_regimen", "repeticion")


# ---------------------------------------------------------------------------------------------- integridad
def verificar_integridad(draws, sp):
    """Lista de problemas (vacía = datos limpios): nulos, fuera de rango, repetidos en un sorteo, desordenados,
    concursos duplicados o no monótonos."""
    sp = gs.spec(sp)
    cols = [f"n{i}" for i in range(1, sp.n + 1)]
    out = []
    if draws[cols].isna().any().any():
        out.append("valores nulos")
        return out
    A = draws[cols].to_numpy()
    if (A < sp.vmin).any() or (A > sp.vmin + sp.V - 1).any():
        out.append(f"valores fuera de [{sp.vmin},{sp.vmin + sp.V - 1}]: {int(((A < sp.vmin) | (A > sp.vmin + sp.V - 1)).sum())}")
    if sp.tipo == "subset":
        rep = int((np.diff(np.sort(A, axis=1), axis=1) == 0).any(axis=1).sum())
        if rep:
            out.append(f"sorteos con bola repetida: {rep}")
        if (np.diff(A, axis=1) < 0).any():
            out.append("columnas no ordenadas dentro del sorteo")
    if "concurso" in draws:
        c = draws["concurso"].to_numpy()
        if len(c) != len(set(c.tolist())):
            out.append(f"concursos duplicados: {len(c) - len(set(c.tolist()))}")
        elif (np.diff(c) <= 0).any():
            out.append("concursos no monótonos")
    return out


# ---------------------------------------------------------------------------------------------- batería rápida
def _chi2_marginal(Y, sp):
    N = len(Y)
    c = Y.sum(0)
    if sp.tipo == "subset":
        p = sp.p0
        x2 = float(((c - N * p) ** 2 / (N * p * (1 - p))).sum())
        return float(stats.chi2.sf(x2, sp.V - 1))
    x2 = 0.0
    for g in range(sp.n):
        cg = c[g * sp.V:(g + 1) * sp.V]
        x2 += float(((cg - N / sp.V) ** 2 / (N / sp.V)).sum())
    return float(stats.chi2.sf(x2, sp.n * (sp.V - 1)))


def _repeticion(vals, sp):
    N = len(vals)
    if sp.tipo == "subset":
        n, V = sp.n, sp.V
        ov = np.array([len(set(vals[i]) & set(vals[i - 1])) for i in range(1, N)])
        mu = n * n / V
        var = n * (n / V) * ((V - n) / V) * ((V - n) / (V - 1))
    else:
        ov = (vals[1:] == vals[:-1]).sum(1)
        mu, var = sp.n / sp.V, sp.n * (1 / sp.V) * (1 - 1 / sp.V)
    z = (ov.mean() - mu) / np.sqrt(var / len(ov))
    return float(2 * stats.norm.sf(abs(z)))


def bateria_rapida(draws, sp, B=60, seed=0):
    """Devuelve dict prueba -> p-valor. B = simulaciones del barrido de cortes."""
    sp = gs.spec(sp)
    problemas = verificar_integridad(draws, sp)
    if problemas:
        raise ValueError("datos con problemas de integridad, análisis bloqueado: " + "; ".join(problemas))
    vals = gs.valores(draws, sp)
    Y = gs.indicadores(vals, sp)
    p_e = an.eprocesos_bolas(draws, sp)[0][1]["p_value"]
    _, _, p_c = px.barrido_corte(Y, B=B, seed=seed, sp=sp)
    return {"chi2_marginal": _chi2_marginal(Y, sp), "eproceso": float(p_e), "cambio_regimen": float(p_c),
            "repeticion": _repeticion(vals, sp)}


def rechaza(ps, alfa=0.05):
    """Bonferroni sobre las pruebas de la batería rápida. Devuelve (rechaza, pmin_ajustado)."""
    m = len(ps)
    pa = min(1.0, min(ps.values()) * m)
    return pa <= alfa, pa


# ---------------------------------------------------------------------------------------------- generadores
def _pesos(sp, w, k=4):
    p = np.ones(sp.V)
    p[:k] = w
    return p


def simular_sesgo(sp, N, w, seed, k=4):
    """Datos con k valores favorecidos con peso relativo w (w=1 -> justo). Subset: Plackett-Luce exacto."""
    sp = gs.spec(sp)
    d = gs.simular_sorteos(sp, N, seed=seed)
    cols = [f"n{i + 1}" for i in range(sp.n)]
    if w == 1:
        return d
    if sp.tipo == "subset":
        A = np.sort(fe.simular_pl(sp, N, _pesos(sp, w, k), seed=seed + 3) + sp.vmin, axis=1)
    else:
        rng = np.random.default_rng(seed + 3)
        pr = _pesos(sp, w, k)
        A = rng.choice(sp.V, size=(N, sp.n), p=pr / pr.sum()) + sp.vmin
    d[cols] = A
    return d


def simular_deriva(sp, N, w, seed):
    """Primera mitad justa; segunda mitad con sesgo w (cambio de régimen en N/2)."""
    a = gs.simular_sorteos(gs.spec(sp), N, seed=seed)
    b = simular_sesgo(sp, N, w, seed + 100)
    cols = [f"n{i + 1}" for i in range(gs.spec(sp).n)]
    A = a[cols].to_numpy().copy()
    A[N // 2:] = b[cols].to_numpy()[N // 2:]
    a[cols] = A
    return a


def simular_repeticion(sp, N, prob, seed):
    sp = gs.spec(sp)
    d = gs.simular_sorteos(sp, N, seed=seed)
    cols = [f"n{i + 1}" for i in range(sp.n)]
    A = d[cols].to_numpy().copy()
    rng = np.random.default_rng(seed + 1)
    for i in range(1, N):
        if rng.random() < prob:
            A[i] = A[i - 1]
    d[cols] = A
    return d


# ---------------------------------------------------------------------------------------------- escenarios
def _perm_etiquetas(d, sp, seed):
    """Permuta las etiquetas de bola con una biyección fija (subset: reordena columnas después)."""
    sp = gs.spec(sp)
    rng = np.random.default_rng(seed)
    cols = [f"n{i + 1}" for i in range(sp.n)]
    pi = rng.permutation(sp.V)
    A = pi[d[cols].to_numpy() - sp.vmin] + sp.vmin
    if sp.tipo == "subset":
        A = np.sort(A, axis=1)
    out = d.copy()
    out[cols] = A
    return out


def _escenario(nombre, sp, N, seed):
    """-> (draws, esperado: 'no_rechazar' | 'rechazar', funcion_decisión opcional)."""
    sp = gs.spec(sp)
    cols = [f"n{i + 1}" for i in range(sp.n)]
    if nombre == "1_justo":
        return gs.simular_sorteos(sp, N, seed=seed), "no_rechazar"
    if nombre == "2_sesgo_bola":
        return simular_sesgo(sp, N, 3.0, seed), "rechazar"
    if nombre == "3_deriva":
        return simular_deriva(sp, N, 4.0, seed), "rechazar"
    if nombre == "4_repeticion":
        return simular_repeticion(sp, N, 0.10, seed), "rechazar"
    if nombre == "5_etiquetas_permutadas":                           # datos justos con etiquetas permutadas: nada
        return _perm_etiquetas(gs.simular_sorteos(sp, N, seed=seed), sp, seed + 7), "no_rechazar"
    if nombre == "6_placebo_temporal":                               # deriva ORIGINAL barajada en el tiempo
        d = simular_deriva(sp, N, 4.0, seed)
        rng = np.random.default_rng(seed + 11)
        d2 = d.copy()
        d2[cols] = d[cols].to_numpy()[rng.permutation(N)]
        return d2, "placebo"                                         # el cambio de régimen debe desaparecer
    if nombre == "7_integridad":
        d = gs.simular_sorteos(sp, N, seed=seed)
        d.loc[5, "concurso"] = d.loc[4, "concurso"]                  # concurso duplicado
        d.loc[10, cols[0]] = sp.vmin + sp.V + 3                      # fuera de rango
        if sp.tipo == "subset":
            d.loc[20, cols[1]] = d.loc[20, cols[0]]                  # bola repetida
        return d, "integridad"
    if nombre == "8_cambio_reglas":                                  # universo se reduce a la mitad superior a mitad de serie
        d = gs.simular_sorteos(sp, N, seed=seed)
        rng = np.random.default_rng(seed + 13)
        V2 = max(sp.n + 2, sp.V - 8)
        if sp.tipo != "subset":                                      # posicional: el universo reducido debe caber en [vmin, vmin+V-1]
            V2 = min(V2, sp.V - 1)
        if sp.tipo == "subset":
            B = np.sort(np.array([rng.choice(V2, sp.n, replace=False) for _ in range(N // 2)]) + sp.vmin, axis=1)
        else:
            B = rng.integers(0, V2, size=(N // 2, sp.n)) + sp.vmin
        A = d[cols].to_numpy().copy()
        A[N // 2:] = B
        d[cols] = A
        return d, "rechazar"
    raise ValueError(nombre)


ESCENARIOS = ("1_justo", "2_sesgo_bola", "3_deriva", "4_repeticion", "5_etiquetas_permutadas", "6_placebo_temporal",
              "7_integridad", "8_cambio_reglas")


def correr_validacion(sp, N=1000, reps=20, seed=0, alfa=0.05, B=40, escenarios=ESCENARIOS):
    """Tabla por escenario: tasa de rechazo, p mínimo ajustado mediano, comprobaciones de integridad y veredicto."""
    sp = gs.spec(sp)
    filas = []
    for nom in escenarios:
        rech, pmins, integ, cambio_p = [], [], 0, []
        for r in range(reps):
            d, esp = _escenario(nom, sp, N, seed + 1000 * r + 17)
            problemas = verificar_integridad(d, sp)
            integ += int(len(problemas) > 0)
            if nom == "7_integridad":                                # el pipeline debe BLOQUEAR el análisis, no analizar
                rech.append(False), pmins.append(1.0), cambio_p.append(1.0)
                continue
            ps = bateria_rapida(d, sp, B, seed + r)
            rr, pa = rechaza(ps, alfa)
            rech.append(rr), pmins.append(pa), cambio_p.append(ps["cambio_regimen"])
        tasa = float(np.mean(rech))
        if nom == "7_integridad":
            tasa_int = integ / reps
            ver = "OK" if tasa_int == 1.0 else "FALLA"
            filas.append({"escenario": nom, "esperado": "integridad", "tasa_rechazo": tasa, "tasa_deteccion_integridad": tasa_int,
                          "p_min_ajustado_mediano": float(np.median(pmins)), "veredicto": ver})
            continue
        if esp == "no_rechazar":
            ver = "OK" if tasa <= alfa + 2.5 * np.sqrt(alfa * (1 - alfa) / reps) else "FALLA"      # tolerancia binomial
        elif esp == "rechazar":
            ver = "OK" if tasa >= 0.8 else "FALLA"
        else:                                                                                        # placebo
            ver = "OK" if np.mean([p <= alfa for p in cambio_p]) <= alfa + 2.5 * np.sqrt(alfa * (1 - alfa) / reps) else "FALLA"
        filas.append({"escenario": nom, "esperado": esp, "tasa_rechazo": tasa,
                      "tasa_deteccion_integridad": float(integ / reps), "p_min_ajustado_mediano": float(np.median(pmins)),
                      "veredicto": ver})
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------------------------- potencia
def curva_potencia(sp, N=1000, tipo="sesgo", efectos=None, reps=30, seed=0, alfa=0.05, B=40):
    """
    Tasa de detección vs tamaño del efecto, por prueba y para la regla combinada (Bonferroni).
    tipo: 'sesgo' (peso relativo de 4 valores), 'deriva' (mismo sesgo solo en la 2a mitad), 'repeticion' (prob. de
    repetir el sorteo anterior). Efecto 0 (o peso 1) = nulo: la tasa debe quedar cerca de alfa.
    """
    sp = gs.spec(sp)
    efectos = efectos if efectos is not None else {"sesgo": (1.0, 1.25, 1.5, 2.0, 3.0), "deriva": (1.0, 1.5, 2.0, 3.0, 5.0),
                                                   "repeticion": (0.0, 0.02, 0.05, 0.10, 0.20)}[tipo]
    filas = []
    for e in efectos:
        det = {k: [] for k in PRUEBAS + ("combinada",)}
        for r in range(reps):
            s = seed + 77 * r + 5
            d = {"sesgo": lambda: simular_sesgo(sp, N, e, s), "deriva": lambda: simular_deriva(sp, N, e, s),
                 "repeticion": lambda: simular_repeticion(sp, N, e, s)}[tipo]()
            ps = bateria_rapida(d, sp, B, s)
            for k in PRUEBAS:
                det[k].append(ps[k] <= alfa)
            det["combinada"].append(rechaza(ps, alfa)[0])
        for k, v in det.items():
            p = float(np.mean(v))
            lo, hi = stats.beta.ppf([0.025, 0.975], [sum(v) + 1e-9, sum(v) + 1], [len(v) - sum(v) + 1, len(v) - sum(v) + 1e-9])
            filas.append({"tipo": tipo, "efecto": e, "prueba": k, "potencia": p, "IC95_lo": float(lo), "IC95_hi": float(hi), "reps": reps})
    return pd.DataFrame(filas)


def graficar_potencia(df, ruta_png):
    """PNG con una curva por prueba (matplotlib 'Agg')."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tipos = list(df["tipo"].unique())
    fig, axs = plt.subplots(1, len(tipos), figsize=(5.2 * len(tipos), 3.8), squeeze=False)
    for ax, t in zip(axs[0], tipos):
        sub = df[df["tipo"] == t]
        for k, g in sub.groupby("prueba"):
            ax.plot(g["efecto"], g["potencia"], marker="o", lw=2.2 if k == "combinada" else 1.2, label=k)
        ax.axhline(0.05, color="gray", ls=":", lw=0.8)
        ax.set_xlabel(f"efecto ({t})")
        ax.set_ylabel("tasa de detección")
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(f"Curva de potencia: {t}")
    axs[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ruta_png, dpi=130)
    plt.close(fig)
    return ruta_png
