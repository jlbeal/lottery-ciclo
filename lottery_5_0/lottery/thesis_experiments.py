#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
thesis_experiments.py - Experimentos para la tesis y exportación LaTeX.

  * curva_potencia / mde_tabla : efecto mínimo detectable (MDE) con potencia 80% de la prueba chi2 global de
                                 frecuencias, para un sesgo de peso en UNA esfera/dígito, en función de N.
                                 (exacto para sesgo de Bernoulli condicional; chi2 no central.)
  * potencia_gate_simulada      : potencia del Honesty Gate (modelo Frecuencia) por simulación.
  * placebo_csprng              : envolvente (p95/p99/p99.9) de estadísticos forenses sobre sorteos generados
                                 con un CSPRNG (secrets.SystemRandom) — lo que haría un sorteo perfectamente
                                 aleatorio — contra los valores observados.
  * exportar_latex              : tablas .tex en tesis_output/ (sin dependencia de jinja2).
"""
import math
import os
import secrets
import sys

import numpy as np
import pandas as pd
from scipy import optimize, stats

import audit_db
import forensics as fz
import games_spec as gs


# ----------------------------------------------------------------------------------------------
# Potencia / MDE
# ----------------------------------------------------------------------------------------------
def _probs_sesgadas(sp, mult):
    """Probabilidades marginales de inclusión (subset) o por dígito (posicional) cuando el elemento 0 pesa `mult`
    veces más que los demás."""
    sp = gs.spec(sp)
    w = np.ones(sp.V)
    w[0] = mult
    if sp.tipo == "subset":
        e = fz._esim(w, sp.n)
        pi = np.array([w[i] * fz._esim(np.delete(w, i), sp.n - 1)[sp.n - 1] / e[sp.n] for i in range(sp.V)])
        return pi
    return w / w.sum()


def no_centralidad(sp, mult, N):
    sp = gs.spec(sp)
    pi = _probs_sesgadas(sp, mult)
    if sp.tipo == "subset":
        return float(N * ((pi - sp.p0) ** 2).sum() / (sp.p0 * (1 - sp.p0)))
    return float(N * sp.n * ((pi - 1 / sp.V) ** 2).sum() / (1 / sp.V))


def potencia_chi2(sp, mult, N, alpha=0.05):
    sp = gs.spec(sp)
    df = sp.V - 1 if sp.tipo == "subset" else sp.n * (sp.V - 1)
    if sp.tipo == "posicional":  # solo un bloque sesgado: el chi2 global tiene df por posición
        df = sp.n * (sp.V - 1)
    crit = stats.chi2.ppf(1 - alpha, df)
    return float(stats.ncx2.sf(crit, df, no_centralidad(sp, mult, N)))


def mde(sp, N, potencia=0.8, alpha=0.05):
    """Menor multiplicador de peso (>1) de una esfera/dígito detectable con la potencia dada."""
    f = lambda m: potencia_chi2(sp, m, N, alpha) - potencia
    try:
        return float(optimize.brentq(f, 1.0 + 1e-6, 50.0))
    except ValueError:
        return float("nan")


def mde_tabla(sp, Ns=(100, 300, 1000, 3000, 10000, 30000), potencia=0.8, alpha=0.05, N_real=None):
    sp = gs.spec(sp)
    Ns = sorted(set(Ns) | ({int(N_real)} if N_real else set()))
    filas = []
    for N in Ns:
        m = mde(sp, N, potencia, alpha)
        pi = _probs_sesgadas(sp, m) if np.isfinite(m) else None
        filas.append({"juego": sp.clave, "N": N, "MDE_peso_esfera": m,
                      "prob_esfera_justa": sp.p0 if sp.tipo == "subset" else 1 / sp.V,
                      "prob_esfera_en_MDE": float(pi[0]) if pi is not None else float("nan"),
                      "es_N_real": N == N_real})
    return pd.DataFrame(filas)


def curva_potencia(sp, mults=(1.05, 1.1, 1.2, 1.3, 1.5, 2.0), Ns=(300, 1000, 3000, 10000), alpha=0.05):
    sp = gs.spec(sp)
    return pd.DataFrame([{"juego": sp.clave, "peso": m, "N": N, "potencia": potencia_chi2(sp, m, N, alpha)}
                         for m in mults for N in Ns])


def potencia_gate_simulada(sp, mult, N, frac_test=0.33, reps=30, seed=0):
    """Fracción de réplicas en que el Honesty Gate (modelos Frecuencia/Shrink_Frec/HierBayes, Bonferroni
    sobre 29 ensayos) se abre cuando una esfera pesa `mult`. Cuesta ~reps x walk-forward."""
    import models_forensic as mf
    sp = gs.spec(sp)
    rng = np.random.default_rng(seed)
    abiertas = 0
    for r in range(reps):
        w = np.ones(sp.V)
        w[0] = mult
        if sp.tipo == "subset":
            vals = np.array([np.sort(rng.choice(sp.V, sp.n, replace=False, p=w / w.sum())) for _ in range(N)]) + sp.vmin
        else:
            vals = rng.choice(sp.V, size=(N, sp.n), p=w / w.sum()) + sp.vmin
        d = gs.simular_sorteos(sp, N, seed=seed + r)
        for i in range(sp.n):
            d[f"n{i + 1}"] = vals[:, i]
        Y = gs.indicadores(d, sp)
        ds = mf.construir_dataset(Y, gs.sesion_codes(d, sp), sp)
        st = int(N * (1 - frac_test))
        res = {}
        for nm in ("Uniforme", "Frecuencia", "Shrink_Frec", "HierBayes_Session"):
            P = mf.walk_forward(getattr(mf, nm), ds, sp, st, refit_cada=max(50, N // 10))
            res[nm] = mf.evaluar(P[:-1], Y[st:], sp)
        gate, _ = mf.honesty_gate(pd.DataFrame(res).T.astype(float), n_ensayos=29)
        abiertas += gate == "ABIERTA"
    return abiertas / reps


# ----------------------------------------------------------------------------------------------
# Placebo CSPRNG
# ----------------------------------------------------------------------------------------------
def simular_vals_csprng(sp, N, rng_sys=None):
    sp = gs.spec(sp)
    rs = rng_sys or secrets.SystemRandom()
    if sp.tipo == "subset":
        return np.array([sorted(rs.sample(range(sp.vmin, sp.vmin + sp.V), sp.n)) for _ in range(N)], dtype=int)
    return np.array([[rs.randrange(sp.vmin, sp.vmin + sp.V) for _ in range(sp.n)] for _ in range(N)], dtype=int)


DETECTORES_PLACEBO = ["chi2_frecuencias", "nist_monobit", "cusum_deriva", "esferas_pesos_LRT",
                      "higher_criticism", "bandt_pompe_H", "lempel_ziv_76", "maurer"]


def placebo_csprng(draws, sp, n_sim=200, percentiles=(95, 99, 99.9), detectores=None):
    """
    Estadístico observado vs envolvente de n_sim muestras CSPRNG con el mismo N y sesiones.
    Devuelve DataFrame: detector, observado, p95, p99, p99.9, percentil_observado, excede_99.
    """
    sp = gs.spec(sp)
    detectores = detectores or DETECTORES_PLACEBO
    tabla = {n: f for n, _, f, _, _ in fz.DETECTORES if n in detectores}
    ctx = fz.ctx_desde_draws(draws, sp)
    obs = {n: f(ctx)[0] for n, f in tabla.items()}
    rs = secrets.SystemRandom()
    nulas = {n: [] for n in tabla}
    for _ in range(n_sim):
        cb = fz.make_ctx(simular_vals_csprng(sp, len(draws), rs), ctx.ses, sp)
        for n, f in tabla.items():
            v = f(cb)[0]
            if np.isfinite(v):
                nulas[n].append(v)
    filas = []
    for n in tabla:
        z = np.array(nulas[n])
        if len(z) < 5:                      # detector sin nula utilizable (p.ej. muestra muy pequeña): NaN, no error
            filas.append({"detector": n, "observado": obs[n], **{f"p{q}": np.nan for q in percentiles},
                          "percentil_observado": np.nan, "excede_99": False})
            continue
        # cola de interés: valores grandes del estadístico |.| respecto de la media nula
        dev = np.abs(z - z.mean())
        do = abs(obs[n] - z.mean()) if np.isfinite(obs[n]) else np.nan
        fila = {"detector": n, "observado": obs[n]}
        for q in percentiles:
            fila[f"p{q}"] = float(z.mean() + np.percentile(dev, q))
        fila["percentil_observado"] = float((dev <= do).mean() * 100) if np.isfinite(do) else np.nan
        fila["excede_99"] = bool(np.isfinite(do) and do > np.percentile(dev, 99))
        filas.append(fila)
    return pd.DataFrame(filas)


# ----------------------------------------------------------------------------------------------
# LaTeX
# ----------------------------------------------------------------------------------------------
_ESC = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}", "\\": r"\textbackslash{}"}


def tex_esc(x):
    return "".join(_ESC.get(c, c) for c in str(x))


def _fmt(v, nd=4):
    if isinstance(v, (bool, np.bool_)):
        return "sí" if v else "no"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}".replace(",", "\\,")
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "--"
        if v != 0 and (abs(v) < 10 ** (-nd) or abs(v) >= 1e7):
            return f"{v:.2e}"
        return f"{v:.{nd}f}"
    return tex_esc(v)


def df_a_latex(df, caption, label, columnas=None, nd=4, max_filas=60):
    d = df[columnas] if columnas else df
    d = d.head(max_filas)
    cols = "l" * len(d.columns)
    out = ["\\begin{table}[htbp]", "\\centering", "\\small", f"\\caption{{{tex_esc(caption)}}}",
           f"\\label{{{label}}}", f"\\begin{{tabular}}{{{cols}}}", "\\hline",
           " & ".join(f"\\textbf{{{tex_esc(c)}}}" for c in d.columns) + " \\\\", "\\hline"]
    for _, r in d.iterrows():
        out.append(" & ".join(_fmt(v, nd) for v in r.tolist()) + " \\\\")
    out += ["\\hline", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(out)


def exportar_latex(tablas, carpeta="tesis_output", titulo="Auditoría estadística de loterías mexicanas",
                   nota_honestidad=None):
    """
    tablas: dict nombre -> (DataFrame, caption). Escribe una .tex por tabla y main_resultados.tex que las incluye.
    Devuelve lista de rutas.
    """
    os.makedirs(carpeta, exist_ok=True)
    rutas, inc = [], []
    for nombre, (df, cap) in tablas.items():
        if df is None or len(df) == 0:
            continue
        seg = "".join(c if c.isalnum() else "_" for c in nombre)
        p = os.path.join(carpeta, f"tabla_{seg}.tex")
        with open(p, "w", encoding="utf-8") as f:
            f.write(df_a_latex(df, cap, f"tab:{seg}"))
        rutas.append(p)
        inc.append(f"\\input{{tabla_{seg}.tex}}")
    nota = nota_honestidad or ("Los p-valores de los detectores se calibran por Monte Carlo contra sorteos justos y se "
                               "corrigen por Benjamini-Hochberg. La ausencia de rechazo no demuestra equidad: la "
                               "potencia está acotada por el efecto mínimo detectable reportado.")
    main = ["\\documentclass[11pt]{article}", "\\usepackage[utf8]{inputenc}", "\\usepackage[T1]{fontenc}",
            "\\usepackage[spanish]{babel}",
            "\\DeclareUnicodeCharacter{2264}{\\ensuremath{\\le}}",
            "\\DeclareUnicodeCharacter{2265}{\\ensuremath{\\ge}}", "\\usepackage[margin=2.2cm]{geometry}", "\\usepackage{booktabs}",
            f"\\title{{{tex_esc(titulo)}}}", "\\date{\\today}", "\\begin{document}", "\\maketitle",
            f"\\noindent {tex_esc(nota)}", ""] + inc + ["\\end{document}", ""]
    p = os.path.join(carpeta, "main_resultados.tex")
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join(main))
    rutas.append(p)
    return rutas


if __name__ == "__main__":
    for g in ("Melate", "Chispazo", "Tris"):
        print(mde_tabla(g, N_real=4000).round(4).to_string(index=False))
