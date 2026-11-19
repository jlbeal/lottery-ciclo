#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
latex_tesis.py - Exportación LaTeX 2.0-thesis: lee los CSV que dejan los comandos de cada capa
(resultados/forense_tesis, capa4, validacion_negativa, economia) y arma tesis_output/main_2_0.tex con tablas, figuras de
potencia y una sección de método con la regla de decisión. No recalcula nada: solo presenta lo ya medido.
"""
import glob
import os
import re
import shutil

import numpy as np
import pandas as pd

import thesis_experiments as te

METODO = (
    "\\section*{Método y regla de decisión}\n"
    "Todos los p-valores se calibran contra el mecanismo nulo f\\'isico exacto (muestreo sin reemplazo para juegos de "
    "subconjunto, posiciones independientes para los posicionales) simulado con el mismo $N$ y la misma codificaci\\'on "
    "que los datos; las colas extremas se estiman con una Pareto Generalizada solo donde lo observado cae dentro del soporte de la cola ajustada y el estad\\'istico es continuo; en otro caso se reporta el p emp\\'irico (sin resoluci\\'on por debajo de $1/(B+1)$). Sobre los $m$ p-valores de la bater\\'ia "
    "se aplica Benjamini--Hochberg (con Benjamini--Yekutieli como robustez bajo dependencia arbitraria). La evidencia se "
    "clasifica por la proporci\\'on de rechazos $R/m$: $R=0$ compatible con azar; $0<R/m<5\\%$ d\\'ebil; "
    "$5$--$15\\%$ moderada; $>15\\%$ fuerte. Nunca se rechaza aleatoriedad con reglas del tipo ``fallan $\\ge k$ "
    "pruebas''. Los resultados son evidencia de desviaci\\'on respecto al mecanismo nulo bajo estas pruebas y periodos, "
    "no afirmaciones de fraude; la ausencia de rechazo no demuestra equidad porque la potencia est\\'a acotada (ver curvas).\n"
)


_NUM_LARGO = re.compile(r"-?\d+\.\d{5,}(?:e[+-]?\d+)?")


def _redondear_texto(df):
    """Redondea a 3 cifras significativas los números largos dentro de columnas de texto (p. ej. IC95 en tuplas)."""
    df = df.copy()
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]):
            df[c] = df[c].map(lambda v: _NUM_LARGO.sub(lambda m: f"{float(m.group()):.3g}", v) if isinstance(v, str) else v)
    return df


def _leer(patron):
    return {os.path.basename(p): pd.read_csv(p) for p in sorted(glob.glob(patron))}


def _resumen_bateria(df, k=15):
    cols = [c for c in ("prueba", "familia", "p_value", "q_BH", "q_BY", "rechaza_BH") if c in df.columns]
    return df.sort_values("p_value").head(k)[cols]


def exportar_latex_2_0(res_dir="resultados", salida="tesis_output"):
    """Devuelve (ruta_main, lista_tablas, lista_figuras, avisos). Cualquier capa sin CSV se omite y se avisa."""
    os.makedirs(salida, exist_ok=True)
    tablas, figuras, avisos = {}, [], []
    for nom, df in _leer(os.path.join(res_dir, "forense_tesis", "*_bateria.csv")).items():
        j = nom.replace("_bateria.csv", "")
        m, R = len(df), int(df["rechaza_BH"].sum()) if "rechaza_BH" in df else 0
        tablas[f"bateria_{j}"] = (_resumen_bateria(df), f"{j}: 15 p-valores más pequeños de la batería (m={m}, R={R} rechazos BH)")
    for nom, df in _leer(os.path.join(res_dir, "capa4", "*_modelos.csv")).items():
        j = nom.replace("_modelos.csv", "")
        tablas[f"capa4_{j}"] = (df, f"{j}: ganancia de información y estabilidad de modelos frente al azar")
    for nom, df in _leer(os.path.join(res_dir, "validacion_negativa", "*_escenarios.csv")).items():
        j = nom.replace("_escenarios.csv", "")
        tablas[f"validacion_{j}"] = (df, f"{j}: validación negativa (escenarios con mecanismo conocido)")
    for nom, df in _leer(os.path.join(res_dir, "validacion_negativa", "*_potencia.csv")).items():
        j = nom.replace("_potencia.csv", "")
        piv = df[df["prueba"] == "combinada"][["tipo", "efecto", "potencia", "IC95_lo", "IC95_hi", "reps"]]
        tablas[f"potencia_{j}"] = (piv, f"{j}: potencia de la regla combinada vs tamaño del efecto")
    for p in sorted(glob.glob(os.path.join(res_dir, "validacion_negativa", "*_potencia.png"))):
        dst = os.path.join(salida, os.path.basename(p))
        shutil.copy(p, dst)
        figuras.append(os.path.basename(p))
    for nom, df in _leer(os.path.join(res_dir, "economia", "*_boletos.csv")).items():
        j = nom.replace("_boletos.csv", "")
        tablas[f"economia_{j}"] = (df, f"{j}: EV por boleto bajo el modelo de popularidad supuesto")
    for nom, df in _leer(os.path.join(res_dir, "economia", "*_sensibilidad.csv")).items():
        j = nom.replace("_sensibilidad.csv", "")
        tablas[f"sens_{j}"] = (df, f"{j}: bolsa de equilibrio, boleto promedio vs menos popular")
    if not tablas:
        avisos.append("no se encontraron CSV de resultados 2.0 en " + res_dir)
    tablas = {k: (_redondear_texto(d), t) for k, (d, t) in tablas.items()}
    rutas = te.exportar_latex(tablas, salida, titulo="Auditoría 2.0-thesis de loterías mexicanas") if tablas else []
    main = os.path.join(salida, "main_2_0.tex")
    inc = [f"\\input{{tabla_{''.join(c if c.isalnum() else '_' for c in n)}.tex}}" for n, (d, _) in tablas.items() if len(d)]
    figs = [f"\\begin{{figure}}[htbp]\\centering\\includegraphics[width=\\linewidth]{{{f}}}\\caption{{Curvas de potencia "
            f"({te.tex_esc(f.replace('_potencia.png', ''))})}}\\end{{figure}}" for f in figuras]
    doc = ["\\documentclass[11pt]{article}", "\\usepackage[utf8]{inputenc}", "\\usepackage[T1]{fontenc}",
           "\\usepackage[spanish]{babel}", "\\DeclareUnicodeCharacter{2264}{\\ensuremath{\\le}}",
           "\\DeclareUnicodeCharacter{2265}{\\ensuremath{\\ge}}", "\\usepackage[margin=2.2cm]{geometry}",
           "\\usepackage{booktabs}", "\\usepackage{graphicx}", "\\title{Auditor\\'ia 2.0-thesis de loter\\'ias mexicanas}",
           "\\date{\\today}", "\\begin{document}", "\\maketitle", METODO] + inc + figs + ["\\end{document}", ""]
    with open(main, "w", encoding="utf-8") as f:
        f.write("\n".join(doc))
    return main, list(tablas), figuras, avisos
