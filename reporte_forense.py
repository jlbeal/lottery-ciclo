#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
reporte_forense.py - Informe forense en Markdown con las 12 secciones exigidas por el prompt 4.0. Todo número sale del resultado
de `forense_investigacion.investigar`; nada se redacta de memoria. El lenguaje se verifica (nunca "fraude"/"manipulado").
"""
import numpy as np
import pandas as pd

import clasificacion_forense as cl

SECCIONES = ("Resumen ejecutivo", "Frecuencias observadas y esperadas", "Tamaño del efecto", "Probabilidades y valores p",
             "Correcciones por pruebas múltiples", "Intervalos de confianza", "Resultados Monte Carlo", "Análisis temporal",
             "Resultados por máquina y conjunto de bolas", "Limitaciones de los datos", "Controles negativos", "Reproducibilidad",
             "Conclusiones y recomendaciones")


def _f(x, d=4):
    try:
        x = float(x)
    except Exception:
        return "—"
    return "—" if not np.isfinite(x) else (f"{x:.{d}g}")


def _tabla(df, cols, n=15):
    if df is None or not len(df):
        return "_Sin filas._\n"
    cols = [c for c in cols if c in df.columns]
    L = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.head(n).iterrows():
        L.append("| " + " | ".join(_f(r[c]) if isinstance(r[c], (float, np.floating)) else str(r[c]) for c in cols) + " |")
    return "\n".join(L) + "\n"


def limitaciones(res):
    """Lista honesta de limitaciones y de datos que harían falta, derivada de lo que realmente faltó en esta corrida."""
    L = []
    o = res.get("orden") or {}
    if o and not o.get("orden_fisico_disponible", True):
        L.append("El orden físico de extracción NO está disponible (los números publicados vienen ordenados): no se pueden evaluar "
                 "Plackett-Luce ni Bradley-Terry sobre datos oficiales. Dato necesario: `registros_forense/orden_fisico.csv` con el orden real de salida.")
    integ = res.get("integridad") or {}
    for p in integ.get("problemas", []):
        L.append(f"Integridad de datos: {p}.")
    fa = res.get("atribucion") or {}
    for a in fa.get("avisos", []):
        L.append(f"Atribución: {a}.")
    for g in fa.get("factores", []):
        if g["estado"] == "NO_IDENTIFICABLE":
            L.append(f"El factor «{g['factor']}» no es separable de {', '.join(g['confundido_con'])}: no se puede atribuir. "
                     "Dato necesario: periodos en que los factores varíen de forma independiente.")
    fi = res.get("fisico") or {}
    if fi.get("activo"):
        for k, v in fi.get("disponibilidad", {}).items():
            if v["estado"] != "DISPONIBLE":
                L.append(f"Forense físico ({k}): {v['estado']} — falta `{v['ruta']}` con datos reales de este juego.")
        for it in fi.get("interfaces", []):
            L.append(f"{it['modulo']}: {it['estado']} (requiere {it['requiere']}).")
    if not fi.get("activo"):
        L.append("Forense físico desactivado en este perfil; CFD, DEM, visión por computadora y audio: PENDIENTE_DE_INSTRUMENTACION "
                 "(solo existen como interfaces).")
    for e in res.get("errores", []):
        L.append(f"Módulo con error aislado — {e['modulo']}: {e['error']}.")
    if (res.get("descubrimiento") or {}).get("advertencias"):
        L += [f"Resolución Monte Carlo: {a}" for a in res["descubrimiento"]["advertencias"]]
    L.append("Los resultados son retrospectivos: describen el pasado bajo el mecanismo nulo y NO son capacidad predictiva.")
    L.append("Las pruebas de RNG (NIST, Die-Harder) no certifican una lotería física; aquí solo se usan como detectores de desviación.")
    return L


def generar_reporte(res):
    d = res.get("descubrimiento") or {}
    hall = d.get("hallazgos")
    cls = res.get("clasificacion", [])
    M = []
    M.append(f"# Informe forense LOTTERY 4.0 — {res['juego']}\n")
    M.append(f"Perfil **{res['perfil']}** · run `{res['run_id']}` · semilla {res['seed']} · α={res['alpha']} · "
             f"N de entrada {res['N_entrada']}, usados {res.get('N_usado', '—')} · duración {res.get('duracion_s', '—')} s\n")
    M.append("> " + cl.FRASE_REGLA + "\n")
    # 1
    M.append("## 1. Resumen ejecutivo\n")
    if res.get("bloqueado"):
        M.append(f"**Análisis bloqueado.** {res['bloqueado']}\n")
    else:
        M.append(f"- Nivel global de evidencia: **{res['nivel_global']}** — {cl.DESCRIPCION[res['nivel_global']]}")
        vm = res.get("veredicto_maestro")
        if vm:
            M.append(f"- Veredicto maestro (ejes separados, run `{vm['run_id']}`): estadístico **{vm['estadistico']}** · replicados "
                     f"{vm['reproducibilidad']['replicados']} · confirmados prospectivos {vm['reproducibilidad']['confirmados_prospectivos']} · "
                     f"integridad {vm['integridad']} · evidencia física {vm['fisico']}"
                     + (f" · recomendaciones operativas (NO son fuerza estadística): {', '.join(vm['recomendaciones'])}" if vm["recomendaciones"] else ""))
        n_prim = int(hall["primaria"].sum()) if hall is not None and len(hall) else 0
        n_sig = int(((hall["primaria"]) & (hall["estado"].isin(["EXPLORATORIA_PENDIENTE", "INESTABLE", "CONFIRMADA_PROSPECTIVA"]))).sum()) if n_prim else 0
        M.append(f"- Estadísticos primarios evaluados: {n_prim}; con evidencia de desviación tras BH: {n_sig}.")
        at = (res.get("atribucion") or {}).get("resumen", {})
        if at:
            M.append(f"- Atribución: {at['texto']}" + (f" No identificables: {', '.join(at['no_identificables'])}." if at["no_identificables"] else ""))
        cn = res.get("control_negativo")
        if cn:
            M.append(f"- Control negativo: falso positivo ajustado {cn['tasa_falso_positivo_ajustado']:.3f} (IC95 {cn['IC95']}) en {cn['reps']} historiales nulos.")
        M.append("")
    for k in ("advertencias",):
        for a in res.get(k, []):
            M.append(f"> ⚠ {a}")
    # 2
    M.append("\n## 2. Frecuencias observadas y esperadas\n")
    M.append("Frecuencia esperada bajo el nulo exacto: p₀ por salida (n/V en subset; 1/V por posición en posicional). "
             "Las tablas por bola/posición salen de los módulos de descubrimiento; aquí se listan los primarios.\n")
    M.append(_tabla(hall[hall["primaria"]] if hall is not None and len(hall) else None, ["modulo", "prueba", "obs", "media_nula", "z"]))
    # 3
    M.append("## 3. Tamaño del efecto\n")
    M.append(_tabla(hall, ["modulo", "prueba", "efecto", "estado"]))
    # 4
    M.append("## 4. Probabilidades y valores p\n")
    M.append(_tabla(hall, ["modulo", "prueba", "p_mc", "p_min_posible", "p_confirmado"]))
    # 5
    M.append("## 5. Correcciones por pruebas múltiples\n")
    M.append("Familia: estadísticos PRIMARIOS pre-especificados; método principal " + res["config"]["multiple_testing"]["metodo_principal"] +
             f" (q={res['config']['multiple_testing']['q']}). Los no primarios son descriptivos y no cuentan como hallazgo.\n")
    M.append(_tabla(hall[hall["primaria"]] if hall is not None and len(hall) else None, ["modulo", "prueba", "p_mc", "q_BH", "estado"]))
    # 6
    M.append("## 6. Intervalos de confianza\n")
    if hall is not None and len(hall) and "p_mc" in hall.columns:
        from mc_adaptativo import ic_clopper_pearson
        B = int(res["config"]["monte_carlo"]["B_descubrimiento"])
        L = ["| modulo | prueba | p_mc | IC95 del p (Clopper-Pearson, B=%d) |" % B, "|---|---|---|---|"]
        for _, r in hall[hall["primaria"]].head(15).iterrows():
            k = max(int(round(r["p_mc"] * (B + 1))) - 1, 0)
            lo, hi = ic_clopper_pearson(k, B)
            L.append(f"| {r['modulo']} | {r['prueba']} | {_f(r['p_mc'])} | ({lo:.4f}, {hi:.4f}) |")
        M.append("\n".join(L) + "\n")
    else:
        M.append("_Sin hallazgos._\n")
    # 7
    M.append("## 7. Resultados Monte Carlo\n")
    c = res.get("confirmacion", {})
    mc = res["config"]["monte_carlo"]
    M.append(f"Piloto B={mc['B_descubrimiento']} (descubrimiento). Confirmación adaptativa: "
             + (f"ejecutada con B={c['B']} y semilla independiente {c['semilla']} sobre {c['candidatos']} candidatos." if c.get("ejecutada")
                else "no ejecutada" + (f" ({c['motivo']})" if c.get("motivo") else "") + "."))
    pw = res.get("potencia")
    if pw and pw.get("estado") == "MEDIDA":
        M.append("\nPotencia medida con sesgo sembrado (mismo pipeline):\n")
        M.append("| efecto (peso de la bola) | potencia | IC95 | réplicas |\n|---|---|---|---|")
        for r in pw["curva"]:
            M.append(f"| {r['efecto']}x | {r['potencia']:.2f} | {r['IC95']} | {r['reps']} |")
    M.append("")
    # 8
    M.append("## 8. Análisis temporal\n")
    if hall is not None and len(hall):
        tt = hall[hall["modulo"].isin(["scan", "kernel_cpd", "wavelet", "geometria", "evt", "crt"])]
        M.append(_tabla(tt, ["modulo", "prueba", "p_mc", "q_BH", "estado"]))
    else:
        M.append("_Sin hallazgos._\n")
    # 9
    lh = res.get("laboratorio_hipotesis")
    if lh:
        M.append("## 8b. Laboratorio de hipótesis alternativas (por hallazgo)\n")
        for h in lh:
            M.append(f"- `{h['id']}` · {h['hallazgo']}: **{h.get('nivel', h['estado'])}** — {h.get('conclusion', h.get('motivo', ''))}")
        M.append("")
    M.append("## 9. Resultados por máquina y conjunto de bolas\n")
    a = res.get("atribucion")
    if a:
        L = ["| factor | n | χ² | gl | p marginal | p Holm | estado |", "|---|---|---|---|---|---|---|"]
        for g in a["factores"]:
            L.append(f"| {g['factor']} | {g['n']} | {_f(g['chi2'], 5)} | {g['gl']} | {_f(g['p_marginal'])} | {_f(g['p_marginal_holm'])} | {g['estado']} |")
        M.append("\n".join(L) + "\n")
        for g in a["factores"]:
            if g.get("condicional"):
                M.append(f"- {g['factor']} condicional: " + ", ".join(f"dado {k}: p={_f(v)}" for k, v in g["condicional"].items()))
        for g in a["factores"]:
            M.append(f"- **{g['factor']}** — {g['nota']}")
        for c_ in a["confusion"]:
            M.append(f"- Confusión detectada: {c_['a']} ~ {c_['b']} (V de Cramér={c_['V_cramer']}, anidado={c_['anidado']}).")
    else:
        M.append("_Atribución desactivada._\n")
    fi = res.get("fisico")
    if fi and fi.get("activo"):
        M.append("\n**Forense físico:** " + "; ".join(f"{k}: {v['estado']}" for k, v in fi["disponibilidad"].items()))
    # 10
    M.append("\n## 10. Limitaciones de los datos\n")
    for x in limitaciones(res):
        M.append(f"- {x}")
    # 11
    M.append("\n## 11. Controles negativos\n")
    cn = res.get("control_negativo")
    if cn:
        M.append(f"{cn['reps']} historiales nulos exactos de {cn['N']} sorteos (B={cn['B']}): falso positivo ajustado **{cn['tasa_falso_positivo_ajustado']:.3f}** "
                 f"(IC95 {cn['IC95']}), nominal α={cn['alpha']}. Proporción con algún p crudo < α: {cn['tasa_alguna_p_cruda_menor_alpha']:.3f} "
                 "(esperable muy superior a α: por eso se corrige por multiplicidad).")
    else:
        M.append("_No ejecutados en este perfil._")
    # 12
    M.append("\n## 12. Reproducibilidad\n")
    M.append(f"Semilla maestra {res['seed']}; perfil {res['perfil']}; tiempos por módulo (s): {res['tiempos']}. "
             "La configuración completa viaja en el JSON de resultados y en SQLite (`forense_resultados`).")
    # 13
    M.append("\n## 13. Conclusiones y recomendaciones\n")
    if cls:
        top = sorted(cls, key=lambda c: -c["indice"])[:5]
        for c in top:
            M.append(f"- [{c['nivel']}] {c['modulo']}:{c['prueba']} — " + ("; ".join(c["razones"]) or "sin razones") +
                     ((" · Falta: " + "; ".join(c["falta"])) if c["falta"] else ""))
    M.append("\nEvidencia de desviación respecto al mecanismo nulo bajo estas pruebas y periodos" +
             (" — presente en al menos un estadístico." if res.get("nivel_global", "NORMAL") != "NORMAL" else " — no encontrada."))
    M.append("Cualquier desviación debe replicarse prospectivamente y, si persiste, contrastarse con registros físicos y operativos antes de interpretarla.\n")
    txt = "\n".join(M)
    mal = cl.verificar_lenguaje(txt)
    if mal:
        raise ValueError(f"El informe contiene lenguaje de acusación no permitido: {mal}")
    return txt
