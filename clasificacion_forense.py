#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
clasificacion_forense.py - Clasificación en 8 niveles ordenados (LOTTERY 4.0). Regla crítica: NUNCA se clasifica un sorteo como
manipulado o fraudulento. Los niveles describen CUÁNTA evidencia estadística hay y QUÉ falta para avanzar, no culpa.

NORMAL < EXPLORATORY_ANOMALY < STATISTICAL_ANOMALY < MULTIPLICITY_ADJUSTED_ANOMALY < INDEPENDENTLY_REPLICATED
       < PROSPECTIVELY_CONFIRMED < PHYSICAL_EVIDENCE_REQUIRED < OPERATIONAL_INVESTIGATION_REQUIRED
Los dos últimos son recomendaciones de qué datos/revisión hacen falta; no afirman causa.

LOTTERY 5.0 (Fase 1) - este módulo cumple el rol de "forensic_evidence_engine":
  * Las ocho etiquetas se conservan (compatibilidad), pero los niveles 6-7 son RECOMENDACIONES OPERATIVAS, no más fuerza estadística.
    Cada clasificación devuelve además `nivel_estadistico` (0-5: solo evidencia estadística) y `recomendacion` (ortogonal). `nivel_global`
    sigue devolviendo el máximo de las ocho etiquetas por compatibilidad; `veredicto_maestro` separa los cuatro ejes: evidencia
    estadística, reproducibilidad, integridad de datos y evidencia física, y enlaza cada conclusión con su evidencia concreta y run_id.
  * La atribución ya NO se hereda de un análisis global: cada hallazgo recibe la suya (`atribuciones_hallazgo`). Sin atribución propia
    ("NO_EVALUADA") el hallazgo no puede pasar de los niveles estadísticos y se anota qué falta.
"""
import re

NIVELES = ("NORMAL", "EXPLORATORY_ANOMALY", "STATISTICAL_ANOMALY", "MULTIPLICITY_ADJUSTED_ANOMALY", "INDEPENDENTLY_REPLICATED",
           "PROSPECTIVELY_CONFIRMED", "PHYSICAL_EVIDENCE_REQUIRED", "OPERATIONAL_INVESTIGATION_REQUIRED")

DESCRIPCION = {
    "NORMAL": "Sin evidencia de desviación respecto al mecanismo nulo bajo esta prueba y periodo.",
    "EXPLORATORY_ANOMALY": "Desviación nominal en una prueba (p crudo < α, sin confirmar con precisión Monte Carlo ni ajustar). Hipótesis a registrar, no un hallazgo.",
    "STATISTICAL_ANOMALY": "Desviación con p Monte Carlo confirmado (replicas independientes), pero sin corrección por pruebas múltiples.",
    "MULTIPLICITY_ADJUSTED_ANOMALY": "Evidencia de desviación que sobrevive a la corrección por pruebas múltiples dentro de su familia.",
    "INDEPENDENTLY_REPLICATED": "Sobrevive a la corrección y se reproduce en datos no usados para descubrirla (holdout/mitades) con el mismo sentido.",
    "PROSPECTIVELY_CONFIRMED": "Hipótesis registrada ANTES y replicada en sorteos posteriores al registro.",
    "PHYSICAL_EVIDENCE_REQUIRED": "La estadística no puede ir más lejos (factor no identificable o sin registros): se requieren mediciones/registros físicos.",
    "OPERATIONAL_INVESTIGATION_REQUIRED": "Evidencia estadística sólida asociada a un factor operativo: se recomienda revisión de procedimiento por un tercero competente. No es una conclusión sobre causas.",
}

FRASE_REGLA = ("Una anomalía estadística no constituye por sí sola evidencia de fraude; este sistema no clasifica sorteos "
               "como manipulados ni fraudulentos.")

_PROHIBIDAS = re.compile(r"\b(fraud\w*|manipulad\w*|manipulaci[oó]n\s+(demostrada|probada|confirmada)|trampa\w*|am[aá]ñad\w*|"
                         r"truc[oa]d\w*|sorteo\s+(falso|robado))\b", re.IGNORECASE)
_PERMITIDO = [re.escape(FRASE_REGLA), r"no\s+constituye[^.]*fraude[^.]*\.", r"no\s+clasifica[^.]*fraudulent\w*[^.]*\.",
              r"sin\s+afirmar[^.]*fraude[^.]*\.", r"no\s+(afirma|declara|implica)[^.]*(fraude|manipulaci[oó]n)[^.]*\.",
              r"[Nn]o\s+hay\s+evidencia\s+de\s+(fraude|manipulaci[oó]n)[^.]*\.", r"(fraude|manipulaci[oó]n)[^.]*no\s+(se\s+)?(prueba|demuestra)[^.]*\."]


def verificar_lenguaje(texto):
    """Lista de términos de acusación fuera de las fórmulas de descargo permitidas. Vacía = lenguaje aceptable."""
    t = texto or ""
    for p in _PERMITIDO:
        t = re.sub(p, " ", t)
    return sorted({m.group(0).lower() for m in _PROHIBIDAS.finditer(t)})


def clasificar(h, alpha=0.05):
    """
    h: dict con (todo opcional):
      p_crudo, p_confirmado (MC adaptativo), q_ajustado (BH/Holm de su familia), replicado (bool|None: holdout/mitades),
      confirmada_prospectiva (bool), atribucion (ATRIBUIBLE|NO_IDENTIFICABLE|SIN_EVIDENCIA|None),
      factor_atribuido (str|None), integridad_ok (bool|None), evidencia_fisica (bool|None).
    Devuelve {'nivel','indice','razones','falta','descripcion'}.
    """
    razones, falta = [], []
    p, pc, q = h.get("p_crudo"), h.get("p_confirmado"), h.get("q_ajustado")
    nivel = 0
    if p is not None and p < alpha:
        nivel = 1
        razones.append(f"p crudo={p:.3g} < α={alpha}")
        if pc is not None and pc < alpha:
            nivel = 2
            razones.append(f"p confirmado con réplicas independientes={pc:.3g}")
        else:
            falta.append("confirmar el p con Monte Carlo adaptativo (réplicas independientes)")
        if q is not None and q < alpha and nivel >= 1:
            nivel = max(nivel, 3)
            razones.append(f"q ajustado={q:.3g} < α")
        else:
            falta.append("sobrevivir a la corrección por pruebas múltiples")
        if nivel >= 3:
            if h.get("replicado") is True:
                nivel = 4
                razones.append("replica en datos no usados para descubrirla")
            else:
                falta.append("replicar en holdout / mitades independientes" if h.get("replicado") is None else "la réplica falló")
        if nivel >= 4:
            if h.get("confirmada_prospectiva") is True:
                nivel = 5
                razones.append("confirmada en sorteos posteriores al registro")
            else:
                falta.append("esperar sorteos futuros tras registrar la hipótesis")
    nivel_est = nivel                       # nivel puramente estadístico: lo que sigue solo añade RECOMENDACIONES
    at, fa = h.get("atribucion"), h.get("factor_atribuido")
    if nivel >= 4:
        if at == "NO_IDENTIFICABLE":
            nivel = 6
            razones.append("el factor no es identificable con los datos disponibles")
            falta.append("mediciones/registros físicos u operativos independientes")
        elif at == "ATRIBUIBLE" and fa in ("maquina", "conjunto", "operador") and h.get("integridad_ok") is not False:
            nivel = 7
            razones.append(f"desviación asociada al factor operativo '{fa}'")
            falta.append("revisión de procedimiento por un tercero competente (no implica causa)")
        elif at == "ATRIBUIBLE" and h.get("evidencia_fisica") is False:
            nivel = 6
            razones.append(f"asociada a '{fa}', sin evidencia física que lo respalde")
    if at == "NO_EVALUADA":
        falta.append("atribución específica de ESTE hallazgo (no se hereda la de otros hallazgos ni la global)")
    if nivel == 5 and at in (None, "NO_EVALUADA"):
        falta.append("registros de máquina/conjunto/operador para atribuir la desviación (sin ellos no se puede ir más lejos)")
    if h.get("integridad_ok") is False and nivel >= 3:
        falta.append("resolver primero los problemas de integridad de datos (duplicados/huecos/mezcla de reglas)")
        razones.append("integridad de datos con problemas: la clasificación es provisional")
    nom = NIVELES[nivel]
    est_idx = nivel_est
    rec = nom if nivel >= 6 else None
    return {"nivel": nom, "indice": nivel, "razones": razones, "falta": falta, "descripcion": DESCRIPCION[nom],
            "nivel_estadistico": NIVELES[est_idx], "indice_estadistico": est_idx, "recomendacion": rec,
            "evidencia": {"p_crudo": p, "p_confirmado": pc, "q_ajustado": q, "replicado": h.get("replicado"),
                          "confirmada_prospectiva": h.get("confirmada_prospectiva"), "atribucion": at, "factor": fa,
                          "integridad_ok": h.get("integridad_ok"), "evidencia_fisica": h.get("evidencia_fisica")}}


def _num(x):
    import numpy as np
    try:
        return None if x is None or not np.isfinite(float(x)) else float(x)
    except (TypeError, ValueError):
        return None


def clasificar_hallazgos(tabla, atribucion=None, integridad_ok=None, alpha=0.05, evidencia_fisica=None, atribuciones_hallazgo=None):
    """
    Aplica `clasificar` a la tabla `hallazgos` del motor 3.0 (DataFrame). Mapea sus columnas sin inventar campos.
    `atribuciones_hallazgo`: {"modulo|prueba": {"estado","factor"}} con la atribución PROPIA de cada hallazgo. Si falta, el hallazgo queda
    con atribución "NO_EVALUADA". `atribucion` (global por factor) ya NO se transfiere a los hallazgos omnibus: se conserva solo por
    compatibilidad de firma y se clasifica aparte con `clasificar_factores`.
    """
    out = []
    if tabla is None or not len(tabla):
        return out
    ah = atribuciones_hallazgo or {}
    for _, r in tabla.iterrows():
        if not r.get("primaria", True):
            continue
        est = r.get("estado")
        clave = f"{r.get('modulo')}|{r.get('prueba')}"
        a = ah.get(clave) or {}
        rep = r.get("estable_mitades")
        h = {"p_crudo": _num(r.get("p_mc")), "p_confirmado": _num(r.get("p_confirmado")), "q_ajustado": _num(r.get("q_BH")),
             "replicado": (None if rep is None or rep != rep else bool(rep)) if est not in ("DESCARTADA",) else None,
             "confirmada_prospectiva": est == "CONFIRMADA_PROSPECTIVA",
             "atribucion": (a.get("estado") or "NO_EVALUADA") if est != "DESCARTADA" else None, "factor_atribuido": a.get("factor"),
             "integridad_ok": integridad_ok, "evidencia_fisica": evidencia_fisica}
        c = clasificar(h, alpha)
        c.update({"modulo": r.get("modulo"), "prueba": r.get("prueba"), "estado_motor": est, "id_hallazgo": clave})
        out.append(c)
    return out


def clasificar_motor(tabla_motor, atribuciones, integridad_ok=None, alpha=0.05, evidencia_fisica=None):
    """Clasifica cada candidato NO descartado del motor de hipótesis (frecuencia/par/sesión) con SU atribución (`atribuciones[hipotesis]`)."""
    out = []
    if tabla_motor is None or not len(tabla_motor):
        return out
    for _, r in tabla_motor.iterrows():
        if str(r.get("estado")) == "DESCARTADA":
            continue
        nom = str(r["hipotesis"])
        a = (atribuciones or {}).get(nom) or {}
        rep = r.get("estable_mitades")
        h = {"p_crudo": _num(r.get("p_analitico")), "p_confirmado": None, "q_ajustado": _num(r.get("p_maxT")),
             "replicado": None if rep is None or rep != rep else bool(rep),
             "confirmada_prospectiva": str(r.get("estado")) == "CONFIRMADA_PROSPECTIVA",
             "atribucion": a.get("estado") or "NO_EVALUADA", "factor_atribuido": a.get("factor"),
             "integridad_ok": integridad_ok, "evidencia_fisica": evidencia_fisica}
        c = clasificar(h, alpha)
        c.update({"modulo": "motor", "prueba": nom, "estado_motor": r.get("estado"), "id_hallazgo": f"motor|{nom}"})
        out.append(c)
    return out


def clasificar_factores(atribucion, integridad_ok=None, alpha=0.05, evidencia_fisica=None):
    """Cada factor del análisis de atribución (sesión, máquina, ...) es SU PROPIO hallazgo: p crudo = marginal, q = Holm. Sin réplica
    independiente del factor no pasa del nivel de multiplicidad, y por tanto no llega a recomendaciones operativas."""
    out = []
    for f in (atribucion or {}).get("factores", []):
        h = {"p_crudo": f["p_marginal"], "q_ajustado": f["p_marginal_holm"], "replicado": None, "atribucion": f["estado"],
             "factor_atribuido": f["factor"], "integridad_ok": integridad_ok, "evidencia_fisica": evidencia_fisica}
        c = clasificar(h, alpha)
        c.update({"modulo": "factor", "prueba": f["factor"], "estado_motor": f["estado"], "id_hallazgo": f"factor|{f['factor']}"})
        out.append(c)
    return out


def veredicto_maestro(clases, run_id=None, integridad=None, fisico=None, alpha=0.05):
    """
    Veredicto unificado con CUATRO ejes separados (una recomendación operativa nunca se lee como fuerza estadística):
      estadistico      : máximo nivel estadístico (0-5) entre los hallazgos
      reproducibilidad : cuántos hallazgos tienen réplica / confirmación prospectiva
      integridad       : estado de integridad de datos recibido (True/False/None)
      fisico           : evidencia física disponible (True/False/None)
      recomendaciones  : PHYSICAL_EVIDENCE_REQUIRED / OPERATIONAL_INVESTIGATION_REQUIRED por hallazgo (ortogonales al nivel)
      conclusiones     : cada una con su evidencia concreta (p, q, réplica, atribución) y el run_id
    """
    clases = clases or []
    idx = max((c.get("indice_estadistico", min(c["indice"], 5)) for c in clases), default=0)
    rec = sorted({c["recomendacion"] for c in clases if c.get("recomendacion")})
    n_rep = sum(1 for c in clases if c.get("indice_estadistico", 0) >= 4)
    n_pro = sum(1 for c in clases if c.get("indice_estadistico", 0) >= 5)
    conc = [{"id_hallazgo": c.get("id_hallazgo"), "modulo": c.get("modulo"), "prueba": c.get("prueba"), "nivel_estadistico": c["nivel_estadistico"],
             "recomendacion": c.get("recomendacion"), "evidencia": c.get("evidencia"), "falta": c["falta"], "run_id": run_id}
            for c in clases if c.get("indice_estadistico", 0) >= 1]
    texto = (f"Máximo nivel ESTADÍSTICO: {NIVELES[idx]}. Hallazgos replicados: {n_rep}; confirmados prospectivamente: {n_pro}. "
             + ("Recomendaciones operativas (no son fuerza estadística): " + ", ".join(rec) + ". " if rec else "")
             + "Evidencia de desviación respecto al mecanismo nulo bajo estas pruebas y periodos; " + FRASE_REGLA)
    return {"run_id": run_id, "alpha": alpha, "estadistico": NIVELES[idx], "indice_estadistico": idx,
            "reproducibilidad": {"replicados": n_rep, "confirmados_prospectivos": n_pro, "hallazgos": len(clases)},
            "integridad": integridad, "fisico": fisico, "recomendaciones": rec, "conclusiones": conc, "texto": texto}


def nivel_global(clases):
    """Nivel máximo observado; NORMAL si no hay clases."""
    if not clases:
        return "NORMAL"
    return NIVELES[max(c["indice"] for c in clases)]
