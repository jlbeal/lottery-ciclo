#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
economia.py - CAPA 5 (2.0-thesis): valor esperado (+EV) y anti-aglomeración.

Qué SÍ hace y qué NO:
* Ningún boleto tiene mayor probabilidad de ganar que otro (el mecanismo nulo es uniforme). Elegir un boleto poco
  popular NO sube la probabilidad de ganar: solo reduce el número esperado de coganadores del premio mayor, es decir,
  el reparto del pozo. El efecto está ACOTADO: en el mejor caso (cero coganadores esperados) el factor de reparto
  pasa de f0=(1-e^-l0)/l0 a 1, con l0 = boletos_otros/espacio. `cota_mejora_anticrowding` lo calcula.
* El EV por boleto = P(k<n)·premio_k fijos + P(n)·bolsa·E[1/(1+X)], X~Poisson(l_b) los OTROS ganadores con la misma
  combinación; l_b = otros·q_b y q_b = w_b/(espacio·E[w]) con w=exp(beta·puntaje_popularidad). El puntaje y beta son un
  MODELO SUPUESTO (games_spec.PESOS_POPULARIDAD/BETA_POPULARIDAD, calibrable con ganadores.py), no una medida: por eso
  hay un barrido de sensibilidad en beta y en el número de boletos de los demás.
* Juegos con premios fijos (Tris, Gana-Gato) no tienen reparto parimutuel: el EV no depende del boleto elegido y la
  función lo declara en vez de inventar un efecto.
* No es asesoría financiera: el EV de un boleto con bolsas normales es negativo; el resultado típico de esta capa es la
  bolsa de equilibrio y cuánto del déficit puede recuperar la anti-aglomeración (poco).
"""
import math

import numpy as np
import pandas as pd

import games_spec as gs


def _w(sp, boleto, beta):
    return math.exp(beta * gs.puntaje_antipopularidad(sp, boleto))


def normalizador_w(sp, beta=None, n=5000, seed=0):
    """E[w] bajo combinaciones uniformes (MC). Devuelve (Ew, puntajes_muestra)."""
    sp = gs.spec(sp)
    beta = gs.BETA_POPULARIDAD if beta is None else beta
    rng = np.random.default_rng(seed)
    sc = []
    for _ in range(int(n)):
        if sp.tipo == "subset":
            b = rng.choice(np.arange(sp.vmin, sp.vmin + sp.V), sp.n, replace=False)
        else:
            b = rng.integers(sp.vmin, sp.vmin + sp.V, sp.n)
        sc.append(gs.puntaje_antipopularidad(sp, [int(x) for x in b]))
    sc = np.array(sc)
    return float(np.exp(beta * sc).mean()), sc


def factor_reparto(lam):
    """E[1/(1+X)] con X~Poisson(lam)."""
    return 1.0 if lam <= 0 else (1.0 - math.exp(-lam)) / lam


def cota_mejora_anticrowding(sp, otros_boletos=3_000_000):
    """Mejora máxima (fracción) del jackpot esperado que puede dar CUALQUIER elección de boleto: 1/f0 - 1."""
    sp = gs.spec(sp)
    f0 = factor_reparto(otros_boletos / sp.espacio)
    return 1.0 / f0 - 1.0


def ev_boleto(sp, boleto, bolsa, premios=None, otros_boletos=3_000_000, beta=None, impuesto=0.0, Ew=None, seed=0):
    """EV de UN boleto concreto bajo el modelo de popularidad. Devuelve dict con ev, rtp, lambda, factor y comparativo
    contra un boleto 'promedio' (uniforme)."""
    sp = gs.spec(sp)
    if sp.tipo != "subset":
        return {"ev": np.nan, "nota": "premios fijos: el EV no depende del boleto elegido (ver gs.ev_posicional)"}
    beta = gs.BETA_POPULARIDAD if beta is None else beta
    Ew = normalizador_w(sp, beta, seed=seed)[0] if Ew is None else Ew
    w = _w(sp, boleto, beta)
    lam_b = otros_boletos * w / (sp.espacio * Ew)
    lam_0 = otros_boletos / sp.espacio
    p = gs.prob_aciertos(sp)
    fijo = sum(p[k] * m for k, m in (premios or {}).items() if k < sp.n)
    ev = (fijo + p[sp.n] * bolsa * factor_reparto(lam_b)) * (1 - impuesto)
    ev0 = (fijo + p[sp.n] * bolsa * factor_reparto(lam_0)) * (1 - impuesto)
    return {"ev": ev, "rtp": ev / sp.precio, "ev_uniforme": ev0, "lambda_boleto": lam_b, "lambda_uniforme": lam_0,
            "w_relativo": w / Ew, "factor_reparto": factor_reparto(lam_b), "mejora_vs_uniforme_pct": 100 * (ev / ev0 - 1)
            if ev0 > 0 else np.nan}


def comparar_boletos(sp, boletos, bolsa, premios=None, otros_boletos=3_000_000, beta=None, impuesto=0.0, seed=0):
    """Tabla por boleto (lista de listas)."""
    sp = gs.spec(sp)
    beta = gs.BETA_POPULARIDAD if beta is None else beta
    Ew = normalizador_w(sp, beta, seed=seed)[0] if sp.tipo == "subset" else 1.0
    filas = []
    for b in boletos:
        r = ev_boleto(sp, b, bolsa, premios, otros_boletos, beta, impuesto, Ew)
        filas.append({"boleto": " ".join(map(str, b)), "pop_score": round(gs.puntaje_antipopularidad(sp, b), 4), **r})
    return pd.DataFrame(filas)


def curva_bolsa(sp, bolsas, premios=None, otros_boletos=3_000_000, beta=None, impuesto=0.0, n_cand=5000, seed=0):
    """EV vs tamaño del premio mayor para el boleto promedio y para el menos popular entre n_cand candidatos."""
    sp = gs.spec(sp)
    if sp.tipo != "subset":
        raise ValueError("curva_bolsa solo aplica a juegos subset (parimutuel)")
    beta = gs.BETA_POPULARIDAD if beta is None else beta
    Ew, sc = normalizador_w(sp, beta, n_cand, seed)
    sc_min = float(sc.min())
    lam_0 = otros_boletos / sp.espacio
    lam_b = otros_boletos * math.exp(beta * sc_min) / (sp.espacio * Ew)
    p = gs.prob_aciertos(sp)
    fijo = sum(p[k] * m for k, m in (premios or {}).items() if k < sp.n)
    filas = []
    for B in bolsas:
        e0 = (fijo + p[sp.n] * B * factor_reparto(lam_0)) * (1 - impuesto)
        e1 = (fijo + p[sp.n] * B * factor_reparto(lam_b)) * (1 - impuesto)
        filas.append({"bolsa": float(B), "ev_uniforme": e0, "ev_antipopular": e1, "rtp_uniforme": e0 / sp.precio,
                      "rtp_antipopular": e1 / sp.precio, "rentable_uniforme": e0 >= sp.precio,
                      "rentable_antipopular": e1 >= sp.precio})
    return pd.DataFrame(filas)


def bolsa_equilibrio_boleto(sp, lam_b, premios=None, impuesto=0.0):
    """Bolsa para la que EV == precio dado l_b."""
    sp = gs.spec(sp)
    p = gs.prob_aciertos(sp)
    fijo = sum(p[k] * m for k, m in (premios or {}).items() if k < sp.n)
    return (sp.precio / (1 - impuesto) - fijo) / (p[sp.n] * factor_reparto(lam_b))


def sensibilidad(sp, premios=None, betas=(0.0, 0.25, 0.5, 1.0, 2.0), otros=(1_000_000, 3_000_000, 10_000_000),
                 impuesto=0.0, n_cand=4000, seed=0):
    """Bolsa de equilibrio del boleto promedio vs el menos popular, por (beta, boletos de los demás)."""
    sp = gs.spec(sp)
    if sp.tipo != "subset":
        raise ValueError("sensibilidad solo aplica a juegos subset")
    filas = []
    for beta in betas:
        Ew, sc = normalizador_w(sp, beta, n_cand, seed)
        for o in otros:
            l0 = o / sp.espacio
            lb = o * math.exp(beta * float(sc.min())) / (sp.espacio * Ew)
            b0 = bolsa_equilibrio_boleto(sp, l0, premios, impuesto)
            b1 = bolsa_equilibrio_boleto(sp, lb, premios, impuesto)
            filas.append({"beta": beta, "otros_boletos": o, "bolsa_eq_uniforme": b0, "bolsa_eq_antipopular": b1,
                          "reduccion_pct": 100 * (1 - b1 / b0), "cota_max_pct": 100 * (1 - 1 / (1 + cota_mejora_anticrowding(sp, o)))})
    return pd.DataFrame(filas)


def prob_premio_mayor(sp, n_boletos, sorteos):
    """P(al menos un premio mayor) con n boletos distintos por sorteo durante `sorteos` sorteos."""
    sp = gs.spec(sp)
    return 1.0 - (1.0 - min(1.0, n_boletos / sp.espacio)) ** sorteos


def resumen_economico(sp, bolsa=51_600_000, premios=None, otros_boletos=3_000_000, beta=None, impuesto=0.0, n_boletos=5,
                      seed=0):
    """Resumen de la Capa 5 para un juego: dict con tablas (boletos, curva, sensibilidad) y texto."""
    sp = gs.spec(sp)
    if sp.tipo != "subset":
        return {"juego": sp.clave, "tipo": "posicional",
                "texto": "Premios fijos: no hay reparto parimutuel, por lo que elegir un boleto poco popular no cambia el EV. "
                         "El EV del juego depende solo de la tabla de premios (games_spec.ev_posicional).",
                "boletos": None, "curva": None, "sensibilidad": None}
    boletos = [b["boleto"] for b in gs.generar_boletos_ev_optimizado(sp, n_boletos, seed=seed)]
    tb = comparar_boletos(sp, boletos, bolsa, premios, otros_boletos, beta, impuesto, seed)
    eq0 = gs.bolsa_equilibrio(sp, premios, otros_boletos, impuesto)
    bolsas = np.unique(np.r_[np.linspace(0.25, 1.5, 6) * eq0, bolsa])
    cu = curva_bolsa(sp, bolsas, premios, otros_boletos, beta, impuesto, seed=seed)
    se = sensibilidad(sp, premios, impuesto=impuesto, seed=seed)
    cota = cota_mejora_anticrowding(sp, otros_boletos)
    r0 = tb["rtp"].mean()
    txt = (f"{sp.clave}: con una bolsa de {bolsa:,.0f} el retorno esperado por boleto es {r0:.1%} del precio "
           f"(EV {tb['ev'].mean():,.2f} contra precio {sp.precio:,.0f}); la bolsa de equilibrio del boleto promedio es "
           f"{eq0:,.0f}. La anti-aglomeración mejora el jackpot esperado como máximo {cota:.1%} (cota teórica) y, con el "
           f"modelo de popularidad supuesto, {tb['mejora_vs_uniforme_pct'].mean():.2f}% en estos boletos. No cambia la "
           f"probabilidad de ganar. El modelo de popularidad no está calibrado salvo que se haya corrido ganadores.py.")
    adv = []
    if otros_boletos / sp.espacio > 1.0:
        adv.append(f"ADVERTENCIA: se supusieron {otros_boletos:,} boletos de los demás sobre un espacio de {sp.espacio:,} "
                   f"combinaciones (lambda0={otros_boletos / sp.espacio:.2f}>1). El resultado depende casi por completo de ese "
                   "supuesto, no es una estimación de ventas reales: ajusta otros_boletos con la cifra de ventas del sorteo.")
        txt = adv[0] + " " + txt
    return {"juego": sp.clave, "tipo": "subset", "texto": txt, "advertencias": adv, "boletos": tb, "curva": cu, "sensibilidad": se,
            "bolsa_equilibrio_uniforme": eq0, "cota_mejora": cota}


# ----------------------------------------------------------------------------------------------
# Índice Anti-Crowding de un boleto (para la interfaz) y generación con filtro
# ----------------------------------------------------------------------------------------------
ANCHO_REJILLA = 7            # SUPUESTO: columnas de la rejilla del volante (ajustable); solo afecta al patrón geométrico
PESO_GEOMETRICO = 0.8
_CACHE_NULO = {}


def _geometrico(sp, boleto, ancho=ANCHO_REJILLA):
    """True si todos los números caen en la misma columna o la misma fila de una rejilla de `ancho` columnas (n>=3)."""
    if sp.tipo != "subset" or len(boleto) < 3:
        return False
    z = [int(x) - sp.vmin for x in boleto]
    return len({x % ancho for x in z}) == 1 or len({x // ancho for x in z}) == 1


def puntaje_crowding(sp, boleto, ancho=ANCHO_REJILLA):
    """Puntaje de popularidad del modelo (games_spec, con los pesos calibrados si se aplicaron) + patrón geométrico."""
    sp = gs.spec(sp)
    return gs.puntaje_antipopularidad(sp, boleto) + PESO_GEOMETRICO * _geometrico(sp, boleto, ancho)


def _nulo_crowding(sp, ancho, n=3000, seed=0):
    clave = (sp.clave, ancho, tuple(sorted(gs.PESOS_POPULARIDAD.items())), n, seed)
    if clave not in _CACHE_NULO:
        rng = np.random.default_rng(seed)
        sc = []
        for _ in range(n):
            if sp.tipo == "subset":
                b = rng.choice(np.arange(sp.vmin, sp.vmin + sp.V), sp.n, replace=False)
            else:
                b = rng.integers(sp.vmin, sp.vmin + sp.V, sp.n)
            sc.append(puntaje_crowding(sp, [int(x) for x in b], ancho))
        _CACHE_NULO[clave] = np.sort(sc)
    return _CACHE_NULO[clave]


def motivos_crowding(sp, boleto, ancho=ANCHO_REJILLA):
    """Lista legible de patrones populares presentes en el boleto."""
    sp = gs.spec(sp)
    v = sorted(int(x) for x in boleto) if sp.tipo == "subset" else [int(x) for x in boleto]
    m = []
    if sp.tipo == "subset":
        run = best = 1
        for a, b in zip(v, v[1:]):
            run = run + 1 if b == a + 1 else 1
            best = max(best, run)
        if best >= 3:
            m.append(f"{best} números consecutivos")
        if sp.V > 31 and all(x <= 31 for x in v):
            m.append("todos ≤ 31 (fechas de cumpleaños)")
        elif sp.V > 31 and sum(x <= 31 for x in v) >= len(v) - 1:
            m.append("casi todos ≤ 31 (fechas)")
        if _geometrico(sp, v, ancho):
            m.append(f"misma fila o columna del volante (rejilla de {ancho}, supuesto)")
    if sum(x % 5 == 0 for x in v) >= 3:
        m.append("3 o más múltiplos de 5")
    if gs._es_progresion(v):
        m.append("progresión aritmética")
    if 7 in v:
        m.append("contiene el 7")
    if sp.tipo == "posicional" and (v == v[::-1] or len(set(v)) == 1):
        m.append("capicúa / dígitos repetidos")
    return m


def indice_anticrowding(sp, boleto, ancho=ANCHO_REJILLA):
    """
    Índice 0-100: porcentaje de boletos uniformes al azar que son MÁS populares que éste según el modelo (100 = nada
    popular, ~50 = típico, ~0 = de los más jugados). No es una probabilidad de ganar ni una medida de ventas reales.
    """
    sp = gs.spec(sp)
    nulo = _nulo_crowding(sp, ancho)
    s = puntaje_crowding(sp, boleto, ancho)
    mas_populares = float((nulo > s + 1e-12).mean())
    return {"indice": round(100.0 * mas_populares, 1), "pop_score": round(float(s), 4),
            "motivos": motivos_crowding(sp, boleto, ancho)}


def generar_anticrowding(sp, scores, n_cand=1500, ancho=ANCHO_REJILLA, rng=None):
    """
    Muestrea `n_cand` boletos bajo la distribución del modelo (CSPRNG) y devuelve el menos popular. Es un filtro
    sobre muestras válidas del modelo: no cambia la probabilidad de ganar de ningún boleto.
    """
    import secrets
    sp = gs.spec(sp)
    rng = rng or secrets.SystemRandom()
    mejor, mejores = None, []
    for _ in range(int(n_cand)):
        b = gs.muestrear_boleto(sp, scores, rng)
        s = puntaje_crowding(sp, b, ancho)
        if mejor is None or s < mejor - 1e-12:
            mejor, mejores = s, [b]
        elif abs(s - mejor) <= 1e-12 and b not in mejores:
            mejores.append(b)
    b = rng.choice(mejores)
    return {"boleto": b, **indice_anticrowding(sp, b, ancho), "candidatos": int(n_cand)}


def ventas_estimadas_ganadores(juego, data_dir="Data", ultimos=20):
    """Estima boletos vendidos recientes desde `Data/ganadores_canonico.csv` usando categorías bajas de `ganadores.py`.
    Devuelve `(mediana_entera, fuente)` o `(None, None)` si no hay datos."""
    import os
    ruta = os.path.join(data_dir, "ganadores_canonico.csv")
    if not os.path.exists(ruta):
        return None, None
    try:
        import ganadores as gan_mod
        if juego not in gan_mod.EXPOSICION:
            return None, None
        gan = gan_mod.cargar_ganadores(data_dir)
        W = gan_mod.matriz_ganadores(gan, juego)
        S = gan_mod.estimar_ventas(W, juego).dropna().sort_index()
        if not len(S):
            return None, None
        rec = S.tail(int(ultimos))
        med = int(round(float(rec.median())))
        if med <= 0:
            return None, None
        return med, f"mediana ventas estimadas de ganadores_canonico.csv (últimos {len(rec)}, hasta conc. {int(rec.index[-1])})"
    except Exception:
        return None, None


_MESES_CORTO = {"ene": 1, "feb": 2, "mar": 3, "abr": 4, "may": 5, "jun": 6, "jul": 7,
                "ago": 8, "sep": 9, "set": 9, "oct": 10, "nov": 11, "dic": 12}


def _fecha_iso(txt):
    import re
    s = str(txt or "").strip()
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", s)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    m = re.search(r"(\d{1,2})/(\d{1,2})/(\d{4})", s)
    if m:
        return f"{int(m.group(3)):04d}-{int(m.group(2)):02d}-{int(m.group(1)):02d}"
    m = re.search(r"(\d{1,2})-([A-Za-z]{3})-(\d{4})", s)
    if m and m.group(2).lower() in _MESES_CORTO:
        return f"{int(m.group(3)):04d}-{_MESES_CORTO[m.group(2).lower()]:02d}-{int(m.group(1)):02d}"
    return ""


def _parsear_pozos_home(html_text):
    """Extrae bolsas anunciadas de `div.card-ConcSort` de loterianacional.gob.mx/."""
    import re
    from bs4 import BeautifulSoup
    logos = {"Bolsas_Logo_MelateRetro.svg": "Melate-Retro", "Bolsas_Logo_GanaGato.svg": "Gana-Gato"}
    soup = BeautifulSoup(html_text, "html.parser")
    out = {}
    for card in soup.find_all("div", class_="card-ConcSort"):
        imgs = [im.get("src", "").split("/")[-1] for im in card.find_all("img")]
        juego = next((logos[x] for x in imgs if x in logos), None)
        if not juego:
            continue
        txt = re.sub(r"\s+", " ", card.get_text(" ")).strip()
        m_bol = re.search(r"\$\s*([\d,]+(?:\.\d+)?)", txt)
        if not m_bol:
            continue
        bolsa = float(m_bol.group(1).replace(",", ""))
        m_con = re.search(r"Sorteo\s*\|\s*(\d+)", txt, re.I)
        conc = int(m_con.group(1)) if m_con else None
        fecha = _fecha_iso(txt)
        out[juego] = {
            "bolsa": round(bolsa, 2),
            "otros_boletos": 0,
            "fecha": fecha,
            "_fuente": f"loterianacional.gob.mx (automático{f', sorteo {conc}' if conc else ''})",
        }
    return out


def _parsear_chispazo_resultados(html_text):
    """Extrae premio mayor del último Chispazo y estima boletos vendidos desde 4to lugar (2 aciertos)."""
    import re
    from math import comb
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html_text, "html.parser")
    for tb in soup.find_all("table"):
        txt = re.sub(r"\s+", " ", tb.get_text(" ")).strip()
        m_hdr = re.search(r"Sorteo:\s*(\d+)\s+Fecha\s+(\d{1,2}/\d{1,2}/\d{4})", txt)
        if not m_hdr:
            continue
        conc, fecha = int(m_hdr.group(1)), _fecha_iso(m_hdr.group(2))
        bolsa = 0.0
        otros = 0
        fuente_extra = ""
        for tr in tb.find_all("tr"):
            cols = [re.sub(r"\s+", " ", td.get_text(" ")).strip() for td in tr.find_all(["th", "td"])]
            if len(cols) < 4:
                continue
            lug, gan_s, ind_s = cols[0].lower(), cols[2].replace(",", ""), cols[3].replace("$", "").replace(",", "")
            try:
                gan, ind = int(gan_s), float(ind_s)
            except ValueError:
                continue
            if lug.startswith("1er") and gan > 0 and ind > 0:
                bolsa = round(gan * ind, 2)
                fuente_extra = f"{gan} ganadores x ${ind:,.2f}"
            elif lug.startswith("4to") and gan > 0:
                p2 = comb(5, 2) * comb(23, 3) / comb(28, 5)
                otros = int(round(gan / p2))
        if bolsa > 0:
            return {
                "bolsa": bolsa,
                "otros_boletos": otros,
                "fecha": fecha,
                "_fuente": f"loterianacional.gob.mx/Chispazo/Resultados (sorteo {conc}: {fuente_extra}; ventas est. por 4to lugar)",
            }
    return None


def actualizar_pozos_vigentes(data_dir="Data", timeout=20, get_fn=None):
    """Actualiza `Data/pozos_vigentes.json` con los pozos oficiales vigentes de loterianacional.gob.mx."""
    import json
    import os
    import requests

    def _get(url):
        if get_fn is not None:
            return get_fn(url)
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (compatible; lottery-ai/1.0)"}, timeout=timeout)
        r.raise_for_status()
        return r.text

    ruta = os.path.join(data_dir, "pozos_vigentes.json")
    reg = {}
    if os.path.exists(ruta):
        try:
            with open(ruta, encoding="utf-8") as fh:
                reg = json.load(fh) or {}
        except (OSError, ValueError):
            reg = {}
    actualizados, errores = [], []
    try:
        home_pozos = _parsear_pozos_home(_get("https://www.loterianacional.gob.mx/"))
        for j, d in home_pozos.items():
            prev_otros = int((reg.get(j) or {}).get("otros_boletos") or 0)
            if prev_otros and not d.get("otros_boletos"):
                d["otros_boletos"] = prev_otros
            reg[j] = d
            actualizados.append(j)
    except Exception as e:
        errores.append(f"home: {type(e).__name__}: {e}")
    try:
        ch = _parsear_chispazo_resultados(_get("https://www.loterianacional.gob.mx/Chispazo/Resultados"))
        if ch:
            reg["Chispazo"] = ch
            actualizados.append("Chispazo")
    except Exception as e:
        errores.append(f"Chispazo: {type(e).__name__}: {e}")
    if actualizados:
        os.makedirs(data_dir, exist_ok=True)
        tmp = ruta + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(reg, fh, ensure_ascii=False, indent=1)
        os.replace(tmp, ruta)
    return {"actualizados": actualizados, "errores": errores, "ruta": ruta}


def estado_pozos_vigentes(data_dir="Data", max_dias=7, ahora=None):
    """Revisa antigüedad de entradas activas en `Data/pozos_vigentes.json`."""
    import datetime
    import json
    import os
    ruta = os.path.join(data_dir, "pozos_vigentes.json")
    if not os.path.exists(ruta):
        return []
    try:
        with open(ruta, encoding="utf-8") as fh:
            datos = json.load(fh) or {}
    except (OSError, ValueError):
        return []
    hoy = (ahora or datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=-6))).replace(tzinfo=None)).date()
    out = []
    for k, v in datos.items():
        if str(k).startswith("_") or not isinstance(v, dict) or not v.get("bolsa"):
            continue
        f_txt = str(v.get("fecha") or "")
        dias = None
        if f_txt:
            try:
                dias = (hoy - datetime.date.fromisoformat(f_txt[:10])).days
            except ValueError:
                dias = None
        out.append({"juego": k, "fecha": f_txt, "dias": dias, "vencido": (dias is None or dias > int(max_dias)), "bolsa": float(v["bolsa"])})
    return out


def bolsa_vigente(juego, data_dir="Data", cfg_econ=None, bolsa_cli=None, otros_cli=None):
    """Pozo y boletos ajenos a usar para `juego`, con la fuente DICHA (nunca se presenta como vigente lo que no lo es).
    Prioridad de la bolsa: argumento --bolsa > Data/pozos_vigentes.json[juego].bolsa (el pozo anunciado del PRÓXIMO sorteo, lo escribes tú)
    > último BOLSA > 0 del CSV del juego (pozo del último sorteo YA jugado: aproximación) > economia.bolsa de la configuración.
    Boletos ajenos: --otros_boletos > pozos_vigentes.json[juego].otros_boletos > ventas reales estimadas (ganadores_canonico.csv) > economia.otros_boletos.
    Devuelve (bolsa, otros_boletos, fuente_bolsa, fuente_otros)."""
    import json
    import os
    cfg_econ = cfg_econ or {}
    otros_def = int(cfg_econ.get("otros_boletos", 3_000_000))
    reg = {}
    ruta = os.path.join(data_dir, "pozos_vigentes.json")
    if os.path.exists(ruta):
        try:
            with open(ruta, encoding="utf-8") as fh:
                reg = (json.load(fh) or {}).get(juego, {}) or {}
        except (OSError, ValueError):
            reg = {}
    if otros_cli:
        otros, fo = int(otros_cli), "--otros_boletos"
    elif reg.get("otros_boletos"):
        otros, fo = int(reg["otros_boletos"]), "pozos_vigentes.json"
    else:
        est, f_est = ventas_estimadas_ganadores(juego, data_dir)
        otros, fo = (est, f_est) if est else (otros_def, "supuesto de la configuración")
    if bolsa_cli:
        return float(bolsa_cli), otros, "--bolsa", fo
    if reg.get("bolsa"):
        return float(reg["bolsa"]), otros, "pozos_vigentes.json" + (f" ({reg['fecha']})" if reg.get("fecha") else ""), fo
    try:
        import econometrics_forensic as ef
        s = ef.cargar_bolsas(juego, data_dir)
        if s is not None:
            s = s[s.index.notna() & (s > 0)].sort_index()
            if len(s):
                return float(s.iloc[-1]), otros, f"BOLSA del último sorteo jugado en el CSV (concurso {int(s.index[-1])}); NO es el pozo anunciado del próximo", fo
    except Exception:                                                  # noqa: BLE001 - se cae a la configuración, diciéndolo
        pass
    return float(cfg_econ.get("bolsa", 51_600_000)), otros, "supuesto de la configuración (51.6 M por defecto)", fo
