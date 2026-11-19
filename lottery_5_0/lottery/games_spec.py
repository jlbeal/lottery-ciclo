#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
games_spec.py - Motor polimórfico de juegos de lotería mexicanos.

Dos familias:
  * 'subset'     : n números distintos de V (Melate, Revancha, Revanchita, Retro, Chispazo). Sin orden.
  * 'posicional' : n posiciones, cada una con un valor en [vmin, vmin+V-1] con reemplazo (Tris, Gana Gato).

Representación común para modelos y evaluación: cada sorteo es un vector binario Y de K salidas
  subset     -> K = V            (Y[v-vmin] = 1 si el número v salió)
  posicional -> K = n * V        (Y[p*V + (d-vmin)] = 1 si en la posición p salió d)
Tasa base uniforme por salida: p0 = n/V (subset) o 1/V (posicional).
"""
import datetime
import math
import os
import re
from dataclasses import dataclass
from math import comb

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GameSpec:
    clave: str
    nombre: str
    tipo: str                 # 'subset' | 'posicional'
    n: int                    # números (subset) o posiciones (posicional)
    V: int                    # tamaño del universo / alfabeto
    vmin: int                 # primer valor (1 para Melate, 0 para Tris)
    precio: float
    archivo: str
    arhp: str                 # nombre del juego en la URL Historicos?ARHP=
    prefijos: tuple           # prefijos de columnas aceptados (R1.., F1.., ...)
    sesiones: tuple = ("Unica",)
    horas: tuple = ()
    adicional: bool = False   # Melate tiene R7 (adicional)
    min_concurso: int = 1     # primer concurso con el universo VIGENTE (Melate-familia: 2089, dic-2007)

    @property
    def K(self):
        return self.V if self.tipo == "subset" else self.n * self.V

    @property
    def espacio(self):
        return comb(self.V, self.n) if self.tipo == "subset" else self.V ** self.n

    @property
    def p0(self):
        return self.n / self.V if self.tipo == "subset" else 1.0 / self.V

    @property
    def sorteos_por_dia(self):
        return max(1, len(self.sesiones))


GAMES = {
    "Melate": GameSpec("Melate", "Melate", "subset", 6, 56, 1, 15.0, "Melate.csv", "Melate",
                       ("R", "F"), adicional=True, min_concurso=2089),
    "Revancha": GameSpec("Revancha", "Revancha", "subset", 6, 56, 1, 10.0, "Revancha.csv", "Revancha", ("R", "F"),
                        min_concurso=2089),
    "Revanchita": GameSpec("Revanchita", "Revanchita", "subset", 6, 56, 1, 5.0, "Revanchita.csv", "Revanchita",
                           ("F", "R"), min_concurso=2089),
    "Melate-Retro": GameSpec("Melate-Retro", "Melate Retro", "subset", 6, 39, 1, 10.0, "Melate-Retro.csv",
                             "MelateRetro", ("F", "R")),
    "Chispazo": GameSpec("Chispazo", "Chispazo", "subset", 5, 28, 1, 10.0, "Chispazo.csv", "Chispazo",
                         ("R", "F", "N", "C"), ("Chispazo_Tres", "Chispazo_Clasico"), (15, 21)),
    "Tris": GameSpec("Tris", "Tris", "posicional", 5, 10, 0, 10.0, "Tris.csv", "Tris",
                     ("R", "D", "N", "F", "P"),
                     ("Tris_Mediodia", "Tris_Tres", "Tris_Extra", "Tris_Siete", "Tris_Clasico"),
                     (13, 15, 17, 19, 21)),
    "Gana-Gato": GameSpec("Gana-Gato", "Gana Gato", "posicional", 8, 5, 1, 10.0, "Gana-Gato.csv", "Gana Gato",
                          ("R", "C", "N", "F")),
}

# Multiplicadores de Tris (declarados por el usuario; verificar en loterianacional.gob.mx).
# (probabilidad exacta de acierto, multiplicador sobre la apuesta)
TRIS_MODALIDADES = {
    "Directa 5": (1e-5, 50000.0), "Directa 4": (1e-4, 5000.0), "Directa 3": (1e-3, 500.0),
    "Par Inicial/Final": (1e-2, 50.0), "Inicial/Final": (1e-1, 5.0),
}


def spec(clave):
    if isinstance(clave, GameSpec):
        return clave
    if clave not in GAMES:
        raise KeyError(f"Juego desconocido: {clave}. Disponibles: {list(GAMES)}")
    return GAMES[clave]


# ----------------------------------------------------------------------------------------------
# Combinatoria y valor esperado
# ----------------------------------------------------------------------------------------------
def prob_aciertos(sp):
    """P(exactamente k aciertos) de un boleto subset (hipergeométrica). Posicional: binomial por posición."""
    sp = spec(sp)
    if sp.tipo == "subset":
        tot = comb(sp.V, sp.n)
        return {k: comb(sp.n, k) * comb(sp.V - sp.n, sp.n - k) / tot for k in range(sp.n + 1)}
    p = 1.0 / sp.V
    return {k: comb(sp.n, k) * p ** k * (1 - p) ** (sp.n - k) for k in range(sp.n + 1)}


def prob_categorias_melate():
    """(pA, pN): k naturales + adicional / k naturales sin adicional, Melate (6 de 56 + adicional)."""
    V, n = 56, 6
    tot = comb(V, n)
    pk = {k: comb(n, k) * comb(V - n, n - k) for k in range(n + 1)}
    pA = {k: pk[k] * (n - k) / (V - n) / tot for k in range(n + 1)}
    pN = {k: pk[k] / tot - pA[k] for k in range(n + 1)}
    return pA, pN


def factor_compartir(otros_boletos, espacio):
    """E[1/(1+X)], X~Poisson(lambda): reparto esperado del premio mayor con coganadores."""
    lam = otros_boletos / espacio
    return 1.0 if lam <= 0 else (1.0 - math.exp(-lam)) / lam


def ev_subset(sp, bolsa, premios=None, otros_boletos=3_000_000, impuesto=0.0):
    """
    EV bruto por boleto de un juego subset.
    premios: {k_aciertos: monto} (k < n). El premio mayor (k == n) es `bolsa` compartida.
    """
    sp = spec(sp)
    if sp.tipo != "subset":
        raise ValueError("ev_subset solo aplica a juegos subset")
    premios = premios or {}
    p = prob_aciertos(sp)
    fijo = sum(p[k] * m for k, m in premios.items() if k < sp.n)
    cs = factor_compartir(otros_boletos, sp.espacio)
    jack = p[sp.n] * bolsa * cs
    ev = (fijo + jack) * (1 - impuesto)
    return {"ev": ev, "fijo": fijo * (1 - impuesto), "jackpot": jack * (1 - impuesto), "rtp": ev / sp.precio,
            "factor_compartir": cs}


def bolsa_equilibrio(sp, premios=None, otros_boletos=3_000_000, impuesto=0.0):
    """Bolsa del premio mayor para la que EV == precio (con reparto esperado)."""
    sp = spec(sp)
    p = prob_aciertos(sp)
    fijo = sum(p[k] * m for k, m in (premios or {}).items() if k < sp.n)
    cs = factor_compartir(otros_boletos, sp.espacio)
    return (sp.precio / (1 - impuesto) - fijo) / (p[sp.n] * cs)


def ev_tris(modalidad, apuesta=1.0):
    pr, mult = TRIS_MODALIDADES[modalidad]
    return {"ev": pr * mult * apuesta, "rtp": pr * mult}


def ev_posicional(sp, tabla):
    """EV de un boleto posicional con tabla {k_aciertos_exactos: premio} (Gana Gato u otros)."""
    sp = spec(sp)
    p = prob_aciertos(sp)
    ev = sum(p[k] * m for k, m in tabla.items())
    return {"ev": ev, "rtp": ev / sp.precio}


def resumen_juegos():
    filas = []
    for c, sp in GAMES.items():
        filas.append({"juego": c, "tipo": sp.tipo, "n": sp.n, "V": sp.V, "espacio": sp.espacio,
                      "precio": sp.precio, "K": sp.K, "p0": sp.p0, "sesiones": len(sp.sesiones)})
    return pd.DataFrame(filas)


# ----------------------------------------------------------------------------------------------
# Representación binaria, boletos, aciertos
# ----------------------------------------------------------------------------------------------
def valores(draws, sp):
    sp = spec(sp)
    return draws[[f"n{i}" for i in range(1, sp.n + 1)]].to_numpy(dtype=int)


def indicadores(draws_or_vals, sp):
    """Matriz Y (N, K) binaria."""
    sp = spec(sp)
    A = draws_or_vals if isinstance(draws_or_vals, np.ndarray) else valores(draws_or_vals, sp)
    N = A.shape[0]
    Y = np.zeros((N, sp.K), dtype=np.float64)
    rows = np.arange(N)[:, None]
    if sp.tipo == "subset":
        Y[rows, A - sp.vmin] = 1.0
    else:
        offs = (np.arange(sp.n) * sp.V)[None, :]
        Y[rows, offs + (A - sp.vmin)] = 1.0
    return Y


def boleto_desde_scores(sp, scores, desempate=None, tol=1e-9, rng=None):
    """
    Boleto ordenado por probabilidad: subset -> top n; posicional -> argmax por posición.
    desempate=None (defecto): orden estable determinista (lo que usa el backtest; con empates elige los primeros índices,
    por eso un modelo Uniforme daría siempre 1 2 3 4 5 6). desempate="csprng": los empates (a distancia <= tol de la
    frontera del top-n, o del máximo en cada posición) se rompen por muestreo sin reemplazo con secrets.SystemRandom,
    de modo que ante probabilidades idénticas la combinación es una muestra uniforme y no una secuencia trivial.
    """
    sp = spec(sp)
    sc = np.asarray(scores, dtype=float)
    if desempate is None:
        if sp.tipo == "subset":
            idx = np.argsort(-sc, kind="stable")[: sp.n]
            return sorted(int(i + sp.vmin) for i in idx)
        return [int(np.argmax(sc[p * sp.V:(p + 1) * sp.V]) + sp.vmin) for p in range(sp.n)]
    if desempate != "csprng":
        raise ValueError("desempate debe ser None o 'csprng'")
    import secrets
    rng = rng or secrets.SystemRandom()
    if sp.tipo == "subset":
        orden = np.argsort(-sc, kind="stable")
        umbral = sc[orden[sp.n - 1]]
        seguros = [int(i) for i in np.flatnonzero(sc > umbral + tol)]
        empatados = [int(i) for i in np.flatnonzero(np.abs(sc - umbral) <= tol)]
        falta = sp.n - len(seguros)
        elegidos = seguros + rng.sample(empatados, falta)
        return sorted(int(i + sp.vmin) for i in elegidos)
    out = []
    for p in range(sp.n):
        blq = sc[p * sp.V:(p + 1) * sp.V]
        cand = [int(i) for i in np.flatnonzero(blq >= blq.max() - tol)]
        out.append(int(rng.choice(cand) + sp.vmin))
    return out


def muestrear_boleto(sp, scores, rng=None):
    """
    Muestra UN boleto válido bajo la distribución del modelo, con CSPRNG y sin reentrenar. Subset: n números sin
    reemplazo con probabilidad proporcional a los scores marginales (Gumbel-top-k, equivale a muestreo secuencial
    proporcional); posicional: cada posición ~ su bloque de scores. Con scores uniformes es un boleto uniforme.
    """
    sp = spec(sp)
    import secrets
    rng = rng or secrets.SystemRandom()
    sc = np.clip(np.asarray(scores, dtype=float), 1e-12, None)
    if sp.tipo == "subset":
        u = np.array([min(max(rng.random(), 1e-300), 1 - 1e-16) for _ in range(len(sc))])
        g = np.log(sc) - np.log(-np.log(u))
        idx = np.argsort(-g)[: sp.n]
        return sorted(int(i + sp.vmin) for i in idx)
    out = []
    for p in range(sp.n):
        blq = sc[p * sp.V:(p + 1) * sp.V]
        c = np.cumsum(blq / blq.sum())
        out.append(int(min(np.searchsorted(c, rng.random(), side="right"), sp.V - 1) + sp.vmin))
    return out


def aciertos(sp, boleto, resultado):
    sp = spec(sp)
    if sp.tipo == "subset":
        return len(set(map(int, boleto)) & set(map(int, resultado)))
    return int(sum(int(a) == int(b) for a, b in zip(boleto, resultado)))


def rank_percentil(sp, scores, resultado):
    """Percentil medio (0..1, 1=mejor) de los valores reales dentro del ranking de scores. Azar: ~0.5."""
    sp = spec(sp)
    s = np.asarray(scores, dtype=float)
    if sp.tipo == "subset":
        vals = [int(v) - sp.vmin for v in resultado]
        return float(np.mean([(s < s[v]).sum() + 0.5 * ((s == s[v]).sum() - 1) for v in vals]) / (sp.V - 1))
    out = []
    for p, d in enumerate(resultado):
        blk = s[p * sp.V:(p + 1) * sp.V]
        v = int(d) - sp.vmin
        out.append(((blk < blk[v]).sum() + 0.5 * ((blk == blk[v]).sum() - 1)) / (sp.V - 1))
    return float(np.mean(out))


def logloss_binario(P, Y, eps=1e-12):
    """Log-loss de Bernoulli promedio por sorteo (media sobre las K salidas). P,Y: (N,K) o (K,)."""
    P = np.clip(np.asarray(P, float), eps, 1 - eps)
    Y = np.asarray(Y, float)
    ll = -(Y * np.log(P) + (1 - Y) * np.log(1 - P))
    return ll.mean(axis=-1)


def brier_binario(P, Y):
    return ((np.asarray(P, float) - np.asarray(Y, float)) ** 2).mean(axis=-1)


def logloss_uniforme(sp):
    sp = spec(sp)
    p = sp.p0
    return float(-(p * math.log(p) + (1 - p) * math.log(1 - p)))


def normalizar_scores(sp, scores, eps=1e-9):
    """Convierte scores >=0 en probabilidades marginales consistentes: suman n (subset) o 1 por posición."""
    sp = spec(sp)
    s = np.clip(np.asarray(scores, float), eps, None)
    if sp.tipo == "subset":
        return np.clip(s / s.sum() * sp.n, eps, 1 - eps)
    out = s.copy()
    for p in range(sp.n):
        b = out[p * sp.V:(p + 1) * sp.V]
        out[p * sp.V:(p + 1) * sp.V] = b / b.sum()
    return np.clip(out, eps, 1 - eps)


def uniforme_vector(sp):
    sp = spec(sp)
    return np.full(sp.K, sp.p0)


# ----------------------------------------------------------------------------------------------
# Carga y normalización de CSV
# ----------------------------------------------------------------------------------------------
def detectar_columnas(df, sp):
    sp = spec(sp)
    cols = {str(c).upper().strip(): c for c in df.columns}
    for pref in sp.prefijos:
        nombres = [f"{pref}{i}" for i in range(1, sp.n + 1)]
        if all(n in cols for n in nombres):
            return [cols[n] for n in nombres]
    raise ValueError(f"{sp.clave}: no se encontraron columnas de números con prefijos {sp.prefijos} "
                     f"(1..{sp.n}). Columnas presentes: {list(df.columns)}")


def _col(df, candidatos):
    cols = {str(c).upper().strip(): c for c in df.columns}
    for c in candidatos:
        if c in cols:
            return cols[c]
    return None


def _parse_fecha(s):
    s = s.astype(str).str.strip()
    iso = s.str.match(r"^\d{4}-\d{2}-\d{2}")
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    if iso.any():
        out[iso] = pd.to_datetime(s[iso].str[:10], format="%Y-%m-%d", errors="coerce")
    if (~iso).any():
        out[~iso] = pd.to_datetime(s[~iso].str[:10], format="%d/%m/%Y", errors="coerce")
    return out


def asignar_sesion(draws, sp, col_texto=None):
    """
    Etiqueta de sesión. Si el CSV trae hora/turno se mapea a la sesión más cercana; si no, se INFIERE
    por el orden dentro del día (supone días completos). Devuelve (serie, 'archivo'|'inferida'|'unica').
    """
    sp = spec(sp)
    if len(sp.sesiones) == 1:
        return pd.Series(sp.sesiones[0], index=draws.index), "unica"
    if col_texto is not None:
        def mapear(v):
            t = str(v)
            m = re.search(r"(\d{1,2})\s*[:h]", t)
            if m and sp.horas:
                h = int(m.group(1))
                return sp.sesiones[int(np.argmin([abs(h - x) for x in sp.horas]))]
            tl = t.lower()
            for s in sp.sesiones:
                if s.split("_")[-1].lower() in tl:
                    return s
            return None
        ser = col_texto.map(mapear)
        if ser.notna().mean() > 0.9:
            return ser.fillna(sp.sesiones[0]), "archivo"
    rk = draws.groupby(draws["fecha"].dt.date).cumcount()
    return rk.map(lambda r: sp.sesiones[min(int(r), len(sp.sesiones) - 1)]), "inferida"


def normalizar_df(df, sp, estricto=True):
    """DataFrame crudo -> draws normalizado (concurso, fecha, sesion, n1..nk) ascendente en el tiempo."""
    sp = spec(sp)
    cn = detectar_columnas(df, sp)
    cc = _col(df, ["CONCURSO", "SORTEO", "NUM_SORTEO"])
    cf = _col(df, ["FECHA", "FECHA_SORTEO", "DATE"])
    if cc is None or cf is None:
        raise ValueError(f"{sp.clave}: faltan columnas CONCURSO/FECHA. Presentes: {list(df.columns)}")
    out = pd.DataFrame({"concurso": pd.to_numeric(df[cc], errors="coerce"), "fecha": _parse_fecha(df[cf])})
    for i, c in enumerate(cn, 1):
        out[f"n{i}"] = pd.to_numeric(df[c], errors="coerce")
    sc = _col(df, ["SESION", "HORA", "HORARIO", "TURNO", "NOMBRE_SORTEO", "SORTEO_HORA"])
    if sc is not None:
        out["_ses"] = df[sc].values
    ncols = [f"n{i}" for i in range(1, sp.n + 1)]
    bad = out[["concurso", "fecha"] + ncols].isna().any(axis=1)
    lo, hi = sp.vmin, sp.vmin + sp.V - 1
    rango = ~out[ncols].apply(lambda s: s.between(lo, hi)).all(axis=1)
    dup = pd.Series(False, index=out.index)
    if sp.tipo == "subset":
        dup = out[ncols].apply(lambda r: len(set(r.dropna())) != sp.n, axis=1)
    malas = bad | rango | dup
    if malas.any() and estricto:
        ej = out[malas].head(3).to_dict("records")
        raise ValueError(f"{sp.clave}: {int(malas.sum())} filas inválidas (NaN, fuera de rango {lo}..{hi} o "
                         f"repetidos). Ejemplos: {ej}")
    out = out[~malas].copy()
    for c in ["concurso"] + ncols:
        out[c] = out[c].astype(int)
    out = out.sort_values(["fecha", "concurso"], kind="stable").reset_index(drop=True)
    ses, origen = asignar_sesion(out, sp, out["_ses"] if "_ses" in out else None)
    out["sesion"] = ses.values
    out = out.drop(columns=["_ses"], errors="ignore")
    out.attrs["sesion_origen"] = origen
    if sp.tipo == "subset":
        out[ncols] = np.sort(out[ncols].to_numpy(), axis=1)
    return out


def descartar_formato_previo(df, sp, minimo=200):
    """
    Algunos juegos tuvieron un formato anterior con MENOS posiciones (Tris: filas antiguas con 4 dígitos y la
    quinta columna vacía). Esas filas no son comparables con el formato vigente, así que se descartan junto con
    todo lo anterior a la última fila incompleta (orden cronológico). Devuelve (df_recortado, n_descartadas).
    """
    sp = spec(sp)
    try:
        cols = detectar_columnas(df, sp)
    except ValueError:
        return df, 0
    num = df[cols].apply(pd.to_numeric, errors="coerce")
    incompletas = num.isna().any(axis=1)
    if not incompletas.any():
        return df, 0
    cc = _col(df, ["CONCURSO", "SORTEO", "NUM_SORTEO"])
    cf = _col(df, ["FECHA", "FECHA_SORTEO", "DATE"])
    if cc is None or cf is None:
        return df, 0
    orden = pd.DataFrame({"f": _parse_fecha(df[cf]), "c": pd.to_numeric(df[cc], errors="coerce")}).sort_values(
        ["f", "c"], kind="stable")
    pos = np.empty(len(df), dtype=int)
    pos[orden.index.to_numpy()] = np.arange(len(df))   # posición cronológica de cada fila
    ultima = int(pos[incompletas.to_numpy()].max())
    mantener = pos > ultima
    if mantener.sum() < minimo:
        raise ValueError(f"{sp.clave}: tras descartar el formato previo (filas con posiciones vacías) quedan solo "
                         f"{int(mantener.sum())} sorteos; revisa el CSV.")
    return df[mantener].copy(), int((~mantener).sum())


def recortar_era_vigente(draws, sp):
    """
    El universo de algunos juegos CAMBIÓ con el tiempo (Melate: 39 -> 44 en 1993 -> 49 en 2005 -> 56 en dic-2007,
    concurso 2089). Mezclar eras invalida toda prueba de uniformidad. Se conservan los sorteos con
    `concurso >= sp.min_concurso` (corte EXÓGENO, declarado en GameSpec): ya no se recorta "desde la primera
    aparición del valor máximo", que sesgaba la muestra por selección.
    Guardia de seguridad (no es el corte): si aun así el valor máximo tarda tanto en aparecer que bajo un juego
    justo sería prácticamente imposible (P<1e-9), hay evidencia de un universo menor al inicio y se recorta además
    desde esa primera aparición, dejando `attrs['era_alerta']`. Devuelve (draws_recortado, n_descartados).
    """
    sp = spec(sp)
    n0 = len(draws)
    out = draws[draws["concurso"] >= sp.min_concurso].reset_index(drop=True)
    out.attrs.update(draws.attrs)
    if len(out) == 0:
        raise ValueError(f"{sp.clave}: no hay sorteos con concurso >= {sp.min_concurso}")
    A = out[[f"n{i}" for i in range(1, sp.n + 1)]].to_numpy()
    tope = sp.vmin + sp.V - 1
    idx = np.where((A == tope).any(axis=1))[0]
    if len(idx) == 0:
        raise ValueError(f"{sp.clave}: el valor máximo {tope} nunca aparece; ¿universo o columnas incorrectos?")
    q = (1 - sp.n / sp.V) if sp.tipo == "subset" else (1 - 1.0 / sp.V) ** sp.n
    umbral = int(math.ceil(math.log(1e-9) / math.log(q))) if 0 < q < 1 else 0
    i0 = int(idx[0])
    alerta = ""
    if i0 > umbral:
        alerta = (f"el valor máximo {tope} aparece por primera vez en el sorteo {i0} desde min_concurso "
                  f"(P<1e-9 en juego justo): posible universo menor previo; se recortó además hasta ahí")
        out = out.iloc[i0:].reset_index(drop=True)
        out.attrs.update(draws.attrs)
    out.attrs["era_descartados"] = n0 - len(out)
    out.attrs["era_primer_concurso"] = int(out["concurso"].iloc[0])
    out.attrs["era_alerta"] = alerta
    return out, n0 - len(out)


# ----------------------------------------------------------------------------------------------
# Volantes anti-popularidad (EV_OPTIMIZED)
# ----------------------------------------------------------------------------------------------
# Pesos de penalización: SUPUESTOS no calibrados (heurísticas de conducta de apostadores, no mediciones).
# Solo afectan el reparto de un premio parimutuel (Melate/Revancha/Revanchita/Retro/Chispazo/Gana-Gato);
# en Tris (momios fijos) no cambian el valor esperado. No alteran la probabilidad de acertar.
PESOS_POPULARIDAD = {"cumple": 1.0, "mes": 1.0, "siete": 0.5, "multiplos": 0.8, "progresion": 1.5,
                     "consecutivos": 1.0, "dispersion": 1.0}
BETA_POPULARIDAD = 0.5     # w(boleto) = exp(beta * puntaje): tasa relativa de elección por otros jugadores


def _es_progresion(v):
    v = list(v)
    if len(v) < 3:
        return False
    d = v[1] - v[0]
    return d != 0 and all(v[i + 1] - v[i] == d for i in range(len(v) - 1))


def puntaje_antipopularidad(sp, boleto):
    """Puntaje de popularidad (mayor = más compartido por otros jugadores = peor). Penaliza: números <=31
    (cumpleaños, solo si V>31), <=12 (meses), el 7 "de la suerte", múltiplos de 5/10, progresiones aritméticas,
    rachas de consecutivos y baja dispersión."""
    sp = spec(sp)
    v = [int(x) for x in boleto]
    n = len(v)
    P = PESOS_POPULARIDAD
    s = 0.0
    if sp.tipo == "subset":
        v = sorted(v)
        if sp.V > 31:
            s += P["cumple"] * sum(x <= 31 for x in v) / n
        if sp.V > 12:
            s += P["mes"] * sum(x <= 12 for x in v) / n
        s += P["siete"] * (7 in v)
        s += P["multiplos"] * sum(x % 5 == 0 for x in v) / n
        s += P["progresion"] * _es_progresion(v)
        run = best = 1
        for a, b in zip(v, v[1:]):
            run = run + 1 if b == a + 1 else 1
            best = max(best, run)
        s += P["consecutivos"] * (best - 1) / max(1, n - 1)
        rango_max = sp.V - 1
        s += P["dispersion"] * (1 - (v[-1] - v[0]) / rango_max)
    else:
        s += P["siete"] * (7 in v)
        s += P["multiplos"] * sum(x % 5 == 0 for x in v) / n
        s += P["progresion"] * (_es_progresion(v) or _es_progresion(v[::-1]) or len(set(v)) == 1)
        dif = [abs(b - a) for a, b in zip(v, v[1:])]
        s += P["consecutivos"] * sum(d <= 1 for d in dif) / max(1, len(dif))
        s += P["dispersion"] * (1 - (max(v) - min(v)) / max(1, sp.V - 1))
        s += P["cumple"] * (v == v[::-1])            # capicúas: muy elegidos
    return float(s)


def generar_boletos_ev_optimizado(sp, n_boletos=5, seed=0, n_candidatos=5000):
    """
    Genera `n_boletos` volantes con MENOR puntaje de popularidad entre `n_candidatos` combinaciones uniformes
    (seed=None => semilla del SO con secrets). Todos tienen la misma probabilidad de ganar; solo reducen el
    reparto esperado del premio parimutuel. dilution_reduction_pct = 100*(1 - w(boleto)/E[w]) con
    w=exp(BETA*puntaje) sobre la población de candidatos (modelo supuesto, no calibrado).
    Devuelve lista de dicts: {boleto, pop_score, dilution_reduction_pct}.
    """
    sp = spec(sp)
    import secrets
    rng = np.random.default_rng(secrets.randbits(63) if seed is None else seed)
    vistos, cands = set(), []
    for _ in range(int(n_candidatos)):
        if sp.tipo == "subset":
            b = tuple(sorted(int(x) for x in rng.choice(np.arange(sp.vmin, sp.vmin + sp.V), sp.n, replace=False)))
        else:
            b = tuple(int(x) for x in rng.integers(sp.vmin, sp.vmin + sp.V, sp.n))
        if b in vistos:
            continue
        vistos.add(b)
        cands.append((puntaje_antipopularidad(sp, b), b))
    cands.sort(key=lambda t: t[0])
    w_medio = float(np.mean([math.exp(BETA_POPULARIDAD * c[0]) for c in cands]))
    out = []
    for sc, b in cands[:max(1, int(n_boletos))]:
        out.append({"boleto": b, "pop_score": round(sc, 4),
                    "dilution_reduction_pct": round(100 * (1 - math.exp(BETA_POPULARIDAD * sc) / w_medio), 2)})
    return out


def cargar_sorteos(sp, data_dir="Data", estricto=True, era_vigente=True):
    sp = spec(sp)
    ruta = os.path.join(data_dir, sp.archivo)
    if not os.path.exists(ruta):
        raise FileNotFoundError(f"No existe {ruta}. Ejecuta: python descargar_sorteos.py --solo {sp.clave}")
    df = pd.read_csv(ruta)
    previas = 0
    if era_vigente:
        df, previas = descartar_formato_previo(df, sp)
    d = normalizar_df(df, sp, estricto=estricto)
    if era_vigente:
        d, _ = recortar_era_vigente(d, sp)
    d.attrs["formato_previo_descartadas"] = previas
    return d


def simular_sorteos(sp, N, seed=0, inicio="2020-01-01"):
    """Sorteos justos sintéticos (para pruebas y calibración Monte Carlo). Fechas y sesiones consecutivas."""
    sp = spec(sp)
    rng = np.random.default_rng(seed)
    if sp.tipo == "subset":
        A = np.sort(np.array([rng.choice(sp.V, sp.n, replace=False) for _ in range(N)]) + sp.vmin, axis=1)
    else:
        A = rng.integers(0, sp.V, size=(N, sp.n)) + sp.vmin
    ns = len(sp.sesiones)
    ses = [sp.sesiones[i % ns] for i in range(N)]
    f0 = pd.Timestamp(inicio)
    fechas = [f0 + pd.Timedelta(days=int(i // ns) * (1 if ns > 1 else 3)) for i in range(N)]
    d = pd.DataFrame({"concurso": np.arange(1, N + 1), "fecha": fechas, "sesion": ses})
    for i in range(sp.n):
        d[f"n{i + 1}"] = A[:, i]
    return d


def sesion_codes(draws, sp):
    sp = spec(sp)
    m = {s: i for i, s in enumerate(sp.sesiones)}
    return draws["sesion"].map(m).fillna(0).astype(int).to_numpy()


if __name__ == "__main__":
    print(resumen_juegos().to_string(index=False))


# ----------------------------------------------------------------------------------------------
# Gana-Gato: mapeo de posiciones a cuadrantes del tablero 3x3
# ----------------------------------------------------------------------------------------------
# games_spec codifica Gana-Gato como 8 POSICIONES (n8) con un valor 1..5 cada una (V=5, vmin=1). La posición i
# (1..8) es la casilla i del tablero, recorrido por filas con el centro (comodín) omitido. Si la numeración oficial del
# tablero difiere, ajusta solo esta tabla: el resto del sistema la usa como única fuente.
CUADRANTES_GANAGATO = (
    "Cuadrante 1 (Superior-Izquierda)", "Cuadrante 2 (Superior-Centro)", "Cuadrante 3 (Superior-Derecha)",
    "Cuadrante 4 (Centro-Izquierda)", "Cuadrante 5 (Centro-Derecha)",
    "Cuadrante 6 (Inferior-Izquierda)", "Cuadrante 7 (Inferior-Centro)", "Cuadrante 8 (Inferior-Derecha)",
)
# casilla (1..8) -> (fila, columna) en la rejilla 3x3; el centro (1,1) es el comodín
POS_REJILLA_GANAGATO = ((0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2))


def formatear_cuadrantes_ganagato(combinacion):
    """
    Traduce una combinación de Gana-Gato (8 valores, uno por casilla) a su cuadrante espacial.
    Devuelve {'lineas': [...], 'texto': str, 'cuadricula': [[..3..]*3]} (centro = '★' comodín oficial).
    """
    c = [int(x) for x in combinacion]
    if len(c) != len(CUADRANTES_GANAGATO):
        raise ValueError(f"Gana-Gato requiere {len(CUADRANTES_GANAGATO)} valores, llegaron {len(c)}")
    lineas = [f"{CUADRANTES_GANAGATO[i]}: {v}" for i, v in enumerate(c)]
    cuad = [["", "", ""] for _ in range(3)]
    for i, v in enumerate(c):
        f, k = POS_REJILLA_GANAGATO[i]
        cuad[f][k] = str(v)
    cuad[1][1] = "★"
    return {"lineas": lineas, "texto": " | ".join(lineas), "cuadricula": cuad}


def cuadricula_ganagato_texto(combinacion):
    """Mini-cuadrícula 3x3 en texto monoespaciado (para st.code / CSV / logs)."""
    cu = formatear_cuadrantes_ganagato(combinacion)["cuadricula"]
    return "\n".join(" ".join(f"[{x}]" for x in fila) for fila in cu)


def cuadricula_ganagato_html(combinacion, aciertos=None):
    """Mini-cuadrícula 3x3 en HTML. `aciertos`: lista de 8 bool (verde si acertó la casilla) o None."""
    cu = formatear_cuadrantes_ganagato(combinacion)["cuadricula"]
    celdas = []
    for f in range(3):
        for k in range(3):
            v = cu[f][k]
            fondo = "#444" if v == "★" else "#eee"
            col = "#fff" if v == "★" else "#111"
            if aciertos is not None and v != "★":
                i = POS_REJILLA_GANAGATO.index((f, k))
                if aciertos[i]:
                    fondo, col = "#1b5e20", "#ffffff"
            celdas.append(f"<div style='width:34px;height:34px;line-height:34px;text-align:center;font-weight:700;"
                          f"background:{fondo};color:{col};border:1px solid #999'>{v}</div>")
    return ("<div style='display:grid;grid-template-columns:repeat(3,34px);gap:2px;width:112px'>"
            + "".join(celdas) + "</div>")
