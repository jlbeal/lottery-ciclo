#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
listas_premios.py - Descarga y lectura de las "listas oficiales de premios" (PDF) de los sorteos tradicionales de Lotería Nacional.

  python listas_premios.py bajar   superior --desde 2491 --hasta 2910 --carpeta loteria_pdfs/superior
  python listas_premios.py leer    superior --carpeta loteria_pdfs/superior          (crea superior_principales.csv y superior_medios.csv)
  python listas_premios.py probar  mayor                                              (¿existe el patrón de URL? prueba 5 números)
  python listas_premios.py explorar archivo.pdf                                       (describe el diseño de un PDF desconocido)

Requiere:  pip install pdfplumber    (solo para leer; descargar usa la librería estándar)

ESTADO DE VERIFICACIÓN (no se ocultan los supuestos):
  * SUPERIOR  - URL y diseño VERIFICADOS con PDFs reales de 2016 a 2026 (sorteos 2491-2904).
  * MAYOR  - URL y diseño VERIFICADOS con 6 PDFs de 2016 a 2026 (sorteos 3602-4036): 3 premios principales por tamaño de letra
    (~30, ~27, ~25) + 6 aproximaciones ±1; se lee primero, segundo y tercero. Números 00000-59999 (el 00000 se imprime "60000").
  * ZODIACO - URL y diseño VERIFICADOS con 6 PDFs de 2016 a 2026 (sorteos 1319-1768): número de 4 cifras + signo (12). Por PDF: 1
    premio principal (letra ~30) y 6 secundarios (~28). El signo se obtiene por geometría: la lista corre por columnas y cada
    signo empieza donde aparece su etiqueta (letra chica); se valida con las aproximaciones ±1 y con que el orden de los signos
    sea el del zodiaco. La asignación se contrastó con un resumen independiente de zodiaco1767 (Acuario 6518, Géminis 3202,
    Capricornio 1345).
Diseño verificado del Superior (cada PDF es 1 página con capa de texto):
  primer premio = número de 5 cifras en la letra más grande (~30); segundo = siguiente tamaño (~29); aproximaciones ±1 (~20) se
  usan para verificar; ~95 premios de letra mediana (~7). Los números van de 00000 a 59999 (el 00000 se imprime "60000").
Un PDF que no empieza con %PDF- (p. ej. la página "Error | Lotería Nacional" que devuelve el servidor) se marca como inexistente.
"""
from __future__ import annotations

import argparse
import collections
import csv
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = "https://www.loterianacional.gob.mx/documentos/listapremios/{j}/{j}{n}.pdf"
JUEGOS = {
    # verificado = el DISEÑO del PDF ya se vio y hay lector; url_confirmada = el patrón de URL abrió PDFs reales
    "superior": dict(url=BASE.format(j="superior", n="{n}"), verificado=True, url_confirmada=True, desde=2491,
                     probar=[2904, 2800, 2700, 2600, 2500]),
    "mayor": dict(url=BASE.format(j="mayor", n="{n}"), verificado=True, url_confirmada=True, desde=3602,   # mayor4035 = 10-nov-2026
                  probar=[4035, 3900, 3700, 3600, 3500]),
    "zodiaco": dict(url=BASE.format(j="zodiaco", n="{n}"), verificado=True, url_confirmada=True, desde=1319,   # zodiaco1767 = 8-nov-2026
                    probar=[1767, 1700, 1600, 1400, 1250]),
}
UA = "Mozilla/5.0 (compatible; auditoria-loteria/1.0; uso academico)"
MOD_SUPERIOR = 60000
MESES = {"ENERO": 1, "FEBRERO": 2, "MARZO": 3, "ABRIL": 4, "MAYO": 5, "JUNIO": 6, "JULIO": 7, "AGOSTO": 8, "SEPTIEMBRE": 9,
         "SETIEMBRE": 9, "OCTUBRE": 10, "NOVIEMBRE": 11, "DICIEMBRE": 12}


# ----------------------------------------------------------------------------------------------
# Descarga
# ----------------------------------------------------------------------------------------------
def es_pdf(ruta):
    try:
        with open(ruta, "rb") as f:
            return f.read(5) == b"%PDF-"
    except OSError:
        return False


def _bajar_uno(url, destino, timeout=40):
    """True si bajó un PDF real; False si no existe (404, página de error, etc.). Lanza solo por fallas de red."""
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            datos = r.read()
    except urllib.error.HTTPError:
        return False
    if not datos.startswith(b"%PDF-") or len(datos) < 20000:
        return False
    tmp = str(destino) + ".part"
    with open(tmp, "wb") as f:
        f.write(datos)
    os.replace(tmp, destino)
    return True


def bajar(juego, desde, hasta, carpeta, pausa=0.7, url=None, reintentos=2):
    cfg = JUEGOS[juego]
    plantilla = url or cfg["url"]
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    faltan, nuevos, ya = [], 0, 0
    seguidos_fallidos = 0
    for n in range(int(desde), int(hasta) + 1):
        destino = carpeta / f"{juego}{n}.pdf"
        if destino.exists():
            if es_pdf(destino):
                ya += 1
                continue
            destino.unlink()                                   # un HTML de error guardado como .pdf en una descarga anterior
        ok = False
        for i in range(reintentos + 1):
            try:
                ok = _bajar_uno(plantilla.format(n=n), destino)
                break
            except (urllib.error.URLError, TimeoutError, OSError):
                time.sleep(2 + 2 * i)
        if ok:
            nuevos += 1
            seguidos_fallidos = 0
        else:
            faltan.append(n)
            seguidos_fallidos += 1
            if not cfg["url_confirmada"] and seguidos_fallidos >= 8 and nuevos == 0 and ya == 0:
                print(f"[AVISO] 8 números seguidos sin PDF y ninguno bajado: el patrón de URL de '{juego}' probablemente no es "
                      f"el supuesto. Pásame la URL real de un PDF de la lista de premios (o usa --url con {{n}}).", file=sys.stderr)
                break
        time.sleep(pausa)
    with open(carpeta / "faltantes.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(str(n) for n in faltan) + ("\n" if faltan else ""))
    print(f"{juego}: nuevos={nuevos} ya_estaban={ya} sin_PDF={len(faltan)} (lista en faltantes.txt)")
    if faltan:
        print("   sin PDF:", faltan[:30], "..." if len(faltan) > 30 else "")
    return dict(nuevos=nuevos, ya=ya, faltan=faltan)


def probar(juego, numeros=None, url=None):
    cfg = JUEGOS[juego]
    plantilla = url or cfg["url"]
    res = {}
    for n in (numeros or cfg["probar"]):
        tmp = Path(os.environ.get("TEMP", "/tmp")) / f"_probe_{juego}{n}.pdf"
        try:
            res[n] = _bajar_uno(plantilla.format(n=n), tmp)
        except Exception as e:                                # noqa: BLE001 - se informa tal cual
            res[n] = f"error de red: {e}"
        if tmp.exists():
            tmp.unlink()
        time.sleep(0.7)
    for n, v in res.items():
        print(f"  {juego}{n}: {'PDF existe' if v is True else ('no existe' if v is False else v)}")
    return res


# ----------------------------------------------------------------------------------------------
# Lectura
# ----------------------------------------------------------------------------------------------
def _pdfplumber():
    try:
        import pdfplumber
        return pdfplumber
    except ImportError:
        sys.exit("Falta pdfplumber. Instala con: pip install pdfplumber")


def _palabras(pdf_path):
    pp = _pdfplumber()
    with pp.open(str(pdf_path)) as pdf:
        page = pdf.pages[0]
        texto = re.sub(r"\s+", " ", page.extract_text() or "")
        words = page.extract_words(extra_attrs=["size"])
    return texto, words


def explorar(pdf_path):
    """Describe el diseño de un PDF (para definir un lector nuevo): encabezado, números de 5 cifras por tamaño de letra."""
    if not es_pdf(pdf_path):
        print("no es un PDF (empieza distinto de %PDF-)")
        return
    texto, words = _palabras(pdf_path)
    print("INICIO:", texto[:200])
    m = re.search(r"CELEBRADO.{0,140}", texto)
    print("PIE:", m.group(0) if m else "(no se encontró 'CELEBRADO')")
    por = collections.defaultdict(list)
    for w in words:
        if re.fullmatch(r"\d{5}", w["text"]):
            por[round(w["size"])].append(w["text"])
    print("números de 5 cifras por tamaño de letra (tamaño: cuántos, primeros):")
    for k, v in sorted(por.items(), reverse=True):
        print(f"  {k:>3}: {len(v):>5}  {v[:8]}")
    grandes = [(round(w["size"]), w["text"]) for w in words if w["size"] >= 12 and not re.fullmatch(r"[\W_]+", w["text"])]
    print("palabras en letra grande (>=12):", grandes[:60])


RE_ENC = re.compile(r"SORTEO (?:SUPERIOR|MAYOR|ZODIACO)(?: ESPECIAL)? (\d+) CELEBRADO (?:A PARTIR DE |A )?LAS (\d{1,2}:\d{2}) HRS\.? "
                    r"EL \w+ (\d{1,2}) DE (\w+)(?: DE)? (\d{4})")


def _norm60(n):
    return "00000" if n == "60000" else n


def _fecha(m):
    mes = MESES.get(m.group(4).upper())
    return f"{int(m.group(5)):04d}-{mes:02d}-{int(m.group(3)):02d}" if mes else None


def _leer_billete(pdf_path, n_principales):
    """Superior (2 principales) o Mayor (3): números de 5 cifras en letra grande, del más grande al más chico.
    Verificación: cada principal debe tener sus aproximaciones ±1 (mod 60000, "60000" = 00000) y los tamaños deben ser
    estrictamente decrecientes. Devuelve (fila, medios)."""
    if not es_pdf(pdf_path):
        raise ValueError("no_es_pdf (el servidor devolvió una página de error; el PDF no existe o no se bajó)")
    texto, words = _palabras(pdf_path)
    m = RE_ENC.search(texto)
    sorteo = int(m.group(1)) if m else None
    fecha = _fecha(m) if m else None
    cinco = [(round(w["size"]), w["text"]) for w in words if re.fullmatch(r"\d{5}", w["text"])]
    grandes = sorted([(s, t) for s, t in cinco if s >= 24], reverse=True)
    aprox = {t for s, t in cinco if 15 <= s < 24}
    aprox |= {_norm60(a) for a in aprox}
    medios = [t for s, t in cinco if s == 7]
    nota, nums = [], []
    if len(grandes) == n_principales and all(grandes[i][0] > grandes[i + 1][0] for i in range(n_principales - 1)):
        nums = [_norm60(t) for _, t in grandes]
    else:
        nota.append(f"principales_inesperados={grandes}")
    esperadas = set()
    for n in nums:
        v = int(n)
        esperadas |= {f"{(v - 1) % MOD_SUPERIOR:05d}", f"{(v + 1) % MOD_SUPERIOR:05d}"}
    if not (nums and esperadas <= aprox):
        nota.append("aproximaciones_no_coinciden")
    if sorteo is None or fecha is None:
        nota.append("encabezado_no_leido")
    fila = dict(sorteo=sorteo, fecha=fecha, n_medios=len(medios), ok=not nota, nota="; ".join(nota))
    for k, nombre in enumerate(("primero", "segundo", "tercero")[:n_principales]):
        fila[nombre] = nums[k] if nums else None
    return fila, medios


def leer_superior(pdf_path):
    """Un PDF del Superior -> (fila principal, lista de premios medianos). Lanza ValueError si no es un PDF."""
    return _leer_billete(pdf_path, 2)


def leer_mayor(pdf_path):
    """Un PDF del Mayor -> (fila con primero/segundo/tercero, premios medianos)."""
    return _leer_billete(pdf_path, 3)


SIGNOS = ["ARIES", "TAURO", "GEMINIS", "CANCER", "LEO", "VIRGO", "LIBRA", "ESCORPION", "SAGITARIO", "CAPRICORNIO", "ACUARIO", "PISCIS"]
_X0, _PASO = 15.0, 45.15            # columnas de la lista del Zodiaco (15 columnas, mismo paso en 2016-2026)


def _col(x):
    return int(round((x - _X0) / _PASO))


_DESV_ETIQ = 13.0      # las etiquetas de signo quedan ~13 pt a la derecha del inicio de la columna de números


def _fase(words):
    """Fase (x0 mod paso) de la rejilla de columnas de ESTE PDF: media circular de las x0 de los números chicos de la lista.
    La mayoría de los PDFs tiene fase ~1; algunos (p. ej. zodiaco1471/1705/1709/1732/1738) están desplazados ~29 pt."""
    import math
    xs = [w["x0"] for w in words if re.fullmatch(r"\d{4}", w["text"]) and w["size"] < 12]
    if len(xs) < 20:
        return None
    a = [2 * math.pi * (x % _PASO) / _PASO for x in xs]
    return (math.atan2(sum(map(math.sin, a)), sum(map(math.cos, a))) * _PASO / (2 * math.pi)) % _PASO


def leer_zodiaco(pdf_path):
    """Un PDF del Zodiaco -> (fila de control, lista de premios principales).
    Principales: 1 de letra ~30 (tipo 'principal') y 6 de letra ~28 (tipo 'secundario'), números de 4 cifras con su signo.
    El signo = el de la última etiqueta de signo (letra chica, dentro de la lista) que precede al premio en el orden de lectura
    (columna por columna, de arriba a abajo)."""
    if not es_pdf(pdf_path):
        raise ValueError("no_es_pdf (el servidor devolvió una página de error; el PDF no existe o no se bajó)")
    texto, words = _palabras(pdf_path)
    m = RE_ENC.search(texto)
    sorteo = int(m.group(1)) if m else None
    fecha = _fecha(m) if m else None
    cuatro = [w for w in words if re.fullmatch(r"\d{4}", w["text"])]
    top = [w for w in cuatro if w["size"] >= 29]
    sec = [w for w in cuatro if 25 <= w["size"] < 29]
    aprox = {w["text"] for w in cuatro if 19 <= w["size"] < 25}
    fase = _fase(words)
    if fase is None:                                                   # sin rejilla medible: se usa la constante histórica
        col_num = col_et = _col
    else:
        col_num = lambda x: int(round((x - fase) / _PASO))
        col_et = lambda x: int(round((x - fase - _DESV_ETIQ) / _PASO))
    etiquetas = sorted((col_et(w["x0"]), w["top"], w["text"]) for w in words
                       if w["text"] in SIGNOS and w["size"] <= 7.5 and 130 < w["top"] < 1050)
    nota = []
    if len(top) != 1 or len(sec) != 6:
        nota.append(f"principales_inesperados=top{len(top)}_sec{len(sec)}")
    if top:
        v = int(top[0]["text"])
        if {f"{(v - 1) % 10000:04d}", f"{(v + 1) % 10000:04d}"} - aprox:
            nota.append("aproximaciones_no_coinciden")
    idx = [SIGNOS.index(e[2]) for e in etiquetas]
    if any(b < a for a, b in zip(idx, idx[1:])) or len(set(idx)) != 12:
        nota.append("orden_de_signos_inesperado")
    filas = []
    for tipo, lista in (("principal", top), ("secundario", sec)):
        for w in sorted(lista, key=lambda w: (col_num(w["x0"]), w["top"])):
            prev = [e for e in etiquetas if (e[0], e[1]) <= (col_num(w["x0"]), w["top"])]
            filas.append(dict(tipo=tipo, numero=w["text"], signo=prev[-1][2] if prev else None))
    if any(f["signo"] is None for f in filas):
        nota.append("signo_no_asignado")
    if sorteo is None or fecha is None:
        nota.append("encabezado_no_leido")
    variante = "especial" if re.search(r"SORTEO ZODIACO ESPECIAL", texto) else "regular"   # p. ej. 1500 y 1700 son Zodiaco Especial
    fila = dict(sorteo=sorteo, fecha=fecha, variante=variante, n_premios=len(filas), ok=not nota, nota="; ".join(nota))
    return fila, filas


def leer_carpeta(juego, carpeta, salida=None):
    """Lee todos los PDFs de la carpeta y escribe <juego>_principales.csv (+ _medios.csv en Superior/Mayor)."""
    if juego not in JUEGOS or not JUEGOS[juego]["verificado"]:
        sys.exit(f"No hay lector verificado para '{juego}': su diseño de PDF no se ha visto. Baja 1-2 PDFs y corre\n"
                 f"   python listas_premios.py explorar <archivo.pdf>\ny pásame esa salida para definir el LAYOUT (no se inventa).")
    carpeta = Path(carpeta)
    salida = Path(salida) if salida else carpeta
    salida.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(carpeta.glob(f"{juego}*.pdf"), key=lambda p: int(re.sub(r"\D", "", p.stem) or 0))
    lector = {"superior": leer_superior, "mayor": leer_mayor, "zodiaco": leer_zodiaco}[juego]
    filas, extra = [], []
    for p in pdfs:
        try:
            fila, ex = lector(p)
        except Exception as e:                                # noqa: BLE001
            fila = dict(sorteo=None, fecha=None, variante=None, ok=False, nota=f"error_lectura={e}")
            ex = []
        fila["archivo"] = p.name
        filas.append(fila)
        if fila["ok"]:
            if juego == "zodiaco":
                extra += [dict(sorteo=fila["sorteo"], fecha=fila["fecha"], variante=fila["variante"], **x) for x in ex]
            else:
                extra += [dict(sorteo=fila["sorteo"], fecha=fila["fecha"], numero=n) for n in ex]
    if juego == "zodiaco":
        # largo: una fila por premio principal/secundario; el control por sorteo va aparte
        with open(salida / "zodiaco_principales.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["sorteo", "fecha", "variante", "tipo", "numero", "signo"])
            w.writeheader()
            w.writerows(extra)
        campos = ["archivo", "sorteo", "fecha", "variante", "n_premios", "ok", "nota"]
        with open(salida / "zodiaco_control.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=campos)
            w.writeheader()
            w.writerows(filas)
    else:
        premios = ["primero", "segundo"] + (["tercero"] if juego == "mayor" else [])
        campos = ["archivo", "sorteo", "fecha"] + premios + ["n_medios", "ok", "nota"]
        with open(salida / f"{juego}_principales.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=campos)
            w.writeheader()
            w.writerows(filas)
        with open(salida / f"{juego}_medios.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["sorteo", "fecha", "numero"])
            w.writeheader()
            w.writerows(extra)
    buenos = sum(1 for r in filas if r["ok"])
    print(f"PDFs: {len(filas)} | leídos ok: {buenos} | con problema: {len(filas) - buenos}")
    for r in filas:
        if not r["ok"]:
            print("  revisar:", r["archivo"], r["nota"])
    return filas


def main():
    ap = argparse.ArgumentParser(description="Descarga y lectura de listas oficiales de premios de Lotería Nacional")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bajar")
    b.add_argument("juego", choices=list(JUEGOS))
    b.add_argument("--desde", type=int)
    b.add_argument("--hasta", type=int, required=True)
    b.add_argument("--carpeta")
    b.add_argument("--pausa", type=float, default=0.7)
    b.add_argument("--url", help="plantilla con {n}, si el patrón supuesto no funciona")
    p = sub.add_parser("probar")
    p.add_argument("juego", choices=list(JUEGOS))
    p.add_argument("--url")
    p.add_argument("--numeros", type=int, nargs="*")
    r = sub.add_parser("leer")
    r.add_argument("juego", choices=list(JUEGOS))
    r.add_argument("--carpeta", required=True)
    r.add_argument("--salida")
    x = sub.add_parser("explorar")
    x.add_argument("pdf")
    a = ap.parse_args()
    if a.cmd == "bajar":
        desde = a.desde or JUEGOS[a.juego]["desde"]
        if desde is None:
            sys.exit(f"Para '{a.juego}' indica --desde (aún no se conoce cuál es el PDF más viejo; usa 'probar' con --numeros).")
        bajar(a.juego, desde, a.hasta, a.carpeta or f"loteria_pdfs/{a.juego}", a.pausa, a.url)
    elif a.cmd == "probar":
        probar(a.juego, a.numeros, a.url)
    elif a.cmd == "leer":
        leer_carpeta(a.juego, a.carpeta, a.salida)
    else:
        explorar(a.pdf)


if __name__ == "__main__":
    main()
