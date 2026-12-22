#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
reporte_telegram.py - Resumen diario de corridas, avance de muestra y recordatorio GPU para Telegram.

Se ejecuta al final del ciclo diario (GitHub Actions o local) con `python lottery_master.py --reporte_telegram`.
Siempre guarda el reporte en `resultados/ciclo_sellado/reporte_telegram.txt` y lo envía por Telegram si están
definidas las variables de entorno `TELEGRAM_BOT_TOKEN` y `TELEGRAM_CHAT_ID` (si faltan, omite el envío sin fallar).
"""
from __future__ import annotations

import datetime
import glob
import html
import json
import os
import re
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

import audit_db as adb
import ciclo_sellado as cs
import descargar_sorteos as dl
import economia as eco
import games_spec as gs
import produccion as prod
import sellado_billete as sb

_MODOS_GPU = ("reentrenar", "profundo", "capa4", "forense_4_0", "auditoria")


def _ahora_mx(ahora=None, zona_utc=-6):
    if ahora is not None:
        return ahora
    tz = datetime.timezone(datetime.timedelta(hours=float(zona_utc)))
    return datetime.datetime.now(tz).replace(tzinfo=None)


def _cadencia_diaria(draws, dias_ventana=60):
    """Sorteos por día recientes a partir de la columna `fecha` (mínimo >0)."""
    if draws is None or not len(draws) or "fecha" not in draws:
        return None
    f = pd.to_datetime(draws["fecha"], errors="coerce").dropna().sort_values()
    if len(f) < 2:
        return None
    f_fin = f.iloc[-1]
    rec = f[f >= f_fin - pd.Timedelta(days=dias_ventana)]
    if len(rec) < 2:
        rec = f.tail(min(len(f), 30))
    span = max(1.0, (rec.iloc[-1] - rec.iloc[0]).total_seconds() / 86400.0)
    return max(0.05, (len(rec) - 1) / span)


def _fmt_plazo(faltan, tasa_dia):
    if faltan <= 0:
        return "meta alcanzada"
    if not tasa_dia or tasa_dia <= 0:
        return f"faltan {faltan}"
    dias = int(round(faltan / tasa_dia))
    if dias <= 90:
        return f"faltan {faltan} (~{dias} d)"
    if dias <= 540:
        return f"faltan {faltan} (~{dias / 30.4:.1f} m)"
    return f"faltan {faltan} (~{dias / 365.25:.1f} a)"


def _estado_logs(logs_dir):
    """Inspecciona `logs_ciclo/*.log` (si existe) -> pasos ejecutados y errores detectados."""
    if not logs_dir or not os.path.isdir(logs_dir):
        return {"presente": False, "pasos": [], "errores": []}
    pasos, errores = [], []
    for fn in sorted(os.listdir(logs_dir)):
        if not fn.endswith(".log") or fn.startswith("9_"):
            continue
        pasos.append(fn.removesuffix(".log"))
        ruta = os.path.join(logs_dir, fn)
        try:
            with open(ruta, encoding="utf-8", errors="replace") as fh:
                txt = fh.read()
        except OSError:
            continue
        if "[ERROR]" in txt or "Traceback (most recent call last)" in txt:
            errores.append(fn)
    return {"presente": True, "pasos": pasos, "errores": errores}


def _conteo_sellos_hoy(db, hoy_mx):
    """Sellos creados o evaluados en la fecha local MX (`YYYY-MM-DD`, aproximación vía UTC-6)."""
    hoy_d = hoy_mx.date()
    ini = (datetime.datetime.combine(hoy_d, datetime.time(0, 0)) + datetime.timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ")
    fin = (datetime.datetime.combine(hoy_d + datetime.timedelta(days=1), datetime.time(0, 0)) + datetime.timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = {"sellados_hoy": 0, "evaluados_hoy": 0, "juegos_sellados": set(), "billete_sellados": 0, "billete_evaluados": 0}
    if not os.path.exists(db):
        return out
    with adb.conectar(db) as con:
        r1 = con.execute("SELECT juego, COUNT(*) c FROM sellos WHERE ts_utc>=? AND ts_utc<? GROUP BY juego", (ini, fin)).fetchall()
        for r in r1:
            out["sellados_hoy"] += int(r["c"])
            out["juegos_sellados"].add(r["juego"])
        r2 = con.execute("SELECT COUNT(*) c FROM sellos WHERE ts_evaluado>=? AND ts_evaluado<?", (ini, fin)).fetchone()
        out["evaluados_hoy"] = int(r2["c"]) if r2 else 0
        try:
            b1 = con.execute("SELECT COUNT(*) c FROM sellos_billete WHERE ts_utc>=? AND ts_utc<?", (ini, fin)).fetchone()
            b2 = con.execute("SELECT COUNT(*) c FROM sellos_billete WHERE ts_evaluado>=? AND ts_evaluado<?", (ini, fin)).fetchone()
            out["billete_sellados"] = int(b1["c"]) if b1 else 0
            out["billete_evaluados"] = int(b2["c"]) if b2 else 0
        except Exception:
            pass
    return out


def estado_gpu(cfg, juegos, draws_por_juego=None, ahora=None):
    """Calcula cuándo fue la última corrida pesada/GPU y si ya toca correr modelos en la GPU local."""
    ahora = _ahora_mx(ahora, (cfg.get("ciclo_sellado") or {}).get("zona_utc", -6))
    tcfg = cfg.get("telegram") or {}
    cada_dias = int(tcfg.get("gpu_cada_dias", 14))
    umbral_sorteos = int(tcfg.get("gpu_sorteos_umbral", 100))
    db = cfg["db"]
    ts_lista = []
    if os.path.exists(db):
        with adb.conectar(db) as con:
            for r in con.execute("SELECT ts, modo FROM runs ORDER BY id DESC LIMIT 200").fetchall():
                m = str(r["modo"] or "").lower()
                if any(k in m for k in _MODOS_GPU):
                    ts_lista.append(r["ts"])
                    break
            for tbl in ("deep_audit_windows", "capa4_modelos", "forense_resultados"):
                try:
                    r = con.execute(f"SELECT MAX(ts) t FROM {tbl}").fetchone()
                    if r and r["t"]:
                        ts_lista.append(r["t"])
                except Exception:
                    pass
    sal = cfg.get("salida_dir", "resultados")
    for p in glob.glob(os.path.join(sal, "capa4", "*.csv")):
        ts_lista.append(datetime.datetime.fromtimestamp(os.path.getmtime(p)).isoformat(timespec="seconds"))

    ult_dt = None
    for s in ts_lista:
        try:
            dt = pd.to_datetime(s).to_pydatetime().replace(tzinfo=None)
            if ult_dt is None or dt > ult_dt:
                ult_dt = dt
        except Exception:
            pass

    df_plan = prod.plan(cfg, juegos, draws_por_juego=draws_por_juego)
    max_nuevos, juego_max = 0, "-"
    if len(df_plan) and df_plan["sorteos_nuevos"].notna().any():
        idx = df_plan["sorteos_nuevos"].astype(float).idxmax()
        max_nuevos = int(df_plan.loc[idx, "sorteos_nuevos"])
        juego_max = str(df_plan.loc[idx, "juego"])
    pendientes_prod = bool(prod.hay_algo_por_entrenar(df_plan))
    dias = (ahora.date() - ult_dt.date()).days if ult_dt is not None else None
    toca = (dias is None) or (dias >= cada_dias) or (max_nuevos >= umbral_sorteos) or pendientes_prod
    motivos = []
    if dias is None:
        motivos.append("sin registro previo")
    elif dias >= cada_dias:
        motivos.append(f"{dias} d desde última corrida (umbral {cada_dias} d)")
    if max_nuevos >= umbral_sorteos:
        motivos.append(f"{juego_max} +{max_nuevos} sorteos (umbral {umbral_sorteos})")
    if pendientes_prod:
        motivos.append("modelos de producción marcados TOCA/PENDIENTE")
    faltan_d = max(0, cada_dias - dias) if dias is not None else 0
    return {
        "ultima_gpu": ult_dt.strftime("%Y-%m-%d") if ult_dt else "nunca",
        "dias_desde_gpu": dias,
        "cada_dias": cada_dias,
        "faltan_dias": faltan_d,
        "max_sorteos_nuevos": max_nuevos,
        "juego_max_nuevos": juego_max,
        "umbral_sorteos": umbral_sorteos,
        "toca_gpu": toca,
        "motivo": "; ".join(motivos) if motivos else f"en {faltan_d} d o al llegar a +{umbral_sorteos} sorteos",
        "comando": "python lottery_master.py --reentrenar --ventana 300 --features_avanzadas --juegos Chispazo Tris",
        "comando_profundo": "python lottery_master.py --capa4 --profundo --juegos Chispazo Tris",
    }


def construir_reporte(cfg, juegos=None, logs_dir="logs_ciclo", ahora=None):
    """Construye el reporte diario en texto plano y HTML seguro para Telegram."""
    zona = (cfg.get("ciclo_sellado") or {}).get("zona_utc", -6)
    ahora = _ahora_mx(ahora, zona)
    juegos = juegos or list(cfg.get("juegos") or gs.GAMES)
    data_dir, db = cfg["data_dir"], cfg["db"]

    estados = [dl.estado_datos(j, data_dir, ahora=ahora) for j in juegos]
    draws_map = {}
    tasas = {}
    for e in estados:
        j = e["juego"]
        if e["estado"] in ("AL DÍA", "DESACTUALIZADO"):
            d = gs.cargar_sorteos(j, data_dir, estricto=False)
            draws_map[j] = d
            tasas[j] = _cadencia_diaria(d)

    logs = _estado_logs(logs_dir)
    hoy_s = _conteo_sellos_hoy(db, ahora)
    df_inf, meta = cs.tabla_informe(db, cfg, juegos)
    t_bil = sb.tabla(db, cfg)
    gpu = estado_gpu(cfg, juegos, draws_por_juego=draws_map, ahora=ahora)
    pozos_est = eco.estado_pozos_vigentes(data_dir, max_dias=7, ahora=ahora)

    al_dia = [e["juego"] for e in estados if e["estado"] == "AL DÍA"]
    atras = [f"{e['juego']} ({e['estado']})" for e in estados if e["estado"] != "AL DÍA"]

    lineas = [f"Lotería AI · Reporte {ahora.strftime('%Y-%m-%d %H:%M')} (UTC{zona:+d})"]
    lineas.append(f"Juegos ({len(al_dia)}/{len(estados)} AL DÍA): {', '.join(al_dia) if al_dia else 'ninguno'}")
    if atras:
        lineas.append(f"Atención datos: {', '.join(atras)}")
    if logs["presente"]:
        err_txt = f" | ERRORES en: {', '.join(logs['errores'])}" if logs["errores"] else " | 0 errores en logs"
        lineas.append(f"Pasos corridos: {len(logs['pasos'])}{err_txt}")
    lineas.append(
        f"Actividad hoy: +{hoy_s['sellados_hoy']} sellados, +{hoy_s['evaluados_hoy']} evaluados "
        f"(billete: +{hoy_s['billete_sellados']} sellados, +{hoy_s['billete_evaluados']} eval.)"
    )

    lineas.append("")
    lineas.append("Muestra sellada (meta: detectar +10% con 80% potencia):")
    if len(df_inf):
        mod = df_inf[df_inf["tipo"] == "modelo"]
        sig = mod[mod["q_BH"] < meta["alpha"]] if len(mod) else mod
        min_q = float(mod["q_BH"].min()) if len(mod) and mod["q_BH"].notna().any() else float("nan")
        ver = f"SEÑAL q_BH<{meta['alpha']} ({len(sig)})" if len(sig) else f"Sin ventaja sobre azar (q_BH mín={min_q:.3f})"
        lineas.append(f"Veredicto: {ver}")
        for j in juegos:
            sub = df_inf[df_inf["juego"] == gs.spec(j).clave]
            if not len(sub):
                lineas.append(f"- {j}: sin sellos evaluados aún")
                continue
            m_sub = sub[sub["tipo"] == "modelo"]
            c_sub = sub[sub["tipo"] == "control"]
            best = m_sub.sort_values("p_unilateral").iloc[0] if len(m_sub) else sub.iloc[0]
            ctrl = c_sub.iloc[0] if len(c_sub) else None
            n_act = int(best["n_sorteos"])
            n_obj = int(best["sorteos_para_detectar_+10%"])
            plazo = _fmt_plazo(max(0, n_obj - n_act), tasas.get(j))
            ctrl_txt = f" | ctrl {ctrl['razon_obs_esp']:.3f}x" if ctrl is not None else ""
            lineas.append(
                f"- {j}: n={n_act}/{n_obj} ({plazo}) | mejor {best['metodo']} "
                f"{best['razon_obs_esp']:.3f}x (p={best['p_unilateral']:.3f}, q={best['q_BH']:.3f}){ctrl_txt}"
            )
    else:
        lineas.append("Sin sellos evaluados todavía.")

    lineas.append("")
    lineas.append("Billetes (meta ~100 sorteos/juego):")
    for j in ("superior", "mayor", "zodiaco"):
        h = sb.cargar_historial(os.path.join(data_dir, "billete"), j)
        ult_s = f"{int(h['sorteo'].max())} ({h['fecha'].iloc[-1]})" if len(h) else "sin datos"
        sub = t_bil[t_bil["juego"] == j] if len(t_bil) else pd.DataFrame()
        if len(sub):
            n_b = int(sub["sorteos"].max())
            m_b = sub[~sub["control"]]
            min_p = float(m_b["p"].min()) if len(m_b) else 1.0
            min_q = float(m_b["q_BH"].min()) if len(m_b) and m_b["q_BH"].notna().any() else 1.0
            lineas.append(f"- {j}: n={n_b}/100 (faltan {max(0, 100 - n_b)}) | ult={ult_s} | p_min={min_p:.3f}, q_min={min_q:.3f}")
        else:
            lineas.append(f"- {j}: n=0/100 | ult={ult_s}")

    lineas.append("")
    estado_txt = "TOCA CORRER GPU" if gpu["toca_gpu"] else f"EN ESPERA ({gpu['motivo']})"
    lineas.append(f"Recordatorio GPU: {estado_txt}")
    lineas.append(
        f"- Última corrida GPU/pesada: {gpu['ultima_gpu']} | máx nuevos prod: +{gpu['max_sorteos_nuevos']} ({gpu['juego_max_nuevos']})"
    )
    if gpu["toca_gpu"]:
        lineas.append(f"- Motivo: {gpu['motivo']}")
    lineas.append(f"- Backtest/entreno corto: {gpu['comando']}")
    lineas.append(f"- Profundo/Capa4: {gpu['comando_profundo']}")

    venc = [p for p in pozos_est if p["vencido"]]
    if venc:
        det = ", ".join(f"{p['juego']} ({p['fecha']}, {p['dias']} d)" for p in venc)
        lineas.append("")
        lineas.append(f"Economía (Capa 5): actualizar Data/pozos_vigentes.json -> vencidos: {det}")

    texto = "\n".join(lineas)
    html_lines = []
    for ln in lineas:
        esc = html.escape(ln)
        if ln.startswith("Lotería AI"):
            html_lines.append(f"<b>{esc}</b>")
        elif ln.startswith(("Muestra sellada", "Billetes", "Recordatorio GPU")):
            html_lines.append(f"<b>{esc}</b>")
        elif ln.startswith(("- Backtest/entreno corto:", "- Profundo/Capa4:")):
            pref, cmd = ln.split(": ", 1)
            html_lines.append(f"{html.escape(pref)}: <code>{html.escape(cmd)}</code>")
        else:
            html_lines.append(esc)
    return {
        "texto": texto,
        "html": "\n".join(html_lines),
        "meta": {"fecha_mx": ahora.strftime("%Y-%m-%d"), "gpu": gpu, "errores_logs": logs["errores"], "pozos_vencidos": venc},
    }


def _partir_mensaje(txt, max_len=4000):
    partes, actual = [], []
    tam = 0
    for linea in txt.splitlines():
        add = len(linea) + (1 if actual else 0)
        if actual and tam + add > max_len:
            partes.append("\n".join(actual))
            actual, tam = [linea], len(linea)
        else:
            actual.append(linea)
            tam += add
    if actual:
        partes.append("\n".join(actual))
    return partes or [""]


def enviar_telegram(html_text, token=None, chat_id=None, timeout=20, post_fn=None):
    """Envía `html_text` vía Bot API de Telegram. Si faltan credenciales, no falla y devuelve `enviado=False`."""
    tcfg_tok = token or os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    tcfg_cid = chat_id or os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not tcfg_tok or not tcfg_cid:
        return {"enviado": False, "motivo": "faltan TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID", "mensajes": 0}
    chunks = _partir_mensaje(html_text, 4000)
    url = f"https://api.telegram.org/bot{tcfg_tok}/sendMessage"
    for chunk in chunks:
        payload = json.dumps({"chat_id": tcfg_cid, "text": chunk, "parse_mode": "HTML", "disable_web_page_preview": True}).encode("utf-8")
        if post_fn is not None:
            post_fn(url, payload)
        else:
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8", errors="replace"))
                if not body.get("ok"):
                    raise RuntimeError(f"Telegram API error: {body}")
    return {"enviado": True, "motivo": "ok", "mensajes": len(chunks)}


def ejecutar_reporte(cfg, juegos=None, logs_dir="logs_ciclo", salida_dir=None, enviar=True, ahora=None):
    """Genera el reporte, lo guarda en `salida_dir/reporte_telegram.txt` y lo envía si hay credenciales."""
    rep = construir_reporte(cfg, juegos=juegos, logs_dir=logs_dir, ahora=ahora)
    if salida_dir:
        os.makedirs(salida_dir, exist_ok=True)
        with open(os.path.join(salida_dir, "reporte_telegram.txt"), "w", encoding="utf-8") as f:
            f.write(rep["texto"] + "\n")
    tcfg = cfg.get("telegram") or {}
    if enviar and tcfg.get("activar", True):
        env = enviar_telegram(rep["html"], token=tcfg.get("bot_token"), chat_id=tcfg.get("chat_id"))
    else:
        env = {"enviado": False, "motivo": "envío desactivado", "mensajes": 0}
    return {**rep, "envio": env}
