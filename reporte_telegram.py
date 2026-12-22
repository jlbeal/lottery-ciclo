#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
reporte_telegram.py - Resumen diario visual de corridas, avance de muestra y recordatorio GPU para Telegram.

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
import urllib.request

import pandas as pd

import audit_db as adb
import ciclo_sellado as cs
import descargar_sorteos as dl
import economia as eco
import games_spec as gs
import produccion as prod
import sellado_billete as sb

_MODOS_GPU = ("reentrenar", "profundo", "capa4", "forense_4_0", "auditoria")
_ALIAS_METODO = {
    "Shrink_Frec#s0": "Shrink",
    "Frec_EWM#s0": "FrecEWM",
    "Markov#s0": "Markov",
    "Ridge#s0": "Ridge",
    "Hawkes_Point#s0": "Hawkes",
}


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
        return "lista"
    if not tasa_dia or tasa_dia <= 0:
        return f"-{faltan}"
    dias = int(round(faltan / tasa_dia))
    if dias <= 90:
        return f"~{dias}d"
    if dias <= 540:
        return f"~{dias / 30.4:.1f}m"
    return f"~{dias / 365.25:.1f}a"


def _barra(n, meta, ancho=8):
    frac = max(0.0, min(1.0, n / max(1, meta)))
    llenos = int(round(frac * ancho))
    return ("█" * llenos) + ("░" * (ancho - llenos)), int(round(frac * 100))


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


def estado_gpu(cfg, juegos, draws_por_juego=None, ahora=None, tasas=None):
    """Calcula cuándo fue la última corrida pesada/GPU, el countdown por juego y por tamaño de ventana."""
    ahora = _ahora_mx(ahora, (cfg.get("ciclo_sellado") or {}).get("zona_utc", -6))
    tcfg = cfg.get("telegram") or {}
    cal = tcfg.get("gpu_calendario") or {}
    cada_dias = int(tcfg.get("gpu_cada_dias", 14))
    umbral_sorteos = int(tcfg.get("gpu_sorteos_umbral", 100))
    larga_cada = int(cal.get("larga_cada_dias", 90))
    v_corta = int(cal.get("corta_ventana", 300))
    v_med = int(cal.get("mediana_ventana", 800))
    v_larga = int(cal.get("larga_ventana", 1500))
    umb_map = dict(cal.get("umbral_por_juego") or {})
    db = cfg["db"]
    ts_lista = []
    ts_por_vent = {}
    if os.path.exists(db):
        with adb.conectar(db) as con:
            for r in con.execute("SELECT ts, modo, params_json FROM runs ORDER BY id DESC LIMIT 300").fetchall():
                m = str(r["modo"] or "").lower()
                if any(k in m for k in _MODOS_GPU):
                    ts_lista.append(r["ts"])
                    v_run = None
                    try:
                        pj = json.loads(r["params_json"] or "{}")
                        v_run = int((pj.get("modelos") or {}).get("ventana"))
                    except Exception:
                        v_run = None
                    if v_run is not None and v_run not in ts_por_vent:
                        ts_por_vent[v_run] = r["ts"]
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

    def _parse_dt(s):
        try:
            return pd.to_datetime(s).to_pydatetime().replace(tzinfo=None)
        except Exception:
            return None

    ult_dt = max((dt for dt in (_parse_dt(s) for s in ts_lista) if dt is not None), default=None)
    ult_larga_dt = _parse_dt(ts_por_vent.get(v_larga)) if v_larga in ts_por_vent else ult_dt
    dias_larga = (ahora.date() - ult_larga_dt.date()).days if ult_larga_dt is not None else None
    faltan_larga = max(0, larga_cada - dias_larga) if dias_larga is not None else 0

    df_plan = prod.plan(cfg, juegos, draws_por_juego=draws_por_juego)
    nuevos_por_juego = {}
    if len(df_plan) and df_plan["sorteos_nuevos"].notna().any():
        for j_nom, grp in df_plan.groupby("juego"):
            vals = grp["sorteos_nuevos"].dropna().astype(float)
            if len(vals):
                nuevos_por_juego[str(j_nom)] = int(vals.max())

    max_nuevos, juego_max = (0, "-")
    if nuevos_por_juego:
        juego_max = max(nuevos_por_juego, key=nuevos_por_juego.get)
        max_nuevos = nuevos_por_juego[juego_max]

    por_juego = []
    for j in juegos:
        clave = gs.spec(j).clave
        nv = nuevos_por_juego.get(clave, 0)
        umb = int(umb_map.get(clave, umbral_sorteos))
        falt = max(0, umb - nv)
        tasa = (tasas or {}).get(j) or (tasas or {}).get(clave)
        dias_f = int(round(falt / tasa)) if (falt > 0 and tasa and tasa > 0) else (0 if falt == 0 else None)
        por_juego.append({"juego": clave, "nuevos": nv, "umbral": umb, "faltan": falt, "dias_faltan": dias_f,
                          "toca": nv >= umb})
    por_juego.sort(key=lambda x: (0 if x["toca"] else 1, x["dias_faltan"] if x["dias_faltan"] is not None else 9999, x["faltan"]))
    juegos_toca = [x["juego"] for x in por_juego if x["toca"]]

    pendientes_prod = bool(prod.hay_algo_por_entrenar(df_plan))
    dias = (ahora.date() - ult_dt.date()).days if ult_dt is not None else None
    toca = (dias is None) or (dias >= cada_dias) or (max_nuevos >= umbral_sorteos) or bool(juegos_toca) or pendientes_prod
    motivos = []
    if dias is None:
        motivos.append("sin corrida GPU previa")
    elif dias >= cada_dias:
        motivos.append(f"{dias}d sin GPU (cada {cada_dias}d)")
    if juegos_toca:
        motivos.append(f"umbral alcanzado: {', '.join(juegos_toca)}")
    elif max_nuevos >= umbral_sorteos:
        motivos.append(f"{juego_max} +{max_nuevos} (umbral {umbral_sorteos})")
    if pendientes_prod:
        motivos.append("producción TOCA")
    faltan_d = max(0, cada_dias - dias) if dias is not None else 0
    cmd_corta = f"python lottery_master.py --reentrenar --ventana {v_corta} --features_avanzadas" + (f" --juegos {' '.join(juegos_toca)}" if juegos_toca else "")
    cmd_med = f"python lottery_master.py --reentrenar --ventana {v_med} --features_avanzadas"
    cmd_larga = f"python lottery_master.py --reentrenar --ventana {v_larga} --features_avanzadas"
    return {
        "ultima_gpu": ult_dt.strftime("%Y-%m-%d") if ult_dt else "nunca",
        "ultima_larga": ult_larga_dt.strftime("%Y-%m-%d") if ult_larga_dt else "nunca",
        "dias_desde_gpu": dias,
        "cada_dias": cada_dias,
        "faltan_dias": faltan_d,
        "larga_cada_dias": larga_cada,
        "faltan_larga_dias": faltan_larga,
        "max_sorteos_nuevos": max_nuevos,
        "juego_max_nuevos": juego_max,
        "umbral_sorteos": umbral_sorteos,
        "toca_gpu": toca,
        "motivo": " · ".join(motivos) if motivos else f"en {faltan_d}d o +{umbral_sorteos} sorteos",
        "por_juego": por_juego,
        "juegos_toca": juegos_toca,
        "comando": cmd_corta,
        "comando_mediana": cmd_med,
        "comando_larga": cmd_larga,
        "comando_profundo": "python lottery_master.py --capa4 --profundo",
    }


def _bloque_muestra(df_inf, meta, juegos, tasas):
    """Ordena los 7 juegos por % de avance y construye líneas compactas (texto, html)."""
    if not len(df_inf):
        return (["Sin sellos evaluados todavía."], ["<i>Sin sellos evaluados todavía.</i>"])
    mod = df_inf[df_inf["tipo"] == "modelo"]
    sig = mod[mod["q_BH"] < meta["alpha"]] if len(mod) else mod
    min_q = float(mod["q_BH"].min()) if len(mod) and mod["q_BH"].notna().any() else float("nan")
    if len(sig):
        ver_t = f"SEÑAL q_BH<{meta['alpha']} ({len(sig)})"
        ver_h = f"🟢 Veredicto: <b>SEÑAL q_BH&lt;{meta['alpha']} ({len(sig)})</b>"
    else:
        ver_t = f"Sin ventaja sobre azar (q mín {min_q:.3f})"
        ver_h = f"🛡️ Veredicto: <b>Sin ventaja sobre azar</b> (q mín <code>{min_q:.3f}</code>)"

    filas = []
    for j in juegos:
        clave = gs.spec(j).clave
        sub = df_inf[df_inf["juego"] == clave]
        if not len(sub):
            filas.append((-1.0, j, None, None, None))
            continue
        m_sub = sub[sub["tipo"] == "modelo"]
        c_sub = sub[sub["tipo"] == "control"]
        best = m_sub.sort_values("p_unilateral").iloc[0] if len(m_sub) else sub.iloc[0]
        ctrl = c_sub.iloc[0] if len(c_sub) else None
        pct = float(best["n_sorteos"]) / max(1.0, float(best["sorteos_para_detectar_+10%"]))
        filas.append((pct, clave, best, ctrl, tasas.get(j)))
    filas.sort(key=lambda x: x[0], reverse=True)

    txt_out, html_out = [ver_t], [ver_h, ""]
    for pct, clave, best, ctrl, tasa in filas:
        if best is None:
            txt_out.append(f"- {clave}: sin sellos evaluados")
            html_out.append(f"⚪ <b>{html.escape(clave)}</b>: sin sellos evaluados")
            continue
        n_act, n_obj = int(best["n_sorteos"]), int(best["sorteos_para_detectar_+10%"])
        bar, p_int = _barra(n_act, n_obj)
        plazo = _fmt_plazo(max(0, n_obj - n_act), tasa)
        m_nom = _ALIAS_METODO.get(str(best["metodo"]), str(best["metodo"]))
        r_m = float(best["razon_obs_esp"])
        r_c = float(ctrl["razon_obs_esp"]) if ctrl is not None else 1.0
        q_val = float(best["q_BH"])
        ico = "🟢" if q_val < meta["alpha"] else ("🟡" if r_m > max(1.0, r_c) else "⚪")
        top_t = f"{clave:<12} {n_act:>3}/{n_obj:<4} {p_int:>2}% {bar} {plazo}"
        sub_t = f"  {ico} {m_nom} {r_m:.2f}x | ctrl {r_c:.2f}x | q={q_val:.2f}"
        txt_out.extend([top_t, sub_t])
        top_h = f"<code>{html.escape(f'{clave:<12} {n_act:>3}/{n_obj:<4} {p_int:>2}%')}</code> {bar} ⏳{html.escape(plazo)}"
        sub_h = f"  {ico} Mejor <code>{html.escape(m_nom)}</code> {r_m:.2f}x · ctrl {r_c:.2f}x · q=<code>{q_val:.2f}</code>"
        html_out.extend([top_h, sub_h])
    return txt_out, html_out


def construir_reporte(cfg, juegos=None, logs_dir="logs_ciclo", ahora=None):
    """Construye el reporte diario visual en texto plano y HTML seguro para Telegram."""
    zona = (cfg.get("ciclo_sellado") or {}).get("zona_utc", -6)
    ahora = _ahora_mx(ahora, zona)
    juegos = juegos or list(cfg.get("juegos") or gs.GAMES)
    data_dir, db = cfg["data_dir"], cfg["db"]

    estados = [dl.estado_datos(j, data_dir, ahora=ahora) for j in juegos]
    draws_map, tasas = {}, {}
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
    gpu = estado_gpu(cfg, juegos, draws_por_juego=draws_map, ahora=ahora, tasas=tasas)
    pozos_est = eco.estado_pozos_vigentes(data_dir, max_dias=7, ahora=ahora)

    al_dia = [e["juego"] for e in estados if e["estado"] == "AL DÍA"]
    atras = [f"{e['juego']} ({e['estado']})" for e in estados if e["estado"] != "AL DÍA"]
    ok_datos = len(al_dia) == len(estados) and not logs["errores"]

    txt_lines = [
        f"Lotería AI · {ahora.strftime('%Y-%m-%d %H:%M')} (UTC{zona:+d})",
        f"Datos: {len(al_dia)}/{len(estados)} al día" + (f" | {len(logs['pasos'])} pasos, {len(logs['errores'])} errores" if logs["presente"] else ""),
    ]
    html_lines = [
        f"🎰 <b>Lotería AI · {ahora.strftime('%Y-%m-%d %H:%M')}</b>",
        f"{'🟢' if ok_datos else '🟡'} <b>Datos:</b> {len(al_dia)}/{len(estados)} al día"
        + (f" · {len(logs['pasos'])} pasos · {len(logs['errores'])} errores" if logs["presente"] else ""),
    ]
    if atras:
        txt_lines.append(f"Atención datos: {', '.join(atras)}")
        html_lines.append(f"⚠️ <b>Atrasados:</b> {html.escape(', '.join(atras))}")
    if logs["errores"]:
        txt_lines.append(f"Errores en logs: {', '.join(logs['errores'])}")
        html_lines.append(f"🔴 <b>Errores en logs:</b> <code>{html.escape(', '.join(logs['errores']))}</code>")

    hoy_t = f"Hoy: +{hoy_s['sellados_hoy']} sellados · +{hoy_s['evaluados_hoy']} eval. (billete: +{hoy_s['billete_sellados']}/+{hoy_s['billete_evaluados']})"
    txt_lines.extend([hoy_t, "", "Muestra sellada (meta +10% con 80% potencia):"])
    html_lines.extend([f"📌 <b>Hoy:</b> +{hoy_s['sellados_hoy']} sellados · +{hoy_s['evaluados_hoy']} eval. (billete +{hoy_s['billete_sellados']}/+{hoy_s['billete_evaluados']})",
                       "", "📊 <b>Muestra sellada</b> <i>(meta +10%, 80% pot.)</i>"])

    m_txt, m_html = _bloque_muestra(df_inf, meta, juegos, tasas)
    txt_lines.extend(m_txt)
    html_lines.extend(m_html)

    txt_lines.extend(["", "Billetes (meta 100):"])
    html_lines.extend(["", "🎫 <b>Billetes</b> <i>(meta 100)</i>"])
    for j in ("mayor", "zodiaco", "superior"):
        h = sb.cargar_historial(os.path.join(data_dir, "billete"), j)
        ult_s = f"{int(h['sorteo'].max())} · {str(h['fecha'].iloc[-1])[5:]}" if len(h) else "sin datos"
        sub = t_bil[t_bil["juego"] == j] if len(t_bil) else pd.DataFrame()
        n_b = int(sub["sorteos"].max()) if len(sub) else 0
        m_b = sub[~sub["control"]] if len(sub) else sub
        min_q = float(m_b["q_BH"].min()) if len(m_b) and m_b["q_BH"].notna().any() else 1.0
        txt_lines.append(f"- {j.capitalize()}: {n_b}/100 (ult {ult_s}) · q={min_q:.2f}")
        html_lines.append(f"• <b>{j.capitalize()}:</b> <code>{n_b}/100</code> ({html.escape(ult_s)}) · q=<code>{min_q:.2f}</code>")

    txt_lines.append("")
    html_lines.append("")
    badge_gpu = "TOCA CORRER GPU" if gpu["toca_gpu"] else "EN ESPERA"
    ico_gpu = "🔴" if gpu["toca_gpu"] else "🟢"
    larga_txt = "🔴 TOCA" if gpu["faltan_larga_dias"] == 0 else f"⏳ ~{gpu['faltan_larga_dias']}d"
    txt_lines.append(f"Recordatorio GPU: {badge_gpu} ({gpu['ultima_gpu']} · {gpu['motivo']})")
    txt_lines.append(f"Ventana larga (1500, cada {gpu['larga_cada_dias']}d): {larga_txt} (ult {gpu['ultima_larga']})")
    html_lines.append(f"🖥️ <b>GPU: {ico_gpu} {badge_gpu}</b> <i>({html.escape(gpu['motivo'])})</i>")
    html_lines.append(f"• Larga (1500, c/{gpu['larga_cada_dias']}d): <b>{larga_txt}</b> (ult {html.escape(gpu['ultima_larga'])})")
    for g in gpu["por_juego"]:
        g_est = "🔴 TOCA" if g["toca"] else (f"~{g['dias_faltan']}d" if g["dias_faltan"] is not None else f"-{g['faltan']}")
        lbl = f"{g['juego']:<12} +{g['nuevos']:>3}/{g['umbral']:<3}"
        txt_lines.append(f"  {lbl} {g_est}")
        html_lines.append(f"  <code>{html.escape(lbl)}</code> {html.escape(g_est)}")
    txt_lines.append(f"- Corta/toca: {gpu['comando']}")
    txt_lines.append(f"- Profundo/Capa4: {gpu['comando_profundo']}")
    html_lines.append(f"• Corta (300):\n<code>{html.escape(gpu['comando'])}</code>")
    html_lines.append(f"• Larga (1500):\n<code>{html.escape(gpu['comando_larga'])}</code>")

    venc = [p for p in pozos_est if p["vencido"]]
    if venc:
        det = ", ".join(f"{p['juego']} ({p['dias']}d)" for p in venc)
        txt_lines.extend(["", f"Economía (Capa 5): actualizar Data/pozos_vigentes.json -> vencidos: {det}"])
        html_lines.extend(["", f"💰 <b>Economía:</b> ⚠️ pozos vencidos: {html.escape(det)}"])
    elif pozos_est:
        det = ", ".join(f"{p['juego']} {str(p['fecha'])[5:]}" for p in pozos_est)
        txt_lines.extend(["", f"Economía: pozos al día ({det})"])
        html_lines.extend(["", f"💰 <b>Economía:</b> pozos al día ({html.escape(det)})"])

    return {
        "texto": "\n".join(txt_lines),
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


def _huella_reporte(texto):
    """Normaliza el reporte para detectar cambios reales (ignora la hora HH:MM del encabezado)."""
    lineas = []
    for ln in texto.splitlines():
        if ln.startswith("Lotería AI · "):
            lineas.append(ln[:23])  # conserva fecha YYYY-MM-DD, ignora HH:MM
        elif ln.startswith("Datos: "):
            lineas.append(ln.split(" | ")[0])
        else:
            lineas.append(ln)
    return "\n".join(lineas).strip()


def ejecutar_reporte(cfg, juegos=None, logs_dir="logs_ciclo", salida_dir=None, enviar=True, forzar=False, ahora=None):
    """Genera el reporte, lo guarda en `salida_dir/reporte_telegram.txt` y lo envía si hay credenciales."""
    rep = construir_reporte(cfg, juegos=juegos, logs_dir=logs_dir, ahora=ahora)
    ruta_prev = os.path.join(salida_dir, "reporte_telegram.txt") if salida_dir else None
    prev_texto = None
    if ruta_prev and os.path.exists(ruta_prev):
        try:
            with open(ruta_prev, encoding="utf-8", errors="replace") as fh:
                prev_texto = fh.read()
        except OSError:
            prev_texto = None
    cambio_reporte = (prev_texto is None) or (_huella_reporte(prev_texto) != _huella_reporte(rep["texto"]))
    if salida_dir and (cambio_reporte or forzar):
        os.makedirs(salida_dir, exist_ok=True)
        with open(ruta_prev, "w", encoding="utf-8") as f:
            f.write(rep["texto"] + "\n")
    tcfg = cfg.get("telegram") or {}
    if not (enviar and tcfg.get("activar", True)):
        return {**rep, "envio": {"enviado": False, "motivo": "envío desactivado", "mensajes": 0}}
    if tcfg.get("solo_si_cambios", False) and not forzar and not rep["meta"]["errores_logs"] and not cambio_reporte:
        return {**rep, "envio": {"enviado": False, "motivo": "sin cambios desde el último reporte", "mensajes": 0}}
    env = enviar_telegram(rep["html"], token=tcfg.get("bot_token"), chat_id=tcfg.get("chat_id"))
    return {**rep, "envio": env}


def notificar_fin_corrida(cfg, run_id, res, duracion_s=None, titulo="Corrida completa"):
    """Envía una notificación visual por Telegram al llegar al 100% de una corrida larga/GPU."""
    tcfg = cfg.get("telegram") or {}
    if not tcfg.get("activar", True):
        return {"enviado": False, "motivo": "telegram desactivado", "mensajes": 0}
    n_juegos = len(res)
    n_err = sum(len(r.get("errores") or []) for r in res.values())
    dur_txt = ""
    if duracion_s is not None:
        s = int(round(float(duracion_s)))
        h, rem = divmod(s, 3600)
        m, sec = divmod(rem, 60)
        dur_txt = f" · ⏱ {h}h {m:02d}m" if h else (f" · ⏱ {m}m {sec:02d}s" if m else f" · ⏱ {sec}s")
    ico_top = "✅" if n_err == 0 else "⚠️"
    lines = [
        f"{ico_top} <b>Lotería AI · {html.escape(titulo)} (100%)</b>",
        f"🆔 <code>{html.escape(str(run_id))}</code> · 🎮 {n_juegos}/{n_juegos}{dur_txt}",
    ]
    if n_err:
        lines.append(f"🔴 Errores registrados: <b>{n_err}</b>")
    abiertas = 0
    for j, r in res.items():
        bt = r.get("backtest") or {}
        gate = bt.get("gate") or "-"
        if gate == "ABIERTA":
            abiertas += 1
        ico_g = "🟢" if gate == "ABIERTA" else "🔴"
        ev = bt.get("eval")
        det = bt.get("detalle_gate")
        if ev is not None and len(ev):
            sub = ev.drop(index=[x for x in ev.index if str(x).startswith("Uniforme")], errors="ignore")
            if len(sub):
                best = sub["delta_ll"].idxmax()
                dll = float(sub.loc[best, "delta_ll"])
                pb = float(det.loc[best, "p_bonf"]) if (det is not None and best in det.index and "p_bonf" in det.columns) else float("nan")
                lines.append(f"• <b>{html.escape(str(j))}</b>: <code>{html.escape(str(best))}</code> · ΔLL={dll:+.5f} · p={pb:.2f} · {ico_g} {gate}")
                continue
        lines.append(f"• <b>{html.escape(str(j))}</b>: {ico_g} {html.escape(str(gate))}")
    lines.append(f"\n📌 Honesty Gates abiertas: <b>{abiertas}/{n_juegos}</b>")
    return enviar_telegram("\n".join(lines), token=tcfg.get("bot_token"), chat_id=tcfg.get("chat_id"))
