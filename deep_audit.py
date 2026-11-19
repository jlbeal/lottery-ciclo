#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
deep_audit.py - Auditoría profunda de anomalías: VAE + encoder tipo PatchTST (PyTorch CUDA) entrenado SOLO contra la
hipótesis nula (sorteos CSPRNG sintéticos con las reglas exactas de cada juego), con calibración por placebo, FDR de
Benjamini-Hochberg y potencia (MDE).

Idea: el modelo aprende la geometría latente de un sorteo perfectamente justo. Sobre el historial real se mide, por
ventana de W sorteos NO solapados: error de reconstrucción (BCE) + beta·KL (≡ -ELBO) y la deriva latente
(Mahalanobis de μ contra el centroide nulo). Los p-valores salen de la distribución nula empírica (+1) y se corrigen con
BH; la tasa de falsos positivos se verifica con historiales placebo CSPRNG; el MDE se obtiene inyectando un sesgo
conocido y comparando la potencia contra el chi-cuadrado clásico.

Honestidad: el modelo se entrena únicamente con datos sintéticos, así que el historial real jamás se usa para ajustar
(no hay fuga; la validación "out-of-fold" es por construcción). Un detector neuronal NO supera a la prueba óptima: es un
complemento que puede captar estructuras no previstas; por eso se reporta su potencia junto a la del chi-cuadrado.
Respaldo: sin PyTorch se usa `DetectorEstadistico` (Mahalanobis sobre estadísticos de ventana), con el mismo pipeline.
"""
import math
import time

import numpy as np
import pandas as pd

import audit_db
import games_spec as gs
import gpu_montecarlo as mc
import gpu_utils as gu

PARAMS_DEFECTO = {"modelo": "auto", "ventana": 64, "parche": 8, "d_model": 64, "cabezas": 4, "capas": 2, "zdim": 16,
                  "dropout": 0.0, "beta": 1.0, "lr": 1e-3, "lote": 1024, "epocas": 12, "paciencia": 3,
                  "n_sorteos_sinteticos": 20_000_000, "n_calibracion": 5000, "n_placebo": 20, "n_potencia": 400,
                  "deltas": [0.25, 0.5, 1.0, 2.0, 3.0, 5.0], "n_val": 2048}


# ----------------------------------------------------------------------------------------------
# Muestreo nulo (y sesgado) de ventanas, en el dispositivo
# ----------------------------------------------------------------------------------------------
def muestrear_ventanas(be, sp, n_win, W, sesgo=None):
    """(n_win, W, K) float32 en el backend. sesgo=(indice_valor, delta): multiplica por (1+delta) el peso de ese valor."""
    sp = gs.spec(sp)
    V, n = sp.V, sp.n
    if sp.tipo == "subset":
        logw = np.zeros(V, np.float32)
        if sesgo is not None:
            logw[int(sesgo[0])] = math.log1p(float(sesgo[1]))
        m = gu.gumbel_topk_mascara(be, logw, n, int(n_win) * int(W), V)
        x = m.reshape(int(n_win), int(W), V)
    else:
        if sesgo is None:
            idx = be.randint(V, (int(n_win), int(W), n))
        else:
            pr = np.ones(V)
            pr[int(sesgo[0])] *= 1.0 + float(sesgo[1])
            cum = np.cumsum(pr / pr.sum())[:-1].astype(np.float32)
            u = be.uniform((int(n_win), int(W), n, 1))
            idx = be.sum(u > be.asarray(cum), axis=-1, dtype="i64")
        oh = be.scatter_unos(idx.reshape(int(n_win), int(W), n, 1), V, "u8")
        x = oh.reshape(int(n_win), int(W), n * V)
    return be.asarray(x, "f32")


def conteos_ventanas(X, sp):
    """X:(n,W,K) numpy -> conteos (n,G,V) para el chi-cuadrado clásico."""
    sp = gs.spec(sp)
    c = X.sum(1)
    return c[:, None, :] if sp.tipo == "subset" else c.reshape(len(X), sp.n, sp.V)


def ventanas_historia(draws, sp, W):
    """Ventanas NO solapadas alineadas al final. Devuelve (X:(m,W,K), DataFrame [ventana, concurso_ini, concurso_fin,
    fecha_fin])."""
    sp = gs.spec(sp)
    Y = gs.indicadores(draws, sp).astype(np.float32)
    N = len(Y)
    m = N // W
    if m < 3:
        raise ValueError(f"{sp.clave}: historial muy corto ({N}) para ventanas de {W}")
    ini = N - m * W
    X = Y[ini:].reshape(m, W, -1)
    conc = draws["concurso"].to_numpy()[ini:].reshape(m, W)
    fe = draws["fecha"].to_numpy()[ini:].reshape(m, W)[:, -1] if "fecha" in draws.columns else [None] * m
    meta = pd.DataFrame({"ventana": np.arange(m), "concurso_ini": conc[:, 0].astype(int),
                         "concurso_fin": conc[:, -1].astype(int), "fecha_fin": fe})
    return X, meta


# ----------------------------------------------------------------------------------------------
# Detector de respaldo (NumPy): Mahalanobis sobre estadísticos de ventana
# ----------------------------------------------------------------------------------------------
class DetectorEstadistico:
    nombre = "Estadistico_Mahalanobis"
    backend = "numpy"

    def __init__(self, sp, W=64, **_):
        self.sp = gs.spec(sp)
        self.W = int(W)

    @staticmethod
    def _feat(X):
        X = np.asarray(X, np.float32)
        return X.mean(1), (X[:, 1:] * X[:, :-1]).mean(1)

    def fit(self, sp, W, gestor, params, progreso=None, seed=0):
        be = gestor.backend(seed)
        n = int(max(2000, 4 * self.sp.K))
        X = be.to_numpy(muestrear_ventanas(be, self.sp, n, self.W))
        f, r = self._feat(X)
        self.mu_f, self.sd_f = f.mean(0), np.maximum(f.std(0, ddof=1), 1e-9)
        self.mu_r, self.sd_r = r.mean(0), np.maximum(r.std(0, ddof=1), 1e-9)
        Z = np.hstack([(f - self.mu_f) / self.sd_f, (r - self.mu_r) / self.sd_r])
        self.mu_z = Z.mean(0)
        cov = np.cov(Z.T)
        w, U = np.linalg.eigh(cov)
        keep = w > 1e-6 * w.max()
        self.U, self.winv = U[:, keep], 1.0 / w[keep]
        if progreso:
            progreso(1.0)
        return {"epoca": [1], "train": [float("nan")], "val": [float("nan")], "parada": "sin entrenamiento (analítico)"}

    def puntuar(self, X):
        f, r = self._feat(X)
        zf, zr = (f - self.mu_f) / self.sd_f, (r - self.mu_r) / self.sd_r
        Z = np.hstack([zf, zr]) - self.mu_z
        P = Z @ self.U
        return {"score": (zf ** 2).sum(1) + (zr ** 2).sum(1), "recon": (zf ** 2).sum(1), "kl": (zr ** 2).sum(1),
                "deriva": (P ** 2 * self.winv).sum(1)}


# ----------------------------------------------------------------------------------------------
# Detector VAE + PatchTST (PyTorch / CUDA)
# ----------------------------------------------------------------------------------------------
def _construir_red(K, W, P, d, heads, layers, zdim, drop):
    torch = gu._torch
    nn = torch.nn

    class RedVAEPatchTST(nn.Module):
        def __init__(self):
            super().__init__()
            self.P, self.K, self.W = P, K, W
            self.np_ = W // P
            self.embed = nn.Linear(P * K, d)
            self.pos = nn.Parameter(torch.zeros(1, self.np_, d))
            nn.init.normal_(self.pos, std=0.02)
            capa = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, activation="gelu", batch_first=True,
                                              norm_first=True)
            self.enc = nn.TransformerEncoder(capa, layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)
            self.mu = nn.Linear(d, zdim)
            self.lv = nn.Linear(d, zdim)
            self.dec = nn.Sequential(nn.Linear(zdim, 4 * d), nn.GELU(), nn.Linear(4 * d, 4 * d), nn.GELU(),
                                     nn.Linear(4 * d, W * K))

        def codificar(self, x):
            B = x.shape[0]
            h = self.embed(x.reshape(B, self.np_, self.P * self.K)) + self.pos     # parches de P sorteos
            h = self.norm(self.enc(h)).mean(1)
            return self.mu(h), self.lv(h).clamp(-8.0, 8.0)

        def forward(self, x, muestrear=True):
            mu, lv = self.codificar(x)
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv) if muestrear else mu
            return self.dec(z).reshape(-1, self.W, self.K), mu, lv

    return RedVAEPatchTST()


class DetectorVAEPatchTST:
    nombre = "VAE_PatchTST"

    def __init__(self, sp, W=64, **p):
        if gu._torch is None:
            raise RuntimeError("PyTorch no está instalado")
        self.sp = gs.spec(sp)
        self.W = int(W)
        self.p = {**PARAMS_DEFECTO, **p}
        self.backend = "torch"
        if self.W % int(self.p["parche"]) != 0:
            raise ValueError("la ventana debe ser múltiplo del tamaño de parche")

    @staticmethod
    def _elbo(F, logits, x, mu, lv):
        mu, lv = mu.float(), lv.float()                      # KL siempre en float32 (autocast deja mu/lv en fp16)
        bce = F.binary_cross_entropy_with_logits(logits.float(), x, reduction="none").sum((1, 2))
        kl = -0.5 * (1 + lv - mu.pow(2) - lv.exp()).sum(1)
        return bce, kl

    def fit(self, sp, W, gestor, params, progreso=None, seed=0):
        torch = gu._torch
        F = torch.nn.functional
        p = {**self.p, **(params or {})}
        gestor.fijar_semilla_global(seed)
        dev = gestor.device()
        be = gestor.backend(seed)
        K = self.sp.K
        self.gestor = gestor
        self.red = _construir_red(K, self.W, int(p["parche"]), int(p["d_model"]), int(p["cabezas"]), int(p["capas"]),
                                  int(p["zdim"]), float(p["dropout"])).to(dev)
        lote = int(min(p["lote"], gestor.lote_para_vram(self.W * K * 4 * 40)))
        epocas = int(p["epocas"])
        pasos = max(1, int(math.ceil(float(p["n_sorteos_sinteticos"]) / (epocas * lote * self.W))))
        opt = torch.optim.AdamW(self.red.parameters(), lr=float(p["lr"]), weight_decay=1e-2)
        try:
            scaler = torch.amp.GradScaler("cuda", enabled=gestor.amp)
        except Exception:                                                      # pragma: no cover
            scaler = torch.cuda.amp.GradScaler(enabled=gestor.amp)
        xv = muestrear_ventanas(be, self.sp, int(p["n_val"]), self.W)           # validación nula FIJA
        esc = float(self.W * K)
        mejor, mejor_estado, sin_mejora = float("inf"), None, 0
        hist = {"epoca": [], "train": [], "val": [], "parada": ""}
        beta = float(p["beta"])
        for ep in range(epocas):
            self.red.train()
            b_ep = beta * min(1.0, (ep + 1) / max(1, epocas // 3))             # calentamiento de KL
            acum = 0.0
            for _ in range(pasos):
                x = muestrear_ventanas(be, self.sp, lote, self.W)               # datos NUEVOS cada paso (CSPRNG)
                opt.zero_grad(set_to_none=True)
                with gestor.autocast():
                    logits, mu, lv = self.red(x)
                bce, kl = self._elbo(F, logits, x, mu, lv)
                loss = (bce + b_ep * kl).mean() / esc
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(self.red.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                acum += float(loss.detach())
            self.red.eval()
            with torch.no_grad(), gestor.autocast():
                vl = []
                for s0 in range(0, xv.shape[0], lote):
                    xb = xv[s0:s0 + lote]
                    lg, mu, lv = self.red(xb, muestrear=False)
                    bce, kl = self._elbo(F, lg, xb, mu, lv)
                    vl.append(float(((bce + beta * kl).sum()) / (esc * xb.shape[0])) * xb.shape[0])
            val = sum(vl) / xv.shape[0]
            hist["epoca"].append(ep + 1)
            hist["train"].append(acum / pasos)
            hist["val"].append(val)
            if progreso:
                progreso((ep + 1) / epocas)
            if val < mejor - 1e-6:
                mejor, sin_mejora = val, 0
                mejor_estado = {k: v.detach().clone() for k, v in self.red.state_dict().items()}
            else:
                sin_mejora += 1
                if sin_mejora >= int(p["paciencia"]):
                    hist["parada"] = f"early stopping en la época {ep + 1}"
                    break
        if mejor_estado is not None:
            self.red.load_state_dict(mejor_estado)
        hist["parada"] = hist["parada"] or f"{epocas} épocas"
        hist.update({"lote": lote, "pasos_por_epoca": pasos, "sorteos_sinteticos_vistos":
                     int(len(hist["epoca"]) * pasos * lote * self.W)})
        self.red.eval()
        # centroide/covarianza latente NULA (para la deriva)
        mus = self._mus(be, 4096)
        self.mu0 = mus.mean(0)
        cov = np.cov(mus.T) + 1e-6 * np.eye(mus.shape[1])
        w, U = np.linalg.eigh(cov)
        keep = w > 1e-8 * w.max()
        self.U, self.winv = U[:, keep], 1.0 / w[keep]
        gestor.liberar()
        return hist

    def _mus(self, be, n):
        torch = gu._torch
        out = []
        with torch.no_grad(), self.gestor.autocast():
            for s0 in range(0, n, 1024):
                x = muestrear_ventanas(be, self.sp, min(1024, n - s0), self.W)
                out.append(self.red.codificar(x)[0].float().cpu().numpy())
        return np.vstack(out)

    def puntuar(self, X):
        torch = gu._torch
        F = torch.nn.functional
        dev = self.gestor.device()
        X = np.asarray(X, np.float32)
        beta = float(self.p["beta"])
        rec, kls, mus = [], [], []
        lote = int(max(64, self.gestor.lote_para_vram(self.W * self.sp.K * 4 * 40, max_lote=4096)))
        with torch.no_grad(), self.gestor.autocast():
            for s0 in range(0, len(X), lote):
                xb = torch.as_tensor(X[s0:s0 + lote], device=dev)
                lg, mu, lv = self.red(xb, muestrear=False)
                bce, kl = self._elbo(F, lg, xb, mu, lv)
                rec.append(bce.float().cpu().numpy())
                kls.append(kl.float().cpu().numpy())
                mus.append(mu.float().cpu().numpy())
        recon, kl, mu = np.concatenate(rec), np.concatenate(kls), np.vstack(mus)
        d = ((mu - self.mu0) @ self.U) ** 2 * self.winv
        return {"score": recon + beta * kl, "recon": recon, "kl": kl, "deriva": d.sum(1)}


def crear_detector(sp, W, gestor, params=None):
    """modelo='auto' -> VAE+PatchTST si hay PyTorch, si no el detector estadístico de respaldo."""
    p = {**PARAMS_DEFECTO, **(params or {})}
    quiere = str(p.get("modelo", "auto"))
    if quiere in ("auto", "vae_patchtst") and gu.torch_disponible() and gestor.torch_ok:
        return DetectorVAEPatchTST(sp, W, **p)
    if quiere == "vae_patchtst":
        raise RuntimeError("modelo='vae_patchtst' requiere PyTorch (pip install torch con CUDA)")
    return DetectorEstadistico(sp, W)


# ----------------------------------------------------------------------------------------------
# Calibración, placebo, potencia
# ----------------------------------------------------------------------------------------------
def puntuar_nulo(det, sp, W, n, be, sesgo=None, chunk=1024):
    """Puntúa n ventanas simuladas (nulas o sesgadas). Devuelve dict de arrays + chi2 clásico por ventana."""
    sp = gs.spec(sp)
    sc, chi = [], []
    for s0 in range(0, int(n), int(chunk)):
        X = be.to_numpy(muestrear_ventanas(be, sp, min(chunk, n - s0), W, sesgo))
        sc.append(det.puntuar(X)["score"])
        chi.append(mc.estadisticos_conteos(conteos_ventanas(X, sp), sp, W)["chi2_frecuencias"])
    return {"score": np.concatenate(sc), "chi2": np.concatenate(chi)}


def _pvals(nulo_sorted, valores):
    """p empírico cola derecha con +1: (1 + #{nulo >= v}) / (1 + B)."""
    B = len(nulo_sorted)
    return (1.0 + (B - np.searchsorted(nulo_sorted, valores, side="left"))) / (1.0 + B)


def tasa_falsos_positivos(det, sp, W, nulo_sorted, m, n_placebo, be, alpha):
    """n_placebo historiales CSPRNG de m ventanas: fracción con >=1 rechazo BH (≈ FWER bajo el nulo; debe ser <= alpha)."""
    rech, tot_vent = 0, 0
    for _ in range(int(n_placebo)):
        X = be.to_numpy(muestrear_ventanas(be, sp, m, W))
        p = _pvals(nulo_sorted, det.puntuar(X)["score"])
        q = mc.bh_qvalores(p)
        rech += int((q < alpha).any())
        tot_vent += m
    k, n = rech, int(n_placebo)
    z = 1.96
    ph = k / max(n, 1)
    den = 1 + z * z / max(n, 1)
    c = (ph + z * z / (2 * max(n, 1))) / den
    h = z * math.sqrt(ph * (1 - ph) / max(n, 1) + z * z / (4 * max(n, 1) ** 2)) / den
    return {"historiales_con_rechazo": k, "n_placebo": n, "tasa": ph, "ic95_lo": max(0.0, c - h),
            "ic95_hi": min(1.0, c + h)}


def curva_potencia(det, sp, W, nulo, m, alpha, deltas, n_pot, be):
    """
    Potencia por ventana ante un sesgo conocido (el valor de índice 0 sale (1+δ) veces más probable en TODA la ventana),
    con umbral Bonferroni sobre las m ventanas (cota conservadora de BH). Compara el detector con el chi-cuadrado.
    """
    sp = gs.spec(sp)
    s_nulo, c_nulo = np.sort(nulo["score"]), np.sort(nulo["chi2"])
    alfa_v = alpha / max(m, 1)
    filas = []
    for dlt in deltas:
        r = puntuar_nulo(det, sp, W, n_pot, be, sesgo=(0, dlt))
        pw_d = float((_pvals(s_nulo, r["score"]) <= alfa_v).mean())
        pw_c = float((_pvals(c_nulo, r["chi2"]) <= alfa_v).mean())
        filas.append({"delta": float(dlt), "potencia_detector": pw_d, "potencia_chi2": pw_c, "n": int(n_pot)})
    df = pd.DataFrame(filas)

    def mde(col):
        ok = df[df[col] >= 0.8]
        return float(ok["delta"].iloc[0]) if len(ok) else float("nan")
    return df, {"mde_detector": mde("potencia_detector"), "mde_chi2": mde("potencia_chi2"),
                "umbral_p_ventana": alfa_v, "resolucion_p": 1.0 / (1 + len(s_nulo))}


# ----------------------------------------------------------------------------------------------
# Orquestador
# ----------------------------------------------------------------------------------------------
def auditoria_profunda(draws, sp, params=None, gestor=None, alpha=0.05, seed=0, db=None, run_id=None, progreso=None):
    t0 = time.time()
    sp = gs.spec(sp)
    p = {**PARAMS_DEFECTO, **(params or {})}
    gestor = gestor or gu.GestorDispositivo("auto", seed=seed)
    W = int(p["ventana"])
    P = int(p["parche"])
    N = len(draws)
    while W > 2 * P and N // W < 8:                    # historial corto: ventanas más pequeñas (múltiplos del parche)
        W -= P
    W = max(P, W - W % P)
    X, meta = ventanas_historia(draws, sp, W)
    m = len(X)
    pr = (lambda a, b: (lambda f: progreso(a + (b - a) * f) if progreso else None))  # noqa: E731
    det = crear_detector(sp, W, gestor, p)
    hist = det.fit(sp, W, gestor, p, progreso=pr(0.0, 0.5), seed=seed)
    be = gestor.backend(seed + 101)
    # la resolución del p-valor empírico es 1/(1+B): para que Bonferroni/BH sobre m ventanas pueda rechazar hace
    # falta 1/(1+B) <= alpha/m  =>  B >= m/alpha (se usa 2m/alpha de margen)
    n_cal = max(int(p["n_calibracion"]), int(math.ceil(2.0 * m / alpha)))
    nulo = puntuar_nulo(det, sp, W, n_cal, be)
    s_sorted = np.sort(nulo["score"])
    if progreso:
        progreso(0.6)
    real = det.puntuar(X)
    pv = _pvals(s_sorted, real["score"])
    q = mc.bh_qvalores(pv)
    meta = meta.assign(score=real["score"], recon=real["recon"], kl=real["kl"], deriva=real["deriva"],
                       p_empirico=pv, q_bh=q, anomalia=(q < alpha))
    umbral = float(np.quantile(nulo["score"], 1 - alpha / max(m, 1)))
    plac = tasa_falsos_positivos(det, sp, W, s_sorted, m, int(p["n_placebo"]), gestor.backend(seed + 202), alpha)
    if progreso:
        progreso(0.8)
    pot, mde = curva_potencia(det, sp, W, nulo, m, alpha, list(p["deltas"]), int(p["n_potencia"]),
                              gestor.backend(seed + 303))
    if progreso:
        progreso(1.0)
    out = {"ventanas": meta, "umbral_bonferroni": umbral, "nulo_score": nulo["score"], "placebo": plac,
           "potencia": pot, "mde": mde, "historial_entrenamiento": hist, "modelo": det.nombre,
           "backend": f"{det.backend}/{gestor.dispositivo}/{gestor.precision}", "W": W, "m_ventanas": m,
           "alpha": alpha, "n_calibracion_efectiva": n_cal, "n_anomalias": int(meta["anomalia"].sum()), "tiempo_s": round(time.time() - t0, 2),
           "nota": ("Detector entrenado solo con sorteos sintéticos CSPRNG; el historial real no se usa para ajustar. "
                    "p-valores empíricos con +1; BH sobre ventanas no solapadas.")}
    if db is not None and run_id is not None:
        audit_db.log_deep([{"run_id": run_id, "juego": sp.clave, "modelo": det.nombre, "backend": out["backend"],
                            "ventana": int(r.ventana), "concurso_ini": int(r.concurso_ini),
                            "concurso_fin": int(r.concurso_fin), "score": r.score, "recon": r.recon, "kl": r.kl,
                            "deriva": r.deriva, "p_empirico": r.p_empirico, "q_bh": r.q_bh,
                            "anomalia": bool(r.anomalia)} for r in meta.itertuples()], db)
    return out
