"""Bayesian GRAPH / CAR spatial model ("spatial_car").

A direct descendant of ``spatial_hier`` whose one structural change is *how the state
baseline log-incidence level is pooled across space*: instead of the discrete
macroregion hierarchy (``b0[s] ~ Normal(b0_region[r], .)``, 5 buckets), the baseline is a
**BYM2 spatial convolution over the full land-border adjacency graph** of Brazil's states.
The question this answers: does smoothing over the *graph* borrow strength better than
grouping into 5 regions — especially for the small / noisy states (RR, AP, AC, SE) whose
own history is too short to pin a level, but whose neighbours are informative?

Model (log-normal in ``log1p(incidence)`` = cases per 100k, leakage-safe, rows with
``epiweek <= EW25`` of the season-start year only)::

    log1p(inc_{s,t}) ~ Normal( mu_{s,t}, sigma_{region(s)} )
    mu_{s,t} = b0[s]                                   # state level (BYM2 spatial conv.)
             + sum_k B[region(s), k] * fourier_k(woy) # shared region-varying annual cycle
             + trend[region(s)] * year_std            # regularised secular trend
             + bpre[region(s)] * preseason_own        # EW10-25 issue-year log-incidence
             + bnb * preseason_neighbour              # land-border neighbour mean (ADJACENCY)
             + brg * preseason_region                 # macroregion mean
             + u[region(s), season]                   # heavy-tailed between-season regime

BYM2 baseline (the spatial structure, Riebler et al. 2016; Morris et al. 2019)::

    b0[s] = mu0 + sigma_b0 * ( sqrt(1 - rho) * theta[s]                  # iid heterogeneity
                             + sqrt(rho / scaling) * phi[node(s)] )      # ICAR graph smoothing

* ``phi`` is a standardized **ICAR** (``pm.ICAR``) over the symmetric 0/1 adjacency matrix
  of the 26 target UFs **plus ES as a (data-less) bridge node** — ES borders BA/MG/RJ, so
  it is kept in the graph (never a forecast target) to keep the SE/NE seam connected. The
  graph is connected, so the ICAR (an intrinsic GMRF) is proper under its built-in
  zero-sum constraint.
* ``scaling`` standardizes the ICAR so ``Var(phi_i) ~ 1`` (geometric mean of the marginal
  variances = ``exp(mean(log(diag(pinv(Laplacian)))))``, the constrained generalised
  inverse of the graph Laplacian). With phi unit-scaled, ``rho in [0, 1]`` is the honest
  BYM2 mixing fraction between structured (graph) and unstructured (iid) variance, and
  ``sigma_b0`` is the total baseline-level sd.

Everything else mirrors ``spatial_hier`` so the comparison isolates the pooling change:
the region-varying Fourier seasonal, the regularised trend, the pre-season slopes, the
Student-t per-region between-season regime effect (the honest heavy upper tail), the
per-region residual scale, the fast sufficient-statistics NUTS (each leapfrog step is
``O(p^2)`` via per-region ``X'X / X'y / y'y``), the subprocess isolation that keeps
PyTensor's OpenMP away from torch (the macOS double-libomp segfault), and the predictive
(mean-reverted pre-season anomaly, capped Gaussian body, stretched heavy Student-t upper
regime draw). If PyMC / the subprocess is unavailable it falls back to a per-state
log-normal climatology so a valid submission is always produced.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..config import QUANTILE_LEVELS, TARGET_UFS
from ..features.spatial import ADJACENCY, MACROREGION
from .base import ForecastModel, quantile_frame

_REGIONS = sorted(set(MACROREGION[u] for u in TARGET_UFS))
_RID = {r: i for i, r in enumerate(_REGIONS)}
_NR = len(_REGIONS)
_PERIOD = 365.25 / 7.0  # weeks per year


def _build_graph() -> tuple[list[str], np.ndarray, np.ndarray, float]:
    """Symmetric 0/1 adjacency over the 26 target UFs + ES, with the BYM2 scaling factor.

    Returns ``(nodes, W, target_idx, scaling)`` where ``nodes`` lists the 26 target UFs
    (in TARGET_UFS order) followed by ``ES`` (a data-less bridge node), ``W`` is the
    symmetric adjacency matrix, ``target_idx`` indexes the target nodes inside ``phi``,
    and ``scaling`` standardizes the ICAR so its marginal variance is ~1.
    """
    nodes = list(TARGET_UFS) + ["ES"]
    nidx = {u: i for i, u in enumerate(nodes)}
    n = len(nodes)
    W = np.zeros((n, n), dtype=np.int64)
    for u in nodes:
        for v in ADJACENCY.get(u, []):
            if v in nidx:
                W[nidx[u], nidx[v]] = 1
                W[nidx[v], nidx[u]] = 1  # enforce symmetry
    # BYM2 scaling: geometric mean of the marginal variances of the constrained ICAR,
    # i.e. the diagonal of the (Moore-Penrose) pseudo-inverse of the graph Laplacian
    # (which equals the sum-to-zero-constrained generalised inverse for a connected graph).
    Q = np.diag(W.sum(axis=1)) - W
    Q_inv = np.linalg.pinv(Q)
    scaling = float(np.exp(np.mean(np.log(np.clip(np.diag(Q_inv), 1e-12, None)))))
    target_idx = np.arange(len(TARGET_UFS), dtype=np.int64)  # first len(TARGET_UFS) nodes
    return nodes, W, target_idx, scaling


# --------------------------------------------------------------------------- worker
# Runs in an isolated interpreter (no torch -> no OpenMP clash). Reads sufficient
# statistics + the adjacency graph, samples the BYM2-hierarchical posterior with NUTS,
# writes posterior draws of the fixed coefficients + per-region regime scale tau and
# residual scale sigma. Only the b0[s] baseline block differs from spatial_hier: a BYM2
# graph convolution (ICAR phi + iid theta) replaces the macroregion hierarchy.
_WORKER_SRC = r'''
import sys, json
import numpy as np
inbase, outfile = sys.argv[1], sys.argv[2]
d = np.load(inbase + ".npz")
cfg = json.load(open(inbase + ".json"))
A = d["A"]; bvec = d["b"]; cc = d["c"]; ncnt = d["ncnt"]
reg_of_state = d["reg_of_state"]; sea_reg = d["sea_reg"]
W = d["W"]; target_idx = d["target_idx"]
nStates = int(cfg["nStates"]); nR = int(cfg["nR"]); twoK = int(cfg["twoK"])
NS = int(cfg["NS"]); P = int(cfg["P"]); Pf = int(cfg["Pf"])
model_df = float(cfg["model_tail_df"]); scaling = float(cfg["scaling"])
import pymc as pm
import pytensor.tensor as pt
At = pt.as_tensor_variable(A); bt = pt.as_tensor_variable(bvec)
with pm.Model() as m:
    # --- BYM2 spatial convolution on the state baseline level ---------------
    mu0 = pm.Normal("mu0", 2.0, 3.0)
    rho = pm.Beta("rho", float(cfg["rho_a"]), float(cfg["rho_b"]))
    sigma_b0 = pm.HalfNormal("sigma_b0", float(cfg["sig_b0"]))
    phi = pm.ICAR("phi", W=W)                                # standardized ICAR, shape nNodes
    theta = pm.Normal("theta", 0, 1, shape=nStates)         # iid heterogeneity
    conv = pt.sqrt(1.0 - rho) * theta + pt.sqrt(rho / scaling) * phi[target_idx]
    b0_s = mu0 + sigma_b0 * conv
    # --- region-varying Fourier seasonal -----------------------------------
    mu_seas = pm.Normal("mu_seas", 0, 1, shape=twoK)
    sig_sr = pm.HalfNormal("sig_sr", 0.5); z_sr = pm.Normal("z_sr", 0, 1, shape=(nR, twoK))
    Bseas = (mu_seas[None, :] + sig_sr * z_sr).reshape((nR * twoK,))
    # --- regularised trend + pre-season slopes -----------------------------
    mu_tr = pm.Normal("mu_tr", 0, 0.3); sig_tr = pm.HalfNormal("sig_tr", 0.2)
    z_tr = pm.Normal("z_tr", 0, 1, shape=nR); trend_r = mu_tr + sig_tr * z_tr
    mu_pre = pm.Normal("mu_pre", 0.2, 0.4); sig_pre = pm.HalfNormal("sig_pre", 0.3)
    z_pre = pm.Normal("z_pre", 0, 1, shape=nR); bpre_r = mu_pre + sig_pre * z_pre
    bnb = pm.Normal("bnb", 0, 0.3); brg = pm.Normal("brg", 0, 0.3)
    # --- heavy-tailed between-season regime effect -------------------------
    log_tau_mu = pm.Normal("log_tau_mu", np.log(0.45), 0.4); sig_taur = pm.HalfNormal("sig_taur", 0.4)
    z_taur = pm.Normal("z_taur", 0, 1, shape=nR)
    tau_r = pm.Deterministic("tau_r", pt.exp(log_tau_mu + sig_taur * z_taur))
    u_raw = pm.StudentT("u_raw", nu=model_df, mu=0, sigma=1, shape=NS)
    u_sea = tau_r[sea_reg] * u_raw
    # --- per-region residual scale -----------------------------------------
    log_s_mu = pm.Normal("log_s_mu", np.log(0.5), 0.4); sig_s_r = pm.HalfNormal("sig_s_r", 0.3)
    z_s = pm.Normal("z_s", 0, 1, shape=nR)
    sigma_r = pm.Deterministic("sigma_r", pt.exp(log_s_mu + sig_s_r * z_s))
    # --- linear-Gaussian likelihood via per-region sufficient statistics ----
    beta = pt.concatenate([b0_s, Bseas, trend_r, bpre_r, pt.stack([bnb]), pt.stack([brg]), u_sea])
    Ab = pt.batched_dot(At, pt.tile(beta[None, :], (nR, 1)))
    quad = (Ab * beta[None, :]).sum(axis=1)
    lin = (bt * beta[None, :]).sum(axis=1)
    rss = pt.as_tensor_variable(cc) - 2.0 * lin + quad
    inv2s2 = 1.0 / (2.0 * sigma_r ** 2)
    pm.Potential("lik", pt.sum(-inv2s2 * rss - pt.as_tensor_variable(ncnt) * pt.log(sigma_r)))
    pm.Deterministic("beta_fixed", beta[:Pf])
    idata = pm.sample(draws=int(cfg["draws"]), tune=int(cfg["tune"]), chains=int(cfg["chains"]),
                      cores=1, target_accept=float(cfg["target_accept"]),
                      random_seed=int(cfg["seed"]), progressbar=False,
                      compute_convergence_checks=False)
post = idata.posterior
def fl(n):
    a = post[n].values
    return a.reshape((-1,) + a.shape[2:])
np.savez(outfile, beta=fl("beta_fixed").astype(np.float32),
         tau=fl("tau_r").astype(np.float32), sigma=fl("sigma_r").astype(np.float32))
'''


class SpatialCAR(ForecastModel):
    name = "spatial_car"

    # ---- structure ----------------------------------------------------------
    K = 3                 # Fourier harmonic pairs of the annual cycle
    START_YEAR = 2010     # earliest season-year of training rows
    MODEL_TAIL_DF = 3.0   # Student-t dof of the in-model between-season effect

    # ---- BYM2 spatial prior -------------------------------------------------
    RHO_A = 1.0           # Beta(a, b) prior on the BYM2 mixing fraction rho
    RHO_B = 1.0           #   (1,1) = flat; lets the data choose graph vs iid pooling
    SIG_B0 = 1.5          # HalfNormal sd of the total baseline-level scale sigma_b0

    # ---- sampler ------------------------------------------------------------
    DRAWS = 400
    TUNE = 400
    CHAINS = 2
    TARGET_ACCEPT = 0.95
    SEED = 12345

    # ---- predictive (calm-sharp body + honest heavy upper tail) -------------
    MED_PULL = 0.70       # mean-reversion of the pre-season anomaly (use 1-MED_PULL of it)
    SIGMA_SCALE = 0.90    # multiplier on the per-region residual log-sd (body)
    SIGMA_CAP = 0.42      # cap on the body log-sd (calm sharpness)
    POS_GROWTH = 0.40     # extra body width at the season crest vs the shoulders
    PRED_TAIL_DF = 2.6    # Student-t dof of the predictive regime draw (heavy upper tail)
    TAU_FLOOR = 0.25      # floor on the per-region regime scale (structural outbreak tail)
    UP_SCALE = 1.5        # one-sided stretch of the upper (positive) regime draw
    OVERSAMP = 8          # predictive draws per posterior sample
    SIGMA_FLOOR_LOG = 0.35  # log-sd floor for the climatology fallback

    def __init__(self, **overrides):
        for k, v in overrides.items():
            setattr(self, k.upper() if hasattr(type(self), k.upper()) else k, v)

    # ---------------------------------------------------------------- helpers
    def _harm(self, woy: np.ndarray) -> np.ndarray:
        woy = np.asarray(woy, float)
        cols = []
        for k in range(1, self.K + 1):
            ang = 2.0 * np.pi * k * woy / _PERIOD
            cols += [np.sin(ang), np.cos(ang)]
        return np.column_stack(cols)

    def _preseason_levels(self, panel, cutoff: int) -> dict[tuple[str, int], float]:
        """{(uf, year): EW10-25 log1p-incidence}, leakage-safe (only weeks <= cutoff)."""
        df = panel.df
        woy = df["epiweek"].to_numpy() % 100
        yr = df["epiweek"].to_numpy() // 100
        mask = (woy >= 10) & (woy <= 25) & (df["epiweek"].to_numpy() <= cutoff) & df["casos"].notna().to_numpy()
        sub = df.loc[mask, ["uf", "casos", "population"]].copy()
        sub["year"] = yr[mask]
        out: dict[tuple[str, int], float] = {}
        for (uf, y), g in sub.groupby(["uf", "year"]):
            pop = max(float(g["population"].mean()), 1.0)
            out[(uf, int(y))] = float(np.log1p(g["casos"].sum() / pop * 1e5))
        return out

    def _pre_triplet(self, lvl, fb, uf, year):
        """(own, neighbour-mean, region-mean) pre-season level for (uf, year), nan-safe."""
        own = lvl.get((uf, year), np.nan)
        if not np.isfinite(own):
            own = fb.get(uf, 0.0)
        nb = [lvl.get((n, year), np.nan) for n in ADJACENCY.get(uf, [])]
        nb = [v for v in nb if np.isfinite(v)]
        nbr = float(np.mean(nb)) if nb else own
        rg = [lvl.get((x, year), np.nan) for x in TARGET_UFS if MACROREGION[x] == MACROREGION[uf]]
        rg = [v for v in rg if np.isfinite(v)]
        reg = float(np.mean(rg)) if rg else own
        return own, nbr, reg

    # ------------------------------------------------------------- forecast
    def forecast(self, panel, season, ufs: list[str]) -> pd.DataFrame:
        try:
            built = self._build(panel, season, ufs)
            post = self._sample(built)
            if post is None:
                raise RuntimeError("sampler returned no posterior")
            return self._predict(built, post, ufs)
        except Exception:
            return self._fallback(panel, season, ufs)

    # ------------------------------------------------------- design + suff stats
    def _build(self, panel, season, ufs: list[str]) -> dict:
        states = list(TARGET_UFS)
        SID = {u: i for i, u in enumerate(states)}
        reg_of_state = np.array([_RID[MACROREGION[u]] for u in states])
        nStates = len(states)
        twoK = 2 * self.K
        cutoff = season.cutoff
        _nodes, W, target_idx, scaling = _build_graph()
        lvl = self._preseason_levels(panel, cutoff)
        years = sorted({y for (_, y) in lvl})
        fb = {u: float(np.nanmean([lvl.get((u, y), np.nan) for y in years]))
              if any((u, y) in lvl for y in years) else 0.0 for u in states}

        # ---- training rows (all states, leakage-safe) ----
        rows = []
        for u in states:
            h = panel.history(u, season)
            h = h[(h["season_year"] >= self.START_YEAR) & (h["casos"].notna())]
            for r in h.itertuples():
                rows.append((u, int(r.season_year), int(r.epiweek % 100), float(r.casos), float(r.population)))
        tr = pd.DataFrame(rows, columns=["uf", "sy", "woy", "casos", "pop"])
        inc = tr["casos"].to_numpy(float) / np.clip(tr["pop"].to_numpy(float), 1.0, None) * 1e5
        y = np.log1p(np.clip(inc, 0, None))
        sy_mean, sy_std = float(tr["sy"].mean()), float(tr["sy"].std() or 1.0)
        tnorm = (tr["sy"].to_numpy(float) - sy_mean) / sy_std
        trip = np.array([self._pre_triplet(lvl, fb, u, yy) for u, yy in zip(tr["uf"], tr["sy"])])
        pm_ = trip.mean(axis=0)
        ps_ = np.where(trip.std(axis=0) > 0, trip.std(axis=0), 1.0)
        trip_s = (trip - pm_) / ps_
        s_i = tr["uf"].map(SID).to_numpy()
        r_i = np.array([_RID[MACROREGION[u]] for u in tr["uf"]])
        sea_key = list(zip(r_i.tolist(), tr["sy"].tolist()))
        keys = sorted(set(sea_key))
        SKID = {k: i for i, k in enumerate(keys)}
        sea_i = np.array([SKID[k] for k in sea_key])
        sea_reg = np.array([k[0] for k in keys])
        NS = len(keys)
        Htr = self._harm(tr["woy"].to_numpy())

        n = len(tr)
        Pf = nStates + _NR * twoK + _NR + _NR + 1 + 1  # b0_s, region seasonal, trend, pre_own, bnb, brg
        P = Pf + NS
        X = np.zeros((n, P))
        idx = np.arange(n)
        X[idx, s_i] = 1.0
        off = nStates
        for j in range(twoK):
            X[idx, off + r_i * twoK + j] = Htr[:, j]
        off += _NR * twoK
        X[idx, off + r_i] = tnorm; off += _NR
        X[idx, off + r_i] = trip_s[:, 0]; off += _NR        # own pre-season (region coef)
        X[:, off] = trip_s[:, 1]; off += 1                   # neighbour pre-season (global)
        X[:, off] = trip_s[:, 2]; off += 1                   # region pre-season (global)
        X[idx, Pf + sea_i] = 1.0                             # region-season dummies

        A = np.zeros((_NR, P, P)); b = np.zeros((_NR, P)); c = np.zeros(_NR); ncnt = np.zeros(_NR)
        for ri in range(_NR):
            m = r_i == ri
            Xr = X[m]; yr = y[m]
            A[ri] = Xr.T @ Xr; b[ri] = Xr.T @ yr; c[ri] = float(yr @ yr); ncnt[ri] = int(m.sum())

        # ---- target rows ----
        Y = season.start_year
        trg = []
        for u in ufs:
            for r in panel.target(u, season).itertuples():
                trg.append((u, int(r.epiweek % 100), float(r.population), pd.Timestamp(r.date)))
        tg = pd.DataFrame(trg, columns=["uf", "woy", "pop", "date"])
        tg_tnorm = (Y - sy_mean) / sy_std
        ttrip = np.array([self._pre_triplet(lvl, fb, u, Y) for u in tg["uf"]])
        ttrip_s = (ttrip - pm_) / ps_
        tg_s = tg["uf"].map(SID).to_numpy()
        tg_r = np.array([_RID[MACROREGION[u]] for u in tg["uf"]])
        Htg = self._harm(tg["woy"].to_numpy())

        return dict(A=A, b=b, c=c, ncnt=ncnt, reg_of_state=reg_of_state, sea_reg=sea_reg,
                    W=W, target_idx=target_idx, scaling=scaling,
                    nStates=nStates, twoK=twoK, NS=NS, P=P, Pf=Pf,
                    tg=tg, tg_tnorm=tg_tnorm, ttrip_s=ttrip_s, tg_s=tg_s, tg_r=tg_r, Htg=Htg)

    # ------------------------------------------------------- subprocess sampling
    def _sample(self, B: dict):
        cfg = dict(nStates=B["nStates"], nR=_NR, twoK=B["twoK"], NS=B["NS"], P=B["P"], Pf=B["Pf"],
                   model_tail_df=self.MODEL_TAIL_DF, scaling=B["scaling"],
                   rho_a=self.RHO_A, rho_b=self.RHO_B, sig_b0=self.SIG_B0,
                   draws=self.DRAWS, tune=self.TUNE, chains=self.CHAINS,
                   target_accept=self.TARGET_ACCEPT, seed=self.SEED)
        tmp = tempfile.mkdtemp(prefix="spcar_")
        inbase = os.path.join(tmp, "in"); outfile = os.path.join(tmp, "out.npz"); worker = os.path.join(tmp, "w.py")
        try:
            np.savez(inbase + ".npz", A=B["A"].astype(np.float64), b=B["b"].astype(np.float64),
                     c=B["c"].astype(np.float64), ncnt=B["ncnt"].astype(np.float64),
                     reg_of_state=B["reg_of_state"].astype(np.int64), sea_reg=B["sea_reg"].astype(np.int64),
                     W=B["W"].astype(np.int64), target_idx=B["target_idx"].astype(np.int64))
            with open(inbase + ".json", "w") as fh:
                json.dump(cfg, fh)
            with open(worker, "w") as fh:
                fh.write(_WORKER_SRC)
            env = dict(os.environ)
            env.pop("PYTHONWARNINGS", None)
            env.setdefault("OMP_NUM_THREADS", "2")
            env.setdefault("MKL_NUM_THREADS", "2")
            env["PYTENSOR_FLAGS"] = env.get("PYTENSOR_FLAGS", "") + ",compile__timeout=600"
            r = subprocess.run([sys.executable, worker, inbase, outfile],
                               capture_output=True, text=True, env=env, timeout=1200)
            if r.returncode != 0 or not os.path.exists(outfile):
                raise RuntimeError(f"sampler subprocess failed (rc={r.returncode}): {r.stderr[-800:]}")
            d = np.load(outfile)
            return dict(beta=d["beta"].astype(float), tau=d["tau"].astype(float), sigma=d["sigma"].astype(float))
        finally:
            for p in (inbase + ".npz", inbase + ".json", outfile, worker):
                try:
                    os.remove(p)
                except OSError:
                    pass
            try:
                os.rmdir(tmp)
            except OSError:
                pass

    # ----------------------------------------------------------- posterior pred
    def _predict(self, B: dict, post: dict, ufs: list[str]) -> pd.DataFrame:
        tg = B["tg"]; Htg = B["Htg"]; nStates = B["nStates"]; twoK = B["twoK"]; Pf = B["Pf"]
        sidx = B["tg_s"]; ridx = B["tg_r"]
        beta = post["beta"]; S = beta.shape[0]
        tau = np.maximum(post["tau"], self.TAU_FLOOR); sigma = post["sigma"]
        n = len(tg)

        # fixed-effect design for the target (region-season dummies absent = future regime
        # unknown); the pre-season anomaly is damped by (1 - MED_PULL).
        Xt = np.zeros((n, Pf)); idx = np.arange(n)
        Xt[idx, sidx] = 1.0
        off = nStates
        for j in range(twoK):
            Xt[idx, off + ridx * twoK + j] = Htg[:, j]
        off += _NR * twoK
        Xt[idx, off + ridx] = B["tg_tnorm"]; off += _NR
        damp = 1.0 - self.MED_PULL
        Xt[idx, off + ridx] = B["ttrip_s"][:, 0] * damp; off += _NR
        Xt[:, off] = B["ttrip_s"][:, 1] * damp; off += 1
        Xt[:, off] = B["ttrip_s"][:, 2] * damp; off += 1
        center = beta @ Xt.T  # (S, n)

        pos = np.where(tg["woy"].to_numpy() >= 41, tg["woy"].to_numpy() - 41,
                       tg["woy"].to_numpy() + 12).astype(float) / 52.0
        grow = np.sqrt(1.0 + self.POS_GROWTH * pos)
        sig_body = np.minimum(sigma * self.SIGMA_SCALE, self.SIGMA_CAP)  # (S, nR)
        popw = tg["pop"].to_numpy(float) / 1e5
        rng = np.random.default_rng(self.SEED + 7)
        draws = np.empty((S * self.OVERSAMP, n))
        for o in range(self.OVERSAMP):
            noise = rng.standard_normal((S, n)) * sig_body[:, ridx] * grow[None, :]
            td = rng.standard_t(self.PRED_TAIL_DF, size=(S, _NR))
            eps = td * tau
            eps = np.where(eps > 0, eps * self.UP_SCALE, eps)
            ylog = center + noise + eps[:, ridx]
            draws[o * S:(o + 1) * S, :] = np.expm1(np.clip(ylog, 0.0, 9.0)) * popw[None, :]

        frames = []
        for u in ufs:
            m = (tg["uf"] == u).to_numpy()
            cols = np.where(m)[0]
            q = {ql: np.array([np.quantile(draws[:, i], ql) for i in cols]) for ql in QUANTILE_LEVELS}
            f = quantile_frame(tg.loc[m, "date"], q)
            f.insert(0, "uf", u)
            frames.append(f)
        return pd.concat(frames, ignore_index=True)

    # ------------------------------------------------------------- fallback
    def _fallback(self, panel, season, ufs: list[str]) -> pd.DataFrame:
        frames = []
        for uf in ufs:
            hist = panel.history(uf, season)
            tgt = panel.target(uf, season)
            cases = hist["casos"].to_numpy(float)
            woy_h = (hist["epiweek"].to_numpy() % 100).astype(int)
            by = {int(w): cases[woy_h == w] for w in np.unique(woy_h)}
            allc = np.log1p(np.clip(cases, 0, None)) if len(cases) else np.array([0.0])
            centers, sig_lo, sig_hi = [], [], []
            for woy in (tgt["epiweek"].to_numpy() % 100).astype(int):
                pool = []
                for dd in range(-2, 3):
                    w = ((woy - 1 + dd) % 53) + 1
                    if w in by:
                        pool.append(by[w])
                pool = np.concatenate(pool) if pool else cases
                lg = np.log1p(np.clip(pool, 0, None)) if len(pool) else allc
                centers.append(float(np.median(lg)))
                s = max(float(np.std(lg)), self.SIGMA_FLOOR_LOG)
                sig_lo.append(s); sig_hi.append(s * 1.8)  # heavier upper tail
            centers = np.array(centers); sig_lo = np.array(sig_lo); sig_hi = np.array(sig_hi)
            q = {}
            for ql in QUANTILE_LEVELS:
                z = norm.ppf(ql)
                q[ql] = np.expm1(centers + z * np.where(z >= 0, sig_hi, sig_lo))
            q[0.5] = np.expm1(centers)
            f = quantile_frame(tgt["date"], q)
            f.insert(0, "uf", uf)
            frames.append(f)
        return pd.concat(frames, ignore_index=True)
