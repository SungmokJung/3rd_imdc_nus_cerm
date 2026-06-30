"""Chronos-2 *fine-tuned* foundation-model forecaster (leakage-safe, per season).

Unlike the zero-shot Chronos-Bolt model (`chronos`), this fine-tunes a copy of the
Amazon **Chronos-2** model (`amazon/chronos-2`, 119.5M params, the only released
variant) on the dengue panel itself before forecasting. Foundation models are strong
zero-shot but the dengue seasonal swing / reporting regime is idiosyncratic; a short
fine-tune on the 26 state series lets the model lock onto Brazil's EW41->EW40 dengue
shape.

Leakage (critical): a season starting in year Y may use data only through EW25 of Y.
So we fine-tune a SEPARATE model per validation season, on ONLY that season's data
<= EW25(Y), across all 26 states, then predict that whole season at once (the bridge
EW26(Y) .. EW40(Y+1), keeping the target weeks EW41 .. EW40). Each fine-tuned
checkpoint is cached under ``outputs/chronos2_finetune/`` (``save_pretrained``) so
re-runs are fast. Set ``REUSE_EARLIEST=True`` to fine-tune once on the earliest
cutoff and reuse it for every season (cheaper, still leakage-safe because each
season is still *predicted* from its own observed context <= its cutoff, but the
fine-tune is not adapted to later regimes -- noted as a slight approximation).

Like the Bolt model we work in **log1p** space (dengue counts are right-skewed and
span orders of magnitude; log space lets the model track the swing far better).
Chronos-2's native quantile grid is ``[0.01, 0.05, ..., 0.95, 0.99]`` which *covers*
all nine challenge levels (incl. the outer 0.025/0.975), so we request them directly
and interpolate -- no tail-extrapolation hack is needed. We keep two small log-space
calibration knobs: ``WIDTH_SCALE`` (global interval width around the median) and
``TAIL_INFLATE`` (extra widening of the UPPER tail only, for dengue's right-skewed
outbreak risk -- the only honest lever on the unforecastable 2023-24 season).

If torch/chronos fail to load, or the model download/fit fails, the module simply
does not register (recorded in ``models.LOAD_ERRORS``); nothing else is affected.
"""

from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
import torch
from epiweeks import Week

from ..config import OUTPUT_DIR, QUANTILE_LEVELS, TARGET_UFS
from ..splits import VALIDATION
from .base import PREDICTION_COLUMNS, ForecastModel, enforce, quantile_frame

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_CHALLENGE_Q = list(QUANTILE_LEVELS)  # 0.025 .. 0.975 (9 levels), all within [0.01, 0.99]


def _horizon(cutoff: int, target_ews: list[int]) -> tuple[int, dict[int, int]]:
    """Steps from the week after ``cutoff`` to the last target week, + epiweek->index map."""
    y, w = divmod(int(cutoff), 100)
    cur = Week(y, w, system="CDC") + 1
    ly, lw = divmod(int(max(target_ews)), 100)
    end = Week(ly, lw, system="CDC")
    seq: list[int] = []
    while cur <= end:
        seq.append(cur.year * 100 + cur.week)
        cur += 1
    return len(seq), {e: i for i, e in enumerate(seq)}


class Chronos2FineTune(ForecastModel):
    """Per-season fine-tuned Chronos-2 forecaster (whole-season, leakage-safe)."""

    name = "chronos2_finetune"

    # --- foundation model ---
    MODEL_ID = "amazon/chronos-2"
    LOG_SPACE = True
    MIN_CONTEXT = 8

    # --- fine-tune recipe (bounded; chosen by a leakage-safe sweep over the 4 seasons) ---
    # A GENTLE full fine-tune (low LR, few steps) is essential: an aggressive fine-tune
    # (e.g. lr 1e-5, 200 steps) over-sharpens and destroys the foundation model's honest
    # heavy tail -- it collapses the 2023-24 outbreak coverage (cov95 0.90 -> 0.59, WIS
    # 2508 -> 4265). At lr 5e-6 / 100 steps the model gains real calm-season skill while
    # keeping a near-zero-shot tail on the unforecastable outbreak.
    FINETUNE = True
    FINETUNE_MODE = "full"     # "full" | "lora" (lora over-sharpened badly here)
    NUM_STEPS = 100
    LEARNING_RATE = 5e-6
    BATCH_SIZE = 16
    CONTEXT_LENGTH = None      # None -> model default (2048; covers full history)
    REUSE_EARLIEST = False     # True -> fit once on earliest cutoff, reuse (slight approx.)
    SEED = 0
    CACHE = True               # save/load fine-tuned checkpoints under outputs/

    # --- log-space calibration knobs ---
    # The fine-tuned model is mildly OVER-dispersed on the calm seasons, so a small global
    # sharpening (WIDTH_SCALE < 1) lowers WIS there; the optimum is flat over 0.80-0.90.
    # TAIL_INFLATE widens ONLY the upper tail, but in log space that explodes the giant
    # outbreak quantiles (dispersion penalty >> coverage gain), so it is left at 1.0.
    WIDTH_SCALE = 0.90         # stretch all intervals around the median (log space)
    TAIL_INFLATE = 1.0         # extra widening of the UPPER tail only (>=1)

    # Devices: fine-tune on MPS (fast), but PREDICT on CPU. The MPS forward pass is
    # non-deterministic (~5-7% run-to-run WIS noise), so the headline number is only
    # reproducible if prediction runs on CPU. Fit-time MPS non-determinism is harmless
    # because the fitted weights are frozen into the cached checkpoint.
    PREDICT_DEVICE = "cpu"
    FIT_DEVICE = None          # None -> mps if available else cpu

    _BASE: dict[str, object] = {}      # device -> base pipeline (load once each)
    _FT_CACHE: dict[str, object] = {}  # ckpt tag -> predict pipeline (on PREDICT_DEVICE)

    def __init__(self, **overrides):
        for k, v in overrides.items():
            setattr(self, k.upper() if hasattr(type(self), k.upper()) else k, v)
        self.fit_seconds: dict[int, float] = {}

    # ------------------------------------------------------------------ pipeline
    @classmethod
    def _fit_device(cls) -> str:
        return cls.FIT_DEVICE or ("mps" if torch.backends.mps.is_available() else "cpu")

    @classmethod
    def _base(cls, device: str):
        if device not in cls._BASE:
            from chronos import Chronos2Pipeline

            cls._BASE[device] = Chronos2Pipeline.from_pretrained(cls.MODEL_ID, device_map=device)
        return cls._BASE[device]

    def _ckpt_dir(self, cutoff: int):
        tag = f"{self.FINETUNE_MODE}_s{self.NUM_STEPS}_lr{self.LEARNING_RATE:g}_cut{cutoff}"
        return OUTPUT_DIR / "chronos2_finetune" / tag

    def _series_inputs(self, panel, season, ufs):
        """Per-state context arrays (log1p cases) <= the season cutoff, leakage-safe."""
        inputs, used = [], []
        for uf in ufs:
            h = panel.history(uf, season)
            ctx = h["casos"].to_numpy("float32")
            if ctx.size >= self.MIN_CONTEXT and np.isfinite(ctx).all():
                if self.LOG_SPACE:
                    ctx = np.log1p(np.clip(ctx, 0.0, None)).astype("float32")
                inputs.append(ctx)
                used.append(uf)
        return inputs, used

    def _ensure_ckpt(self, panel, fit_season):
        """Fine-tune (on FIT_DEVICE) and save a checkpoint for ``fit_season`` if missing."""
        cutoff = int(fit_season.cutoff)
        ckpt = self._ckpt_dir(cutoff)
        if self.CACHE and (ckpt / "config.json").exists():
            return ckpt
        base = self._base(self._fit_device())
        inputs, _ = self._series_inputs(panel, fit_season, TARGET_UFS)
        H, _ = _horizon(cutoff, fit_season.target_epiweeks())
        torch.manual_seed(self.SEED)
        kw = dict(
            prediction_length=H,
            finetune_mode=self.FINETUNE_MODE,
            num_steps=self.NUM_STEPS,
            learning_rate=self.LEARNING_RATE,
            batch_size=self.BATCH_SIZE,
            remove_printer_callback=True,
        )
        if self.CONTEXT_LENGTH is not None:
            kw["context_length"] = self.CONTEXT_LENGTH
        kw["output_dir"] = OUTPUT_DIR / "chronos2_finetune" / "_trainer"  # keep logs out of repo root
        t0 = time.time()
        pipe = base.fit(inputs, **kw)
        self.fit_seconds[cutoff] = time.time() - t0
        ckpt.mkdir(parents=True, exist_ok=True)
        pipe.save_pretrained(str(ckpt))
        return ckpt

    def _predict_pipeline(self, panel, fit_season):
        """The pipeline used for forecasting, loaded on PREDICT_DEVICE (deterministic)."""
        if not self.FINETUNE:
            return self._base(self.PREDICT_DEVICE)
        ckpt = self._ensure_ckpt(panel, fit_season)
        key = str(ckpt)
        if key not in self._FT_CACHE:
            from chronos import Chronos2Pipeline

            self._FT_CACHE[key] = Chronos2Pipeline.from_pretrained(
                str(ckpt), device_map=self.PREDICT_DEVICE)
        return self._FT_CACHE[key]

    # ------------------------------------------------------------------ predict
    def _calibrate(self, q9: np.ndarray) -> dict[float, np.ndarray]:
        """q9: (H, 9) model quantiles (case space). Width/upper-tail calibrate in log space."""
        g = np.log1p(np.clip(q9, 0.0, None))               # (H, 9) log space
        g50 = g[:, _CHALLENGE_Q.index(0.5)]
        out: dict[float, np.ndarray] = {}
        for j, ql in enumerate(QUANTILE_LEVELS):
            d = g[:, j] - g50
            w = self.WIDTH_SCALE * (self.TAIL_INFLATE if ql > 0.5 else 1.0)
            out[ql] = np.expm1(g50 + w * d)
        out[0.5] = np.expm1(g50)
        return out

    def forecast(self, panel, season, ufs=None):
        ufs = ufs or TARGET_UFS
        fit_season = VALIDATION[0] if self.REUSE_EARLIEST else season
        pipe = self._predict_pipeline(panel, fit_season)

        H, idx = _horizon(season.cutoff, season.target_epiweeks())
        inputs, used = self._series_inputs(panel, season, ufs)

        preds: dict[str, np.ndarray] = {}
        if inputs:
            with torch.no_grad():
                q, _ = pipe.predict_quantiles(
                    [torch.tensor(x) for x in inputs],
                    prediction_length=H, quantile_levels=_CHALLENGE_Q,
                )
            for i, uf in enumerate(used):
                arr = q[i].cpu().numpy()           # (n_variates=1, H, 9)
                arr = arr[0] if arr.ndim == 3 else arr
                if self.LOG_SPACE:
                    arr = np.expm1(arr)
                preds[uf] = arr                     # (H, 9) case space

        frames = []
        for uf in ufs:
            tgt = panel.target(uf, season)
            rows = np.array([idx[int(e)] for e in tgt["epiweek"].to_numpy()])
            if uf in preds:
                q9 = preds[uf][rows]                # (n_targets, 9)
            else:
                q9 = np.zeros((len(tgt), 9), float)
            f = quantile_frame(tgt["date"], self._calibrate(q9))
            f.insert(0, "uf", uf)
            frames.append(f)

        out = pd.concat(frames, ignore_index=True)
        out[PREDICTION_COLUMNS] = enforce(out[PREDICTION_COLUMNS].to_numpy(float))
        return out
