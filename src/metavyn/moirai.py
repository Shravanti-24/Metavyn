"""Moirai as Metavyn's forecaster: a frozen pretrained model with a repair ladder.

Moirai (Salesforce, `uni2ts`) is a transformer already trained on billions of
time-series points. It is never retrained here. A repair adds or changes a small
part on top of it, and the *tier* decides which part is allowed to move:

===============  =============================================================
Tier             What may change
===============  =============================================================
``none``         nothing
``head``         the output layer, for the patch size in use
``lora``         small low-rank adapters on attention ``q_proj`` / ``v_proj``
``lora_replay``  the same adapters, trained on recent months mixed with
                 randomly drawn older months that were not flagged as unusual
``full``         every weight. Not a Metavyn tier; only for the comparison
                 policies (quarterly retrain, detect-then-rebuild)
===============  =============================================================

Repairs are local. The repaired weights are used only for the districts that
were flagged; every other district keeps getting the untouched model's forecast.
Nothing here knows which disaster or which health service it is looking at.

Needs the ``moirai`` extra: ``pip install -e ".[moirai]"``.
"""

from __future__ import annotations

import copy
import hashlib
import math
import time

import numpy as np
import torch
from peft import LoraConfig, inject_adapter_in_model
from torch.utils._pytree import tree_map
from uni2ts.common.torch_util import mask_fill, packed_attention_mask
from uni2ts.model.moirai import MoiraiModule

from .base import DEFAULT_QUANTILES, AdaptationResult, AdaptiveForecaster
from .features import FeatureBuilder, FeatureSpec
from .panel import Panel

DEFAULT_CHECKPOINT = "Salesforce/moirai-1.1-R-small"
TIERS = ("none", "head", "lora", "lora_replay", "full")
MIN_CONTEXT = 12  # months a training example needs behind it
WORST_SHARE = 0.25  # districts repaired when none is individually flagged


class MoiraiForecaster(AdaptiveForecaster):
    """One-month-ahead forecasts from Moirai, with tiered repair.

    Args:
        checkpoint: Hugging Face id or local folder. Ignored if ``module`` given.
        module: an already built ``MoiraiModule`` (it is copied, never changed).
        context: most recent months the model may look at.
        patch_size: months per token. 8 is the smallest Moirai supports and the
            only sensible one for histories this short.
        rank: LoRA rank.
        adapt_window: recent months a repair trains on.
        steps, batch_size: length of one repair.
        lr: learning rate per tier.
        anchor: pull back toward the pretrained weights during a repair.
        n_samples: draws used to read quantiles off the predicted distribution.
        z_threshold: how far a district must have moved to count as flagged.
        scope: ``"district"`` repairs only flagged districts, ``"all"`` repairs
            every district with the same weights.
    """

    name = "moirai"

    def __init__(
        self,
        checkpoint: str = DEFAULT_CHECKPOINT,
        module: MoiraiModule | None = None,
        context: int = 64,
        patch_size: int = 8,
        rank: int = 8,
        adapt_window: int = 12,
        steps: int = 30,
        batch_size: int = 128,
        lr: dict[str, float] | None = None,
        anchor: float = 1e-2,
        n_samples: int = 400,
        z_threshold: float = 1.5,
        scope: str = "district",
        seed: int = 0,
    ):
        if scope not in ("district", "all"):
            raise ValueError("scope must be 'district' or 'all'")
        if module is None:
            module = MoiraiModule.from_pretrained(checkpoint)
        if patch_size not in module.patch_sizes:
            raise ValueError(f"patch_size must be one of {module.patch_sizes}")
        self._config = dict(
            checkpoint=checkpoint, module=module, context=context, patch_size=patch_size,
            rank=rank, adapt_window=adapt_window, steps=steps, batch_size=batch_size,
            lr=lr, anchor=anchor, n_samples=n_samples,
            z_threshold=z_threshold, scope=scope, seed=seed,
        )
        self.pretrained = module
        self.context = context
        self.patch_size = patch_size
        self.rank = rank
        self.adapt_window = adapt_window
        self.steps = steps
        self.batch_size = batch_size
        # Picked on Tamil Nadu HMIS months before Nov 2015, with pretend shocks in
        # districts the main test does not use. Stronger settings did more harm.
        self.lr = {"head": 1e-4, "lora": 1e-4, "lora_replay": 1e-4, "full": 1e-6, **(lr or {})}
        self.anchor = anchor
        self.n_samples = n_samples
        self.z_threshold = z_threshold
        self.scope = scope
        self.seed = seed
        self.builder = FeatureBuilder(FeatureSpec(exog_names=()))
        self._reset()

    def clone(self) -> "MoiraiForecaster":
        """An unrepaired copy with the same configuration."""
        return MoiraiForecaster(**self._config)

    def _reset(self) -> None:
        for p in self.pretrained.parameters():
            p.requires_grad_(False)
        self.pretrained.eval()
        self.repaired: MoiraiModule | None = None
        self.repaired_mask: np.ndarray | None = None
        self.unusual_months: set[int] = set()
        self.version = "pretrained"
        self._n_repairs = 0
        self._cache: dict[tuple[int, str], np.ndarray] = {}

    # ---------------------------------------------------------------- inputs

    def fit(self, panel: Panel, end: int) -> None:
        """Nothing is trained: the pretrained model is used as it comes."""
        # The drift detector watches the panel's drivers too, whatever they are.
        self.builder = FeatureBuilder(FeatureSpec(exog_names=tuple(panel.exog)))
        self.builder.freeze_scale(panel, end)
        self._reset()

    def _batch(
        self,
        panel: Panel,
        series: np.ndarray,
        origins: np.ndarray,
        known_until: int,
        blocks: int = 1,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        """Tokens for forecasting each series from its origin.

        Only months before an origin go into its context. Truth from the origin
        up to (not including) ``known_until`` is returned separately, as the
        training target. ``blocks`` is how many patches ahead to leave empty for
        the model to fill in.
        """
        p, width = self.patch_size, max(self.pretrained.patch_sizes)
        n_ctx = math.ceil(self.context / p)
        length = n_ctx * p
        channels = [panel.values, *panel.exog.values()]
        b = len(series)

        offsets = np.arange(-length, 0)
        rows = origins[:, None] + offsets[None, :]
        seen = rows >= np.maximum(0, origins - self.context)[:, None]
        safe = np.maximum(rows, 0)

        def tokens(a: np.ndarray, n: int) -> torch.Tensor:
            out = np.zeros((b, n, width), dtype=a.dtype)
            out[:, :, :p] = a.reshape(b, n, p)
            return torch.from_numpy(out)

        target, observed, variate = [], [], []
        for v, channel in enumerate(channels):
            values = channel[safe, series[:, None]]
            ok = seen & np.isfinite(values)
            target.append(tokens(np.where(ok, values, 0.0).astype(np.float32), n_ctx))
            observed.append(tokens(ok, n_ctx))
            variate += [v] * n_ctx
        # The months being forecast: empty tokens of the demand series.
        blank = torch.zeros(b, blocks, width)
        target.append(blank)
        observed.append(blank.bool())
        variate += [0] * blocks

        seq_target, seq_observed = torch.cat(target, 1), torch.cat(observed, 1)
        n_tok = seq_target.shape[1]
        prediction = torch.zeros(b, n_tok, dtype=torch.bool)
        prediction[:, -blocks:] = True
        ahead_ids = [n_ctx + i for i in range(blocks)]
        time_id = torch.tensor(list(range(n_ctx)) * len(channels) + ahead_ids)
        batch = {
            "target": seq_target,
            "observed_mask": seq_observed,
            # Tokens from before the series began get id 0, which Moirai ignores.
            "sample_id": (seq_observed.any(-1) | prediction).long(),
            "time_id": time_id.expand(b, -1),
            "variate_id": torch.tensor(variate).expand(b, -1),
            "prediction_mask": prediction,
            "patch_size": torch.full((b, n_tok), p),
        }

        ahead = origins[:, None] + np.arange(p * blocks)[None, :]
        known = ahead < min(known_until, panel.T)
        truth = panel.values[np.minimum(ahead, panel.T - 1), series[:, None]]
        known &= np.isfinite(truth)
        truth = np.where(known, truth, 0.0).astype(np.float32)
        return batch, torch.from_numpy(truth), torch.from_numpy(known)

    def _distribution(
        self, module: MoiraiModule, batch: dict[str, torch.Tensor], blocks: int = 1
    ):
        """``MoiraiModule.forward``, but decoding only the tokens being forecast.

        Same arithmetic as the library's forward pass (a test holds the two
        together); skipping the other tokens and the unused width of the output
        makes sampling and training far cheaper.
        """
        loc, scale = module.scaler(
            batch["target"],
            batch["observed_mask"] * ~batch["prediction_mask"].unsqueeze(-1),
            batch["sample_id"],
            batch["variate_id"],
        )
        reprs = module.in_proj((batch["target"] - loc) / scale, batch["patch_size"])
        reprs = mask_fill(reprs, batch["prediction_mask"], module.mask_encoding.weight)
        reprs = module.encoder(
            reprs,
            packed_attention_mask(batch["sample_id"]),
            time_id=batch["time_id"],
            var_id=batch["variate_id"],
        )
        params = module.param_proj(reprs[:, -blocks:], batch["patch_size"][:, -blocks:])
        params = tree_map(lambda x: x[:, :, : self.patch_size], params)
        return module.distr_output.distribution(params, loc=loc[:, -blocks:], scale=scale[:, -blocks:])

    # ------------------------------------------------------------ prediction

    @torch.no_grad()
    def _sample(self, module: MoiraiModule, panel: Panel, t: int, series: np.ndarray) -> np.ndarray:
        """``(n_samples, len(series))`` sorted draws for month ``t``."""
        batch, _, _ = self._batch(panel, series, np.full(len(series), t), t)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed + t)
            draws = self._distribution(module, batch).sample((self.n_samples,))
        return np.sort(np.maximum(draws[:, :, 0, 0].double().numpy(), 0.0), axis=0)

    @torch.no_grad()
    def predict_ahead(
        self,
        panel: Panel,
        t: int,
        horizon: int,
        quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
    ) -> np.ndarray:
        """Quantiles for months ``t .. t + horizon - 1``, using data before ``t``.

        The months are forecast in one go, not by feeding guesses back in.
        Months missing from the history (NaN) are hidden from the model, not
        filled in. Uses the untouched pretrained model, never a repaired one.

        Returns:
            ``(horizon, N, Q)`` non-negative forecasts.
        """
        blocks = math.ceil(horizon / self.patch_size)
        series = np.arange(panel.N)
        batch, _, _ = self._batch(panel, series, np.full(panel.N, t), t, blocks)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed + t)
            draws = self._distribution(self.pretrained, batch, blocks).sample((self.n_samples,))
        # (samples, series, block, month in block) -> (samples, month, series)
        draws = draws.double().numpy().reshape(self.n_samples, panel.N, -1)[:, :, :horizon]
        draws = np.maximum(draws, 0.0)
        return np.moveaxis(np.quantile(draws, quantiles, axis=0), (0, 1, 2), (2, 1, 0))

    def _draws(self, panel: Panel, t: int) -> np.ndarray:
        key = (t, self.version)
        if key not in self._cache:
            draws = self._sample(self.pretrained, panel, t, np.arange(panel.N))
            if self.repaired is not None:
                idx = np.flatnonzero(self.repaired_mask)
                draws[:, idx] = self._sample(self.repaired, panel, t, idx)
            self._cache = {key: draws}
        return self._cache[key]

    def predict(self, panel: Panel, t: int) -> np.ndarray:
        return np.median(self._draws(panel, t), axis=0)

    def _predict_log(self, panel: Panel, t: int) -> np.ndarray:
        return np.log1p(self.predict(panel, t))

    def predict_quantiles(
        self, panel: Panel, t: int, quantiles: tuple[float, ...] = DEFAULT_QUANTILES
    ) -> np.ndarray:
        """Quantiles of Moirai's own predicted distribution."""
        return np.quantile(self._draws(panel, t), quantiles, axis=0).T

    def observe(self, panel: Panel, t: int) -> None:
        """Nothing to record: uncertainty comes from the model itself."""

    # ---------------------------------------------------------------- repair

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.pretrained.parameters())

    def _start_repair(self) -> MoiraiModule:
        if self.repaired is None:
            module = copy.deepcopy(self.pretrained)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.seed)
                inject_adapter_in_model(
                    LoraConfig(
                        r=self.rank, lora_alpha=2 * self.rank,
                        target_modules=["q_proj", "v_proj"],
                    ),
                    module,
                )
            module.eval()  # no dropout: a repair must be repeatable
            self.repaired = module
        return self.repaired

    def _trainable(self, module: MoiraiModule, tier: str) -> list[torch.nn.Parameter]:
        chosen = []
        for name, p in module.named_parameters():
            if tier == "head":
                on = name.startswith("param_proj.")
            elif tier == "full":
                on = ".lora_" not in name
            else:
                on = ".lora_" in name
            p.requires_grad_(on)
            if on:
                chosen.append(p)
        return chosen

    def _scope(
        self, panel: Panel, affected: np.ndarray | None, series_z: np.ndarray | None
    ) -> np.ndarray:
        """Which series this repair is for: whole districts, never single series."""
        if self.scope == "all":
            return np.ones(panel.N, dtype=bool)
        if series_z is None:
            # Districts were chosen by their own scores, or no choice was made.
            chosen = affected is not None and affected.any()
            return affected.copy() if chosen else np.ones(panel.N, dtype=bool)
        district = np.array([k.district for k in panel.series])
        names = np.array(panel.districts())
        moved = np.array([series_z[district == d].mean() for d in names])
        hit = moved >= self.z_threshold
        if not hit.any():
            # The score is raised by the worst quarter as a group, so repair them.
            hit = moved >= np.sort(moved)[-max(1, round(WORST_SHARE * len(names)))]
        return np.isin(district, names[hit])

    def adapt(
        self,
        panel: Panel,
        t: int,
        tier: str,
        affected: np.ndarray | None = None,
        series_z: np.ndarray | None = None,
    ) -> AdaptationResult:
        """Repair at depth ``tier``, using data up to and including month ``t``.

        ``series_z`` says how far each series has moved lately; whole districts
        are picked from it. Without it, ``affected`` says which to repair.
        """
        if tier not in TIERS:
            raise ValueError(f"unknown tier {tier!r}, expected one of {TIERS}")
        if tier == "none":
            return AdaptationResult("none", 0, 0.0)
        started = time.perf_counter()
        recent = np.arange(max(MIN_CONTEXT, t + 1 - self.adapt_window), t + 1)
        if recent.size == 0:
            return AdaptationResult("none", 0, 0.0, "not enough history to repair on")
        self.unusual_months.add(t)
        module = self._start_repair()
        params = self._trainable(module, tier)
        # Weights that existed before are anchored to their pretrained values;
        # adapters have none, so theirs is zero (no change to the model).
        anchors = [
            torch.zeros_like(p) if tier.startswith("lora") else p0.detach()
            for p, p0 in zip(params, self._pretrained_twins(module, tier))
        ]
        scope = self._scope(panel, affected, series_z)
        mask = scope if self.repaired_mask is None else (self.repaired_mask | scope)

        rng = np.random.default_rng((self.seed, t))
        columns = np.flatnonzero(scope)
        older = np.array(
            [m for m in range(MIN_CONTEXT, recent[0]) if m not in self.unusual_months], dtype=int
        )

        opt = torch.optim.Adam(params, lr=self.lr[tier])
        written = [torch.zeros_like(p, dtype=torch.bool) for p in params]
        for _ in range(self.steps):
            origins = rng.choice(recent, self.batch_size)
            if tier == "lora_replay" and older.size:
                half = self.batch_size // 2
                origins[:half] = rng.choice(older, half)
            series = rng.choice(columns, self.batch_size)
            batch, truth, known = self._batch(panel, series, origins, t + 1)
            distr = self._distribution(module, batch)
            nll = -distr.log_prob(truth[:, None, :])
            loss = (nll[:, 0] * known).sum() / known.sum()
            loss = loss + self.anchor * sum(((p - a) ** 2).sum() for p, a in zip(params, anchors))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            for w, p in zip(written, params):
                w |= p.grad != 0
            opt.step()
        for p in module.parameters():
            p.requires_grad_(False)

        self.repaired_mask = mask
        self._n_repairs += 1
        self.version = self._fingerprint(module)
        return AdaptationResult(
            tier,
            int(sum(w.sum() for w in written)),
            time.perf_counter() - started,
            f"trained on the last {recent.size} months"
            + (f" plus {older.size} older normal months" if tier == "lora_replay" else ""),
            tuple(dict.fromkeys(panel.series[j].district for j in columns)),
        )

    def _pretrained_twins(self, module: MoiraiModule, tier: str) -> list[torch.Tensor]:
        original = dict(self.pretrained.named_parameters())
        return [
            p if ".lora_" in name else original[name.replace(".base_layer", "")]
            for name, p in module.named_parameters()
            if p.requires_grad
        ]

    def _fingerprint(self, module: MoiraiModule) -> str:
        """Short id of the exact repaired weights, for the decision log."""
        h = hashlib.sha256(self.repaired_mask.tobytes())
        for p in module.parameters():
            h.update(p.detach().numpy().tobytes())
        return f"r{self._n_repairs}-{h.hexdigest()[:10]}"
