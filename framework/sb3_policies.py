"""Stable-Baselines3-backed gradient deep-RL policies.

These wrap Stable-Baselines3 / SB3-Contrib algorithms behind the framework's
``BasePolicy`` contract so they are selectable via ``policy_type`` like any
other policy.  Unlike the pure-numpy policies, an SB3 algorithm owns its own
training loop, so all SB3 policies share ``LOOP_TYPE = "sb3"`` and are driven by
``framework.sb3_support.run_sb3_loop`` instead of the per-step ``update`` path.

Registered policy types
-----------------------
    ppo            — PPO (on-policy clipped-surrogate actor-critic)
    a2c            — A2C (synchronous advantage actor-critic)
    sac            — SAC (off-policy max-entropy actor-critic; continuous only)
    td3            — TD3 (deterministic twin-critic continuous control)
    qr_dqn         — QR-DQN (distributional value, SB3-Contrib); discrete actions
    recurrent_ppo  — RecurrentPPO (PPO with an LSTM policy, SB3-Contrib)

``stable-baselines3`` / ``sb3-contrib`` (and torch) are imported lazily inside
methods so importing this module — which happens at framework load so the
policies register — never pulls in the heavy deep-RL stack.  Install the deps
with ``poetry install --with deep_rl``.
"""

from __future__ import annotations

import inspect
import json
import logging
import os
import zipfile
from typing import Any, ClassVar

import numpy as np

from framework.fsio import atomic_path
from framework.obs_fingerprint import obs_fingerprint_diffs, obs_spec_as_trained, read_io_encoding
from framework.obs_spec import ObsSpec
from framework.policies import BasePolicy, register_policy

# Game whose multi-head [fn_idx, x, y, queue] action encoding the generic SB3
# Box/Discrete policies cannot drive — gated off below.
_SC2_GAME_NAME = "sc2"

logger = logging.getLogger(__name__)


def _best_record_path(weights_file: str) -> str:
    """Score of the best-reward model, written by runs without a run budget (see ``sb3_support``)."""
    base, _ = os.path.splitext(os.path.abspath(weights_file))
    return base + "_sb3_best.json"


def _model_zip_path(weights_file: str) -> str:
    """Canonical path for an SB3 policy's saved ``.zip`` model (best-reward snapshot)."""
    base, _ = os.path.splitext(os.path.abspath(weights_file))
    return base + "_sb3_model.zip"


def _checkpoint_zip_path(weights_file: str) -> str:
    """Canonical path for the periodic resume checkpoint (latest, not best-reward)."""
    base, _ = os.path.splitext(os.path.abspath(weights_file))
    return base + "_sb3_checkpoint.zip"


def _replay_buffer_path(weights_file: str) -> str:
    """Canonical path for an off-policy algo's persisted replay buffer."""
    base, _ = os.path.splitext(os.path.abspath(weights_file))
    return base + "_sb3_replay_buffer.pkl"


#: Model attribute naming the warm-start source; part of the saved zip.
_WARM_START_ATTR = "warm_started_from"

#: Saved ``policy_kwargs`` a warm start takes from its source: what shapes the networks.
_NETWORK_KWARGS = frozenset(
    {
        "net_arch",
        "activation_fn",
        "n_quantiles",
        "lstm_hidden_size",
        "n_lstm_layers",
        "shared_lstm",
        "enable_critic_lstm",
    }
)


def _act_with_policy_during_warmup(model: Any) -> None:
    """Fill an off-policy model's warm-up with its policy, not random actions.

    SB3 samples at random while ``num_timesteps < learning_starts``.  The class
    is swapped (not an instance attribute, which ``save`` would serialise);
    ``learning_starts`` still holds back the gradient updates.
    """
    cls: Any = type(model)

    class _PolicyWarmup(cls):
        def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
            return super()._sample_action(0, action_noise, n_envs)

    model.__class__ = _PolicyWarmup


# --------------------------------------------------------------------------- #
# Base class                                                                   #
# --------------------------------------------------------------------------- #


def resume_model_path(weights_file: str) -> str | None:
    """The model a run of *weights_file* continues from; None when it starts at step 0.

    The periodic resume checkpoint (latest training state, correct cumulative
    timestep count) comes before the best-reward snapshot, which may lag well
    behind the crash point on a long off-policy run.
    """
    for path in (_checkpoint_zip_path(weights_file), _model_zip_path(weights_file)):
        if os.path.exists(path):
            return path
    return None


def saved_timesteps(model_zip: str) -> int | None:
    """The ``num_timesteps`` an SB3 model file was saved at, read without torch; None if unreadable."""
    try:
        with zipfile.ZipFile(model_zip) as archive:
            return int(json.loads(archive.read("data"))["num_timesteps"])
    except (OSError, EOFError, ValueError, KeyError, TypeError, zipfile.BadZipFile):
        return None


class _SB3Policy(BasePolicy):
    """Shared plumbing for Stable-Baselines3-backed policies.

    The concrete SB3 model is built lazily by :meth:`build_model` once the
    environment exists (the framework constructs the policy before the env is
    handed to the training loop).  Subclasses declare:

    * ``POLICY_TYPE`` / ``SB3_ALGO`` (import path) / ``SB3_NET`` (network id)
    * ``REQUIRES_DISCRETE`` — wrap the env's continuous action space into a
      ``Discrete`` index over ``discrete_actions`` (DQN-family).
    * ``CONTINUOUS_ONLY`` — incompatible with games whose native action space
      is not a plain continuous ``Box`` (currently SC2).
    """

    LOOP_TYPE: ClassVar[str] = "sb3"

    SB3_ALGO: ClassVar[str] = ""  # "stable_baselines3:PPO" etc.
    SB3_NET: ClassVar[str] = "MlpPolicy"
    REQUIRES_DISCRETE: ClassVar[bool] = False
    CONTINUOUS_ONLY: ClassVar[bool] = False
    RECURRENT: ClassVar[bool] = False
    # The game's GameSpec.io_encoding, set by train_rl: a warm-start source must carry it.
    io_encoding: str | None = None
    # The game's GameSpec.former_obs_scales, set by train_rl.
    former_obs_scales: dict[str, float] | None = None
    # Off-policy algos (replay buffer) get the buffer persisted/restored alongside
    # the model checkpoint; on-policy algos (rollout buffer) don't need it.
    OFF_POLICY: ClassVar[bool] = False

    # Hyperparameters every SB3 algo accepts plus run-budget knobs.
    _COMMON_PARAMS: ClassVar[frozenset[str]] = frozenset(
        {
            "total_timesteps",
            "steps_per_sim",
            "learning_rate",
            "gamma",
            "hidden_sizes",
            "seed",
            "verbose",
            "checkpoint_freq",
            "warm_start_from",
            "warm_start_model",
        }
    )
    # Per-algo extra constructor kwargs (subclasses extend).
    _ALGO_PARAMS: ClassVar[frozenset[str]] = frozenset()

    def __init_subclass__(cls, **kwargs) -> None:
        # Single source of truth for accepted params: common knobs + this
        # algo's extras.  Drives BasePolicy._validate_params.
        super().__init_subclass__(**kwargs)
        replay = {"warm_start_replay_buffer"} if cls.OFF_POLICY else set()
        cls.VALID_POLICY_PARAMS = cls._COMMON_PARAMS | cls._ALGO_PARAMS | replay

    def __init__(
        self,
        obs_spec: ObsSpec,
        discrete_actions: np.ndarray | None = None,
        *,
        weights_file: str | None = None,
        policy_params: dict | None = None,
    ) -> None:
        self._obs_spec = obs_spec
        self._discrete_actions = (
            np.asarray(discrete_actions, dtype=np.float32) if discrete_actions is not None else None
        )
        self._weights_file = weights_file
        self._params = dict(policy_params or {})
        self._model: Any = None
        self._resume: bool = False
        self._resume_path: str | None = None
        # Recurrent inference state (RecurrentPPO only).
        self._lstm_state: Any = None
        self._episode_start: bool = True

    # ------------------------------------------------------------------
    # Registry helpers
    # ------------------------------------------------------------------

    @classmethod
    def compatible_with(cls, game_name: str) -> tuple[bool, str | None]:
        # SC2's action space is a multi-head [fn_idx, x, y, queue] encoding that
        # SB3's generic Box/Discrete policies cannot drive correctly.  Gate it
        # off until a dedicated SC2 SB3 bridge exists.
        if game_name == _SC2_GAME_NAME:
            return False, (
                f"SB3 policy_type {cls.POLICY_TYPE!r} does not support SC2's multi-head "
                f"[fn_idx, x, y, queue] action encoding. Use an sc2_-prefixed policy "
                f"(e.g. 'sc2_genetic'); SC2 SB3 support is future work."
            )
        return True, None

    @classmethod
    def _construct_or_resume(
        cls, *, obs_spec, head_names, discrete_actions, weights_file, policy_params, re_initialize
    ) -> _SB3Policy:
        params = {k: v for k, v in (policy_params or {}).items() if not k.startswith("_")}
        obj = cls(
            obs_spec=obs_spec,
            discrete_actions=discrete_actions,
            weights_file=weights_file,
            policy_params=params,
        )
        checkpoint_path = _checkpoint_zip_path(weights_file)
        has_checkpoint = os.path.exists(checkpoint_path)
        resume_path = resume_model_path(weights_file)

        # A crash-safe checkpoint exists specifically to be resumed after an
        # interruption — that's its entire purpose, distinct from the
        # best-reward "champion" snapshot every other policy's re_initialize
        # discards on purpose. Honouring re_initialize here would silently
        # throw away in-progress training on the routine relaunch that
        # follows any crash/restart (issue: --re-initialize logically
        # contradicts resuming a checkpoint that exists precisely to be
        # resumed). If you genuinely want to start over, move the
        # `*_sb3_checkpoint.zip` / `*_sb3_replay_buffer.pkl` files away
        # rather than relying on this flag.
        # train_rl sets _start_over when the checkpoint cannot be resumed (refused io_encoding).
        if re_initialize and has_checkpoint and not (policy_params or {}).get("_start_over"):
            logger.warning(
                "[%s] --re-initialize requested but a crash-safe checkpoint exists at %s; "
                "resuming from it instead. Move the checkpoint (and replay buffer) files away "
                "by hand if you actually want to start this run over.",
                cls.__name__,
                checkpoint_path,
            )
            re_initialize = False

        obj._resume = bool(resume_path and not re_initialize)
        obj._resume_path = resume_path if obj._resume else None
        if obj._resume:
            logger.info("[%s] will resume from saved model %s", cls.__name__, resume_path)
        elif params.get("warm_start_from"):
            obj._warm_start_source()  # fail on a bad path before the training loop starts
        return obj

    # ------------------------------------------------------------------
    # SB3 model lifecycle (called by run_sb3_loop)
    # ------------------------------------------------------------------

    @classmethod
    def _resolve_algo(cls):
        module_name, _, attr = cls.SB3_ALGO.partition(":")
        mod = __import__(module_name, fromlist=[attr])
        return getattr(mod, attr)

    def total_timesteps(self, n_sims: int) -> int:
        explicit = self._params.get("total_timesteps")
        if explicit is not None:
            return int(explicit)
        steps_per_sim = int(self._params.get("steps_per_sim", 1000))
        return max(1, int(n_sims)) * steps_per_sim

    def _build_kwargs(self) -> dict:
        """Translate policy_params into SB3 constructor kwargs."""
        kw: dict[str, Any] = {}
        if "learning_rate" in self._params:
            kw["learning_rate"] = float(self._params["learning_rate"])
        if "gamma" in self._params:
            kw["gamma"] = float(self._params["gamma"])
        if "seed" in self._params:
            kw["seed"] = int(self._params["seed"])
        hidden = self._params.get("hidden_sizes")
        if hidden:
            kw["policy_kwargs"] = {"net_arch": list(hidden)}
        # Pass through recognised per-algo kwargs verbatim.
        for key in self._ALGO_PARAMS:
            if key in self._params:
                kw[key] = self._params[key]
        return kw

    def build_model(self, env) -> Any:
        """Construct (or load) the SB3 model bound to *env*. Returns the model."""
        algo = self._resolve_algo()
        verbose = int(self._params.get("verbose", 0))
        source = self._params.get("warm_start_from")
        if getattr(self, "_resume", False):
            if source:
                logger.info("[%s] resuming this experiment's own model; warm_start_from ignored", type(self).__name__)
            zip_path = self._resume_path or _model_zip_path(self._weights_file)
            self._model = algo.load(zip_path, env=env)
            logger.info(
                "[%s] loaded SB3 model from %s (resuming at %d timesteps)",
                type(self).__name__,
                zip_path,
                int(self._model.num_timesteps),
            )
            if self.OFF_POLICY:
                rb_path = _replay_buffer_path(self._weights_file)
                if os.path.exists(rb_path):
                    self._model.load_replay_buffer(rb_path)
                    logger.info(
                        "[%s] loaded replay buffer from %s (%d transitions)",
                        type(self).__name__,
                        rb_path,
                        self._model.replay_buffer.size(),
                    )
                    saved_at = getattr(self._model.replay_buffer, "saved_at_timesteps", None)
                    if saved_at is not None and saved_at != self._model.num_timesteps:
                        logger.warning(
                            "[%s] the replay buffer was saved at step %d but the model at step %d (a save was "
                            "cut short); resuming from step %d with that buffer",
                            type(self).__name__,
                            saved_at,
                            self._model.num_timesteps,
                            self._model.num_timesteps,
                        )
                else:
                    logger.info(
                        "[%s] no replay buffer found at %s; resuming with an empty buffer.",
                        type(self).__name__,
                        rb_path,
                    )
                if self._model.replay_buffer.size() == 0:
                    self._defer_updates(algo)
        elif source:
            self._model = self._warm_start(algo, env, verbose)
        else:
            self._model = algo(self.SB3_NET, env, verbose=verbose, **self._build_kwargs())
        if self.OFF_POLICY and getattr(self._model, _WARM_START_ATTR, None):
            _act_with_policy_during_warmup(self._model)
        return self._model

    def _warm_start_source(self) -> tuple[str, str]:
        """``(model_zip, weights_file)`` named by ``warm_start_from``."""
        from framework.evaluate import resolve_model_source

        source = str(self._params["warm_start_from"])
        path, weights_file = resolve_model_source(source, self._params.get("warm_start_model"))
        if self._weights_file and os.path.realpath(os.path.dirname(os.path.abspath(path))) == os.path.realpath(
            os.path.dirname(os.path.abspath(self._weights_file))
        ):
            raise ValueError(f"warm_start_from={source!r} is this experiment itself; start under a new name.")
        buffer_path = _replay_buffer_path(weights_file)
        if self._params.get("warm_start_replay_buffer") and not os.path.exists(buffer_path):
            raise FileNotFoundError(f"warm_start_replay_buffer: no replay buffer at {buffer_path}")
        return path, weights_file

    def _warm_start(self, algo: Any, env: Any, verbose: int) -> Any:
        """A new model for this experiment, starting from another run's networks.

        Built from this experiment's own ``policy_params``, so the step counter,
        schedules and replay buffer start empty; only the networks (and SAC's
        entropy coefficient) come from the source, which is only read.
        """
        from stable_baselines3.common.save_util import load_from_zip_file

        path, source_weights = self._warm_start_source()
        if self.io_encoding is not None and read_io_encoding(source_weights) != self.io_encoding:
            raise ValueError(
                f"Cannot warm-start from {path}: this game now encodes observations and actions differently "
                f"({self.io_encoding!r}, the source run has {read_io_encoding(source_weights)!r}). "
                "Warm-start from a run trained with the current encoding. See CHANGELOG.md."
            )
        diffs = obs_fingerprint_diffs(source_weights, self._obs_spec)
        if diffs is None:  # no record: such a source may still be known to use the former scales
            trained = obs_spec_as_trained(source_weights, self._obs_spec, self.former_obs_scales)
            diffs = [
                f"{a.name}: {a.scale:g} -> {b.scale:g}"
                for a, b in zip(trained.dims, self._obs_spec.dims)
                if a.scale != b.scale
            ]
            # A source without a record was trained with none of the behaviours.
            diffs = diffs + [f"{b}: added" for b in self._obs_spec.behaviours] or None
        if diffs:
            raise ValueError(
                f"Cannot warm-start from {path}: it was trained with different observations ({', '.join(diffs[:8])})."
            )
        if diffs is None:
            logger.warning(
                "[%s] no observation-scale record beside %s: cannot check that it was trained with the current "
                "feature names and scales (only that the spaces match).",
                type(self).__name__,
                path,
            )
        data, params, variables = load_from_zip_file(path, device="cpu")
        expected = algo.policy_aliases[self.SB3_NET]
        if data["policy_class"] is not expected:
            raise ValueError(
                f"Cannot warm-start {self.POLICY_TYPE!r} from {path}: it holds a {data['policy_class'].__name__}, "
                f"not a {expected.__name__}."
            )
        for space in ("observation_space", "action_space"):
            if data[space] != getattr(env, space):
                raise ValueError(
                    f"Cannot warm-start from {path}: {space} differs "
                    f"(saved {data[space]}, this experiment {getattr(env, space)})."
                )

        kwargs = self._build_kwargs()
        # Only what shapes the networks: algorithms also write their optimiser there
        # (A2C: RMSprop; QR-DQN: Adam's eps), which must not follow into this run.
        shape = {k: v for k, v in (data.get("policy_kwargs") or {}).items() if k in _NETWORK_KWARGS}
        kwargs["policy_kwargs"] = {**shape, **kwargs.get("policy_kwargs", {})}
        parameters = inspect.signature(algo.__init__).parameters
        if "exploration_initial_eps" in parameters:
            # Otherwise the epsilon schedule restarts at 1.0 and the loaded policy acts at random.
            kwargs["exploration_initial_eps"] = kwargs.get(
                "exploration_final_eps", parameters["exploration_final_eps"].default
            )
        # SAC: keep the source's entropy coefficient unless this experiment sets one.
        carry_entropy = self.SB3_ALGO.endswith(":SAC") and "ent_coef" not in self._params
        if carry_entropy and "ent_coef_tensor" in variables:  # the source held it fixed
            kwargs["ent_coef"] = float(variables["ent_coef_tensor"])
        model = algo(self.SB3_NET, env, verbose=verbose, **kwargs)
        try:
            # The optimisers are not loaded: their moments belong to the old reward.
            model.policy.load_state_dict(params["policy"])
        except RuntimeError as exc:
            raise ValueError(
                f"Cannot warm-start from {path}: the network shapes differ (check hidden_sizes). {exc}"
            ) from exc
        if carry_entropy and "log_ent_coef" in variables:
            model.log_ent_coef.data.copy_(variables["log_ent_coef"])
        setattr(model, _WARM_START_ATTR, path)  # saved with the model, so a resume knows
        logger.info(
            "[%s] warm start: networks from %s (%d timesteps there; this run counts from 0)",
            type(self).__name__,
            path,
            int(data.get("num_timesteps", 0)),
        )
        if self._params.get("warm_start_replay_buffer"):
            model.load_replay_buffer(_replay_buffer_path(source_weights))
            logger.warning(
                "[%s] carried over %d transitions; their rewards come from the source run's reward config",
                type(self).__name__,
                model.replay_buffer.size(),
            )
        return model

    def _defer_updates(self, algo: Any) -> None:
        """Collect ``learning_starts`` fresh steps before updating on an empty buffer.

        A resumed model is already past ``learning_starts``, so SB3 would take
        gradient steps on one or two transitions.  The offset is computed from
        the configured value (not the one saved in the checkpoint), so it does
        not compound over repeated resumes.  SB3 samples random actions meanwhile,
        except for a warm-started model, whose policy acts.
        """
        configured = self._params.get("learning_starts")
        if configured is None:
            configured = inspect.signature(algo.__init__).parameters["learning_starts"].default
        self._model.learning_starts = self._model.num_timesteps + int(configured)
        logger.info(
            "[%s] empty replay buffer: collecting %d steps (until %d) before updating again",
            type(self).__name__,
            int(configured),
            self._model.learning_starts,
        )

    def set_model(self, model: Any) -> None:
        self._model = model

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def set_evaluation(self) -> str:
        return "deterministic (predict(deterministic=True): no epsilon or action noise)"

    def on_episode_start(self, **kwargs) -> None:
        self._lstm_state = None
        self._episode_start = True

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError(
                f"{type(self).__name__}: no model — load a trained model or run the SB3 training loop before inference."
            )
        if self.RECURRENT:
            action, self._lstm_state = self._model.predict(
                obs,
                state=self._lstm_state,
                episode_start=np.array([self._episode_start]),
                deterministic=True,
            )
            self._episode_start = False
        else:
            action, _ = self._model.predict(obs, deterministic=True)
        return np.asarray(action, dtype=np.float32)

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_cfg(self) -> dict:
        return {
            "policy_type": self.POLICY_TYPE,
            "sb3_algo": self.SB3_ALGO,
            "sb3_net": self.SB3_NET,
            "requires_discrete": self.REQUIRES_DISCRETE,
            "recurrent": self.RECURRENT,
            "obs_dim": self._obs_spec.dim,
            "model_path": os.path.basename(_model_zip_path(self._weights_file)) if self._weights_file else None,
            "policy_params": self._params,
        }

    def save(self, path: str) -> None:
        # Write YAML metadata (for analytics / discovery) and the SB3 model zip.
        import yaml

        with atomic_path(path) as tmp, open(tmp, "w") as f:
            yaml.dump(self.to_cfg(), f, default_flow_style=False, sort_keys=False)
        if self._model is not None:
            zip_path = _model_zip_path(path)
            with atomic_path(zip_path) as tmp:
                self._model.save(tmp)
            logger.debug("[%s] saved SB3 model → %s", type(self).__name__, zip_path)


# --------------------------------------------------------------------------- #
# Concrete policies                                                            #
# --------------------------------------------------------------------------- #


@register_policy
class PPOPolicy(_SB3Policy):
    """Proximal Policy Optimization (on-policy, clipped surrogate + GAE)."""

    POLICY_TYPE = "ppo"
    SB3_ALGO = "stable_baselines3:PPO"
    _ALGO_PARAMS = frozenset({"n_steps", "batch_size", "n_epochs", "gae_lambda", "clip_range", "ent_coef", "vf_coef"})


@register_policy
class A2CPolicy(_SB3Policy):
    """Advantage Actor-Critic (synchronous on-policy)."""

    POLICY_TYPE = "a2c"
    SB3_ALGO = "stable_baselines3:A2C"
    _ALGO_PARAMS = frozenset({"n_steps", "gae_lambda", "ent_coef", "vf_coef"})


@register_policy
class SACPolicy(_SB3Policy):
    """Soft Actor-Critic (off-policy, max-entropy; continuous action only)."""

    POLICY_TYPE = "sac"
    SB3_ALGO = "stable_baselines3:SAC"
    CONTINUOUS_ONLY = True
    OFF_POLICY = True
    _ALGO_PARAMS = frozenset({"buffer_size", "batch_size", "tau", "train_freq", "learning_starts", "ent_coef"})


@register_policy
class TD3Policy(_SB3Policy):
    """Twin Delayed DDPG (off-policy deterministic; continuous action only)."""

    POLICY_TYPE = "td3"
    SB3_ALGO = "stable_baselines3:TD3"
    CONTINUOUS_ONLY = True
    OFF_POLICY = True
    _ALGO_PARAMS = frozenset({"buffer_size", "batch_size", "tau", "train_freq", "learning_starts", "policy_delay"})


@register_policy
class QRDQNPolicy(_SB3Policy):
    """Quantile-Regression DQN (distributional value; SB3-Contrib).

    Operates over a ``Discrete`` action space, built by wrapping the game's
    continuous action ``Box`` into an index over ``discrete_actions``.
    """

    POLICY_TYPE = "qr_dqn"
    SB3_ALGO = "sb3_contrib:QRDQN"
    REQUIRES_DISCRETE = True
    OFF_POLICY = True
    _ALGO_PARAMS = frozenset(
        {
            "buffer_size",
            "batch_size",
            "learning_starts",
            "target_update_interval",
            "train_freq",
            "exploration_fraction",
            "exploration_final_eps",
            "n_quantiles",
        }
    )

    def _build_kwargs(self) -> dict:
        kw = super()._build_kwargs()
        n_quantiles = self._params.get("n_quantiles")
        if n_quantiles is not None:
            pk = kw.setdefault("policy_kwargs", {})
            pk["n_quantiles"] = int(n_quantiles)
            kw.pop("n_quantiles", None)
        return kw


@register_policy
class RecurrentPPOPolicy(_SB3Policy):
    """PPO with an LSTM policy network (gradient-trained recurrence; SB3-Contrib).

    The field's recurrent agents (OpenAI Five, AlphaStar) gradient-train their
    LSTM cores; this is the gradient counterpart to the ES-trained ``lstm``.
    """

    POLICY_TYPE = "recurrent_ppo"
    SB3_ALGO = "sb3_contrib:RecurrentPPO"
    SB3_NET = "MlpLstmPolicy"
    RECURRENT = True
    _ALGO_PARAMS = frozenset({"n_steps", "batch_size", "n_epochs", "gae_lambda", "clip_range", "ent_coef"})
