"""Deterministic reward features and rollout Q estimates for 2048 GRPO."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from random import Random
from statistics import mean, median, stdev
from typing import Literal, Protocol

from experiments.common import ROOT, file_hash, stable_seed
from experiments.grpo.rollout_cache import RolloutCache
from experiments.types import Board, Direction
from app.prompts import PROMPT_VERSION, SYSTEM_PROMPT

# The shared engine is loaded through experiments.common's backend path setup.
from app.engine import legal_moves, slide, spawn_tile


class ContinuationPolicy(Protocol):
    """Choose a legal continuation action reproducibly for a rollout step."""

    def choose(self, board: Board, legal: list[Direction], seed: int) -> Direction:
        """Choose one supplied legal action using the provided decision seed."""


class ValueEstimator(Protocol):
    """Estimate score still available after a deliberately truncated rollout."""

    def __call__(self, board: Board) -> float:
        """Return the estimated future score from ``board``."""


@dataclass(frozen=True)
class RolloutProgress:
    """Report rollout work without changing reward inputs or random streams.

    Attributes:
        kind: Start, move, successful completion, or cached action result.
        direction: Fixed first action whose continuation is being evaluated.
        rollout: One-based sample index; the last sample index for cache hits.
        rollouts: Number of samples for the fixed first action.
        moves: Moves including the fixed first action, when available.
        score: Accumulated score gain or final estimated return, when available.
    """

    kind: Literal["start", "move", "complete", "cached"]
    direction: Direction
    rollout: int
    rollouts: int
    moves: int | None = None
    score: float | None = None


@dataclass(frozen=True)
class RewardConfig:
    """Frozen settings for rollout estimation and reward components.

    Attributes:
        rollouts: Number of common-seed continuations per board/action.
        seed: Root seed used to derive per-board rollout seeds.
        max_moves: Safety cap including the fixed first action.
        horizon: Optional explicit move cutoff including the first action.
        score_weight: Coefficient on scaled expected score gain.
        corner_weight: Any-corner bonus coefficient.
        snake_weight: Optional snake-order coefficient.
        emptiness_weight: Optional empty-cell coefficient.
    """

    rollouts: int = 8
    seed: int = 2048
    max_moves: int = 10000
    horizon: int | None = None
    corner_weight: float = 0.10
    snake_weight: float = 0.0
    emptiness_weight: float = 0.0
    score_weight: float = 1.0

    def __post_init__(self) -> None:
        """Reject configurations that could silently change reward semantics."""
        if type(self.rollouts) is not int or self.rollouts < 2:
            raise ValueError("At least two rollouts are required for uncertainty estimates")
        if (type(self.max_moves) is not int or self.max_moves < 1
                or (self.horizon is not None
                    and (type(self.horizon) is not int or self.horizon < 1))):
            raise ValueError("max_moves and any explicit horizon must be positive")
        for name, value in (("score_weight", self.score_weight),
                            ("corner_weight", self.corner_weight),
                            ("snake_weight", self.snake_weight),
                            ("emptiness_weight", self.emptiness_weight)):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and nonnegative")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")


@dataclass(frozen=True)
class RewardResult:
    """Estimated reward for one legal first action.

    Attributes:
        direction: The evaluated first action.
        q_mean: Mean total score gain, including the first slide's merge score.
        q_samples: Per-rollout total score gain, one per common seed.
        q_standard_error: Standard error across rollout returns.
        corner: Any-corner feature on the deterministic pre-spawn first board.
        snake: Bounded symmetry-invariant snake-order feature.
        emptiness: Fraction of empty cells on the pre-spawn first board.
        reward: Combined score and weighted feature reward.
    """

    direction: Direction
    q_mean: float
    q_samples: tuple[float, ...]
    q_standard_error: float
    corner: float
    snake: float
    emptiness: float
    reward: float


@dataclass
class _RolloutState:
    """Mutable simulator state for one independent continuation sample."""

    index: int
    seed: int
    rng: Random
    board: Board
    total: float
    moves: int


def board_features(board: Board) -> dict[str, float]:
    """Compute documented pre-spawn corner, snake, and emptiness features.

    Args:
        board: Deterministic board after the slide and before random spawning.

    Returns:
        Feature values in [0, 1].
    """
    values = [value for row in board for value in row]
    maximum = max(values, default=0)
    corners = (board[0][0], board[0][3], board[3][0], board[3][3])
    corner = float(maximum > 0 and maximum in corners)
    emptiness = sum(value == 0 for value in values) / 16

    path = [(0, c) for c in range(4)]
    path.extend((1, c) for c in reversed(range(4)))
    path.extend((2, c) for c in range(4))
    path.extend((3, c) for c in reversed(range(4)))
    paths = _path_symmetries(path)
    snake = max((_snake_score(board, p) for p in paths), default=0.0)
    return {"corner": corner, "snake": snake, "emptiness": emptiness}


def _snake_score(board: Board, path: Sequence[tuple[int, int]]) -> float:
    logs = [math.log2(board[r][c]) if board[r][c] else 0.0 for r, c in path]
    total = sum(logs)
    if total == 0:
        return 0.0
    penalty = sum(max(0.0, logs[i + 1] - logs[i]) for i in range(15))
    return min(1.0, max(0.0, 1 - penalty / total))


def _path_symmetries(path: Sequence[tuple[int, int]]) -> tuple[tuple[tuple[int, int], ...], ...]:
    variants = set()
    current = list(path)
    for _ in range(4):
        variants.add(tuple(current))
        variants.add(tuple((r, 3 - c) for r, c in current))
        current = [(c, 3 - r) for r, c in current]
    return tuple(variants)


class RewardEvaluator:
    """Evaluate legal next actions with shared seeds and cached rollout Q.

    The continuation object is the only model-facing dependency. Model libraries
    stay outside this module, and deterministic policies can ignore the supplied
    seeds. A fresh spawn RNG is created for every common rollout seed and action.
    """

    def __init__(
        self,
        continuation: ContinuationPolicy,
        config: RewardConfig | None = None,
        *,
        continuation_id: str = "unspecified-continuation",
        value_estimator: ValueEstimator | None = None,
        progress_callback: Callable[[RolloutProgress], None] | None = None,
        cache_dir: Path | None = None,
        batch_size: int = 1,
    ) -> None:
        """Create an evaluator bound to a fixed continuation policy.

        Args:
            continuation: Fixed policy used after the evaluated first action.
            config: Rollout and reward settings.
            continuation_id: Stable human-readable model/policy identifier.
            value_estimator: Required only when ``config.horizon`` truncates live games.
            progress_callback: Optional observer for rollout work and cache reuse.
            cache_dir: Optional durable directory for completed rollout returns.
            batch_size: Maximum independent continuations sent to ``choose_batch``.

        Raises:
            ValueError: If an explicit cutoff lacks a value estimator.
        """
        self.continuation = continuation
        self.config = config or RewardConfig()
        if self.config.horizon is not None and value_estimator is None:
            raise ValueError("An explicit rollout horizon requires a value estimator")
        self.continuation_id = continuation_id
        self.value_estimator = value_estimator
        self.progress_callback = progress_callback
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.batch_size = batch_size
        self.rollout_cache = (RolloutCache(cache_dir, self._cache_identity())
                              if cache_dir is not None else None)
        self._q_cache: dict[tuple[object, ...], tuple[float, ...]] = {}

    def _cache_identity(self) -> dict[str, object]:
        """Capture code, prompt, engine and continuation identity for cache isolation."""
        metadata_method = getattr(self.continuation, "metadata", None)
        if not callable(metadata_method):
            raise ValueError("Durable rollout caching requires continuation.metadata() provenance")
        metadata = metadata_method()
        if not isinstance(metadata, dict) or not metadata:
            raise ValueError("Durable rollout caching requires nonempty continuation metadata")
        json.dumps(metadata, sort_keys=True, allow_nan=False)
        required_identity = {
            "inference dtype": "dtype" in metadata,
            "model identity": any(key in metadata for key in (
                "model_path", "model_id", "model_revision", "model_sha256",
                "checkpoint", "checkpoint_sha256", "file_sha256",
            )),
            "adapter identity": any(key in metadata for key in (
                "adapter_path", "adapter_file_sha256", "adapter_files_sha256",
            )),
            "device/backend": "device" in metadata or "backend" in metadata,
            "decoder": any(key in metadata for key in (
                "candidate_decoder", "candidate_scoring", "decoder", "selection",
            )),
        }
        missing_identity = [name for name, present in required_identity.items() if not present]
        if missing_identity:
            raise ValueError("Durable rollout caching requires continuation metadata for: "
                             + ", ".join(missing_identity))
        implementation_path = inspect.getsourcefile(type(self.continuation))
        implementation_hash = (file_hash(Path(implementation_path))
                               if implementation_path and Path(implementation_path).is_file() else None)
        estimator_metadata: object = None
        estimator_source_hash: str | None = None
        if self.config.horizon is not None:
            estimator = self.value_estimator
            estimator_metadata_method = getattr(estimator, "metadata", None)
            if not callable(estimator_metadata_method):
                raise ValueError("Cached truncated rollouts require value_estimator.metadata() provenance")
            estimator_metadata = estimator_metadata_method()
            if not isinstance(estimator_metadata, dict) or not estimator_metadata:
                raise ValueError("Cached truncated rollouts require nonempty value-estimator metadata")
            json.dumps(estimator_metadata, sort_keys=True, allow_nan=False)
            estimator_implementation = inspect.getsourcefile(type(estimator))
            estimator_source_hash = (
                file_hash(Path(estimator_implementation))
                if estimator_implementation and Path(estimator_implementation).is_file() else None
            )
        return {
            "evaluator_schema": 2,
            "evaluator_source_sha256": file_hash(Path(__file__)),
            "engine_sha256": file_hash(ROOT / "backend/app/engine.py"),
            "prompt": {"version": PROMPT_VERSION,
                       "system_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
                       "module_sha256": file_hash(ROOT / "backend/app/prompts.py")},
            "continuation_id": self.continuation_id,
            "continuation": metadata,
            "continuation_source_sha256": implementation_hash,
            "value_estimator": estimator_metadata,
            "value_estimator_source_sha256": estimator_source_hash,
            "rollout": {"max_moves": self.config.max_moves, "horizon": self.config.horizon},
        }

    @property
    def cached_rollout_count(self) -> int:
        """Number of persisted sample returns in this evaluator namespace."""
        return self.rollout_cache.count() if self.rollout_cache is not None else 0

    def configure_cache(self, cache_dir: Path) -> None:
        """Attach a durable cache before evaluation starts."""
        if self.rollout_cache is not None and self.rollout_cache.root.resolve() != cache_dir.resolve():
            raise ValueError("RewardEvaluator already uses a different rollout cache")
        if self.rollout_cache is None:
            self.rollout_cache = RolloutCache(cache_dir, self._cache_identity())

    def rollout_seeds(self, board: Board) -> tuple[int, ...]:
        """Return stable per-board seeds shared by all candidate directions."""
        board_key = tuple(value for row in board for value in row)
        return tuple(stable_seed(self.config.seed, "grpo-q", board_key, i)
                     for i in range(self.config.rollouts))

    def evaluate_board(self, board: Board, scale: float = 1.0) -> dict[Direction, RewardResult]:
        """Evaluate every legal direction, sharing seeds and duplicate-action Q.

        Args:
            board: Input board for one GRPO prompt.
            scale: Frozen positive calibration constant C.

        Returns:
            Results keyed by legal direction in engine order.

        Raises:
            ValueError: If no legal moves exist or scale is not positive finite.
            RuntimeError: If any rollout hits the safety cap before game over.
        """
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Score scale must be finite and positive")
        legal = legal_moves(board)
        if not legal:
            raise ValueError("Cannot evaluate a terminal board")
        seeds = self.rollout_seeds(board)
        results = {}
        for direction in legal:
            after, first_delta, _ = slide(board, direction)
            features = board_features(after)
            samples = self._q_samples(board, direction, seeds)
            q_mean = mean(samples)
            q_se = stdev(samples) / math.sqrt(len(samples))
            reward = (self.config.score_weight * q_mean / scale
                      + self.config.corner_weight * features["corner"]
                      + self.config.snake_weight * features["snake"]
                      + self.config.emptiness_weight * features["emptiness"])
            # Guard the core accounting invariant against accidental future changes.
            if any(sample < first_delta for sample in samples):
                raise RuntimeError("Rollout omitted the first move's merge score")
            results[direction] = RewardResult(
                direction=direction, q_mean=q_mean, q_samples=samples,
                q_standard_error=q_se, corner=features["corner"],
                snake=features["snake"], emptiness=features["emptiness"], reward=reward,
            )
        return results

    def _q_samples(
        self, board: Board, direction: Direction, seeds: tuple[int, ...]
    ) -> tuple[float, ...]:
        key = (tuple(value for row in board for value in row), direction, seeds,
               self.config.horizon, self.config.max_moves, self.continuation_id)
        if key not in self._q_cache:
            digest = board_hash(board)
            samples: list[float | None] = [None] * len(seeds)
            missing = []
            for index, seed in enumerate(seeds, 1):
                cached = (self.rollout_cache.get(digest, direction, seed, index)
                          if self.rollout_cache is not None else None)
                if cached is None:
                    missing.append((index, seed))
                else:
                    samples[index - 1] = cached
                    self._report(RolloutProgress("cached", direction, index, len(seeds), score=cached))
            if missing:
                if "_rollout" in self.__dict__:
                    for index, seed in missing:
                        self._begin_rollout()
                        value = self._rollout(board, direction, seed, rollout_index=index)
                        samples[index - 1] = value
                        if self.rollout_cache is not None:
                            self.rollout_cache.put(digest, direction, seed, index, value)
                        self._report(RolloutProgress("complete", direction, index, len(seeds), score=value))
                else:
                    self._run_rollouts(board, direction, missing, len(seeds), samples)
            if any(value is None for value in samples):
                raise RuntimeError("Rollout scheduler returned an incomplete sample set")
            self._q_cache[key] = tuple(float(value) for value in samples if value is not None)
        else:
            self._report(RolloutProgress("cached", direction, len(seeds), len(seeds)))
        return self._q_cache[key]

    def _report(self, event: RolloutProgress) -> None:
        """Notify an optional progress observer without consuming game randomness."""
        if self.progress_callback is not None:
            self.progress_callback(event)

    def _run_rollouts(
        self, board: Board, direction: Direction, missing: list[tuple[int, int]],
        total_samples: int, results: list[float | None],
    ) -> None:
        """Advance independent rollout states together and cache each finished return."""
        states: list[_RolloutState] = []
        pending = iter(missing)
        start_error: Exception | None = None
        while states or start_error is None:
            # Reserve only work that is about to enter the active batch. If a
            # global cap is reached, finish already-started games and cache
            # them before surfacing the resumable stop.
            while len(states) < self.batch_size and start_error is None:
                try:
                    index, seed = next(pending)
                except StopIteration:
                    break
                try:
                    self._begin_rollout()
                except Exception as error:
                    if not self._is_budget_exceeded(error):
                        raise
                    start_error = error
                    break
                current, first_delta, _ = slide(board, direction)
                rng = Random(seed)
                spawn_tile(current, rng)
                state = _RolloutState(index=index, seed=seed, rng=rng, board=current,
                                      total=float(first_delta), moves=1)
                states.append(state)
                self._report(RolloutProgress("start", direction, index, total_samples,
                                             moves=1, score=float(first_delta)))
            if not states:
                if start_error is not None:
                    raise start_error
                break

            next_states: list[_RolloutState] = []
            step_states: list[_RolloutState] = []
            choices: list[tuple[Board, list[Direction], int]] = []
            live_states = []
            for state in states:
                if not legal_moves(state.board):
                    self._finish_rollout(board, direction, state, total_samples, results,
                                         state.total)
                else:
                    live_states.append(state)
            for state in live_states:
                current = state.board
                self._check_work_budget()
                if self.config.horizon is not None and state.moves >= self.config.horizon:
                    assert self.value_estimator is not None
                    remaining = float(self.value_estimator(current))
                    if not math.isfinite(remaining):
                        raise ValueError("Value estimator must return a finite score estimate")
                    self._finish_rollout(board, direction, state, total_samples, results,
                                         state.total + remaining)
                    continue
                if state.moves >= self.config.max_moves:
                    raise RuntimeError(
                        f"Rollout reached max_moves={self.config.max_moves} before game over; "
                        "increase the safety cap or configure an explicit horizon and value estimator"
                    )
                legal = legal_moves(current)
                step_seed = stable_seed(state.seed, "continuation", state.moves,
                                             tuple(value for row in current for value in row))
                step_states.append(state)
                choices.append((current, legal, step_seed))
            if not choices:
                states = next_states
                continue
            actions = self._choose_batch(choices)
            for state, (_, legal, _), action in zip(step_states, choices, actions, strict=True):
                if action not in legal:
                    raise ValueError(f"Continuation returned illegal move {action!r}; legal={legal}")
                previous = state.board
                current, delta, _ = slide(previous, action)
                if current == previous:
                    raise RuntimeError("Continuation produced a no-op despite receiving legal actions")
                state.total += delta
                spawn_tile(current, state.rng)
                state.board = current
                state.moves += 1
                self._report(RolloutProgress("move", direction, state.index, total_samples,
                                             state.moves, state.total))
                if not legal_moves(current):
                    self._finish_rollout(board, direction, state, total_samples, results,
                                         state.total)
                else:
                    next_states.append(state)
            states = next_states
        if start_error is not None:
            raise start_error

    @staticmethod
    def _is_budget_exceeded(error: Exception) -> bool:
        """Identify the shared runner's resumable stop without masking failures."""
        try:
            from experiments.grpo.runtime import BudgetExceeded
        except ImportError:
            return False
        return isinstance(error, BudgetExceeded)

    def _choose_batch(self, choices: list[tuple[Board, list[Direction], int]]) -> list[Direction]:
        choose_batch = getattr(self.continuation, "choose_batch", None)
        if not callable(choose_batch) or self.batch_size == 1:
            return [self.continuation.choose(board, legal, seed)
                    for board, legal, seed in choices]
        actions = []
        for start in range(0, len(choices), self.batch_size):
            chunk = choices[start:start + self.batch_size]
            chosen = choose_batch([entry[0] for entry in chunk], [entry[1] for entry in chunk])
            if len(chosen) != len(chunk):
                raise ValueError("Continuation choose_batch returned the wrong number of actions")
            actions.extend(chosen)
        return actions

    def _finish_rollout(self, board: Board, direction: Direction, state: _RolloutState,
                        total_samples: int, results: list[float | None], value: float) -> None:
        if not math.isfinite(value):
            raise ValueError("Rollout return must be finite")
        index, seed = state.index, state.seed
        results[index - 1] = value
        if self.rollout_cache is not None:
            self.rollout_cache.put(board_hash(board), direction, seed, index, value)
        self._report(RolloutProgress("complete", direction, index, total_samples,
                                     moves=state.moves, score=value))

    @staticmethod
    def _check_work_budget() -> None:
        try:
            from experiments.grpo.runtime import check_work_budget
        except ImportError:
            return
        check_work_budget()

    @staticmethod
    def _begin_rollout() -> None:
        try:
            from experiments.grpo.runtime import begin_rollout
        except ImportError:
            return
        begin_rollout()

    def _rollout(self, board: Board, direction: Direction, seed: int, *, rollout_index: int = 1) -> float:
        """Run one rollout through the same scheduler used by batched evaluation."""
        result: list[float | None] = [None]
        self._run_rollouts(board, direction, [(rollout_index, seed)], 1, result)
        assert result[0] is not None
        return result[0]


def estimate_score_scale(
    evaluations: Sequence[dict[Direction, RewardResult]],
    *,
    min_reliable_gaps: int = 3,
    z_threshold: float = 2.0,
) -> dict[str, float | int | list[float]]:
    """Calibrate C from reliable positive paired Q gaps.

    Args:
        evaluations: Per-board action maps from the fixed calibration sample.
        min_reliable_gaps: Minimum reliable pair gaps required to accept calibration.
        z_threshold: Mean gap must exceed this multiple of paired standard error.

    Returns:
        Median scale and diagnostics, including all reliable pairwise gaps.

    Raises:
        ValueError: If too few reliable positive gaps distinguish action quality.
    """
    if min_reliable_gaps < 1:
        raise ValueError("min_reliable_gaps must be positive")
    if not math.isfinite(z_threshold) or z_threshold < 0:
        raise ValueError("z_threshold must be finite and nonnegative")
    gaps: list[float] = []
    compared = 0
    for actions in evaluations:
        directions = list(actions)
        for i, first in enumerate(directions):
            for second in directions[i + 1:]:
                a, b = actions[first], actions[second]
                paired = [x - y for x, y in zip(a.q_samples, b.q_samples, strict=True)]
                difference = abs(mean(paired))
                se = stdev(paired) / math.sqrt(len(paired)) if len(paired) > 1 else math.inf
                compared += 1
                if difference > 0 and difference >= z_threshold * se:
                    gaps.append(difference)
    if len(gaps) < min_reliable_gaps:
        raise ValueError(
            f"Only {len(gaps)} reliable positive Q gaps among {compared} action pairs; "
            f"need {min_reliable_gaps}. Increase rollout precision or calibration coverage."
        )
    return {"scale": median(gaps), "reliable_gap_count": len(gaps),
            "compared_pair_count": compared, "reliable_gaps": gaps,
            "z_threshold": z_threshold}


def board_hash(board: Board) -> str:
    """Return a stable SHA-256 digest for a board's exact orientation."""
    encoded = json.dumps(board, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()
