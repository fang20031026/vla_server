import json
import pathlib

import numpy as np
import numpydantic
import pydantic


@pydantic.dataclasses.dataclass
class NormStats:
    mean: numpydantic.NDArray
    std: numpydantic.NDArray
    min: numpydantic.NDArray | None = None
    max: numpydantic.NDArray | None = None
    q01: numpydantic.NDArray | None = None  # 1st quantile
    q99: numpydantic.NDArray | None = None  # 99th quantile
    count: int = 0  # number of samples used to compute statistics


class RunningStats:
    """Compute running statistics of a batch of vectors."""

    def __init__(self, num_quantile_bins=5000):
        self._count = 0
        self._mean = None
        self._mean_of_squares = None
        self._min = None
        self._max = None
        self._histograms = None
        self._bin_edges = None
        self._num_quantile_bins = num_quantile_bins  # for computing quantiles on the fly

    def update(self, batch: np.ndarray) -> None:
        """
        Update the running statistics with a batch of vectors.

        Args:
            vectors (np.ndarray): An array where all dimensions except the last are batch dimensions.
        """
        batch = batch.reshape(-1, batch.shape[-1])
        num_elements, vector_length = batch.shape
        if self._count == 0:
            self._mean = np.mean(batch, axis=0)
            self._mean_of_squares = np.mean(batch**2, axis=0)
            self._min = np.min(batch, axis=0)
            self._max = np.max(batch, axis=0)
            self._histograms = [np.zeros(self._num_quantile_bins, dtype=np.int64) for _ in range(vector_length)]
            self._bin_edges = [
                np.linspace(self._min[i] - 1e-10, self._max[i] + 1e-10, self._num_quantile_bins + 1)
                for i in range(vector_length)
            ]
        else:
            if vector_length != self._mean.size:
                raise ValueError("The length of new vectors does not match the initialized vector length.")
            new_max = np.max(batch, axis=0)
            new_min = np.min(batch, axis=0)
            max_changed = np.any(new_max > self._max)
            min_changed = np.any(new_min < self._min)
            self._max = np.maximum(self._max, new_max)
            self._min = np.minimum(self._min, new_min)

            if max_changed or min_changed:
                self._adjust_histograms()

        self._count += num_elements

        batch_mean = np.mean(batch, axis=0)
        batch_mean_of_squares = np.mean(batch**2, axis=0)

        # Update running mean and mean of squares.
        self._mean += (batch_mean - self._mean) * (num_elements / self._count)
        self._mean_of_squares += (batch_mean_of_squares - self._mean_of_squares) * (num_elements / self._count)

        self._update_histograms(batch)

    def get_statistics(self) -> NormStats:
        """
        Compute and return the statistics of the vectors processed so far.

        Returns:
            dict: A dictionary containing the computed statistics.
        """
        if self._count < 2:
            raise ValueError("Cannot compute statistics for less than 2 vectors.")

        variance = self._mean_of_squares - self._mean**2
        stddev = np.sqrt(np.maximum(0, variance))
        q01, q99 = self._compute_quantiles([0.01, 0.99])
        return NormStats(
            mean=self._mean,
            std=stddev,
            min=self._min,
            max=self._max,
            q01=q01,
            q99=q99,
            count=self._count
        )

    def _adjust_histograms(self):
        """Adjust histograms when min or max changes."""
        for i in range(len(self._histograms)):
            old_edges = self._bin_edges[i]
            new_edges = np.linspace(self._min[i], self._max[i], self._num_quantile_bins + 1)

            # Redistribute the existing histogram counts to the new bins
            new_hist, _ = np.histogram(old_edges[:-1], bins=new_edges, weights=self._histograms[i])

            self._histograms[i] = new_hist
            self._bin_edges[i] = new_edges

    def _update_histograms(self, batch: np.ndarray) -> None:
        """Update histograms with new vectors."""
        for i in range(batch.shape[1]):
            hist, _ = np.histogram(batch[:, i], bins=self._bin_edges[i])
            self._histograms[i] += hist

    def _compute_quantiles(self, quantiles):
        """Compute quantiles based on histograms."""
        results = []
        for q in quantiles:
            target_count = q * self._count
            q_values = []
            for hist, edges in zip(self._histograms, self._bin_edges, strict=True):
                cumsum = np.cumsum(hist)
                idx = np.searchsorted(cumsum, target_count)
                q_values.append(edges[idx])
            results.append(np.array(q_values))
        return results

class PerTimestepRunningStats:
    """
    Maintain RunningStats per chunk position.
    actions batch expected shape:
        (B, T, D) or (T, D)
    """
    def __init__(self, chunk_size: int):
        self.chunk_size = chunk_size
        self.stats = [RunningStats(num_quantile_bins=2000) for _ in range(chunk_size)]

    def update(self, actions: np.ndarray) -> None:
        actions = np.asarray(actions)

        # normalize to (B, T, D)
        if actions.ndim == 2:
            actions = actions[None, ...]
        if actions.ndim != 3:
            raise ValueError(f"PerChunkRunningStats expects (B,T,D) or (T,D), got {actions.shape}")

        B, T, D = actions.shape
        if T != self.chunk_size:
            raise ValueError(f"Chunk size mismatch: init={self.chunk_size}, got T={T}")

        for t in range(T):
            self.stats[t].update(actions[:, t, :])

    def get_statistics(self) -> NormStats:
        # stack stats into (T, D)
        means, stds, mins, maxs, q01s, q99s, counts = [], [], [], [], [], [], []

        for s in self.stats:
            ns = s.get_statistics()
            means.append(ns.mean)
            stds.append(ns.std)
            mins.append(ns.min)
            maxs.append(ns.max)
            q01s.append(ns.q01)
            q99s.append(ns.q99)
            counts.append(ns.count)

        mean = np.stack(means, axis=0)
        std = np.stack(stds, axis=0)

        min_v = np.stack(mins, axis=0) if all(m is not None for m in mins) else None
        max_v = np.stack(maxs, axis=0) if all(m is not None for m in maxs) else None
        q01 = np.stack(q01s, axis=0) if all(q is not None for q in q01s) else None
        q99 = np.stack(q99s, axis=0) if all(q is not None for q in q99s) else None

        count = int(np.min(counts)) # np.sum or np.min

        return NormStats(
            mean=mean,
            std=std,
            min=min_v,
            max=max_v,
            q01=q01,
            q99=q99,
            count=count
        )


class _NormStatsDict(pydantic.BaseModel):
    norm_stats: dict[str, NormStats]

def serialize_json(norm_stats: dict[str, NormStats]) -> str:
    """Serialize the running statistics to a JSON string."""
    return _NormStatsDict(norm_stats=norm_stats).model_dump_json(indent=2)


def deserialize_json(data: str) -> dict[str, NormStats]:
    """Deserialize the running statistics from a JSON string."""
    return _NormStatsDict(**json.loads(data)).norm_stats


def save(directory: pathlib.Path | str, norm_stats: dict[str, NormStats], norm_name: str="norm_stats.json") -> None:
    """Save the normalization stats to a directory."""
    path = pathlib.Path(directory) / norm_name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialize_json(norm_stats))


def load(directory: pathlib.Path | str, norm_name: str="norm_stats.json") -> dict[str, NormStats]:
    """Load the normalization stats from a directory."""
    path = pathlib.Path(directory) / norm_name
    if not path.exists():
        raise FileNotFoundError(f"Norm stats file not found at: {path}")
    return deserialize_json(path.read_text())


def merge_mean_std_stats(stats1: NormStats | None, stats2: NormStats | None) -> NormStats | None:
    """
    Merge two NormStats objects (mean_std mode only).

    Args:
        stats1: First NormStats object (can be None)
        stats2: Second NormStats object (can be None)

    Returns:
        Merged NormStats, or None if both are None

    Computes weighted average of means and combined standard deviation.
    Min/max are computed as element-wise minimum/maximum across both stats.
    """
    if stats1 is None and stats2 is None:
        return None

    if stats1 is None:
        return stats2

    if stats2 is None:
        return stats1

    # Both are not None, merge them
    total_count = stats1.count + stats2.count

    # Weighted average of means
    merged_mean = (stats1.mean * stats1.count + stats2.mean * stats2.count) / total_count

    # Combined variance using parallel axis theorem
    # Var_combined = Σ(n_i * (var_i + (mean_i - mean_combined)^2)) / N_total
    variance1 = stats1.std ** 2
    variance2 = stats2.std ** 2

    merged_variance = (
        stats1.count * (variance1 + (stats1.mean - merged_mean) ** 2) +
        stats2.count * (variance2 + (stats2.mean - merged_mean) ** 2)
    ) / total_count

    merged_std = np.sqrt(merged_variance)

    # Merge min and max: take element-wise minimum and maximum
    merged_min = np.minimum(stats1.min, stats2.min) if stats1.min is not None and stats2.min is not None else None
    merged_max = np.maximum(stats1.max, stats2.max) if stats1.max is not None and stats2.max is not None else None

    return NormStats(
        mean=merged_mean,
        std=merged_std,
        min=merged_min,
        max=merged_max,
        q01=None,  # Cannot merge quantiles
        q99=None,
        count=total_count
    )
