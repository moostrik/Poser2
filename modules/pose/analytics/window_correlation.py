# Standard library imports
import warnings

# Third-party imports
import numpy as np
from numpy.fft import rfft, irfft

# Pose imports
from modules.settings import BaseSettings, Field
from ..frame import FeatureWindowDict, FrameWindowDict
from ..features import Angles, AngleMotion, AggregationMethod, Similarity, LeaderScore
from .window_analysis import JointAggregator, WindowAnalysis

import logging
logger = logging.getLogger(__name__)


class WindowCorrelationSettings(BaseSettings):
    """Configuration for WindowCorrelation."""
    input_frequency:        Field[float]              = Field(30.0, access=Field.INIT, description="Rate of the poses coming in (Hz)")
    window_length:          Field[float]              = Field(1.0, min=0.15, max=10.0, description="Length of the window correlated (s)")
    method:                 Field[AggregationMethod]  = Field(AggregationMethod.HARMONIC_MEAN, description="Aggregation method")
    max_lag:                Field[float]              = Field(0.5, min=0.03, max=5.0, description="Largest lag searched, either way (s)")
    min_variance:           Field[float]              = Field(0.01, min=0.001, max=0.5, description="Minimum variance for valid correlation")
    use_motion_weighting:   Field[bool]               = Field(True, description="Weight correlation by motion magnitude")
    remap_low:              Field[float]              = Field(0.0, min=-1.0, max=1.0, description="Correlation that maps to 0")
    remap_high:             Field[float]              = Field(1.0, min=-1.0, max=1.0, description="Correlation that maps to 1")
    enabled:                Field[bool]               = Field(False, description="Enable correlation computation")
    verbose:                Field[bool]               = Field(False, description="Enable verbose logging")


class WindowCorrelation(WindowAnalysis):
    """The players' pairwise window correlation, on its own thread (``WindowAnalysis``): the normalized
    cross-correlation per joint over the whole window, which gives their synchrony and who leads.
    """

    def __init__(self, max_players: int, settings: WindowCorrelationSettings | None = None) -> None:
        self.settings: WindowCorrelationSettings
        super().__init__(settings if settings is not None else WindowCorrelationSettings(), max_players, "correlation ", "cyan")

    def _select(self, all_windows: FrameWindowDict) -> tuple[FeatureWindowDict, ...]:
        """The angle windows, then the angle motion's."""
        return all_windows.get(Angles, {}), all_windows.get(AngleMotion, {})

    def _analyse(self, inputs: tuple[FeatureWindowDict, ...]) -> tuple[dict[int, Similarity], dict[int, LeaderScore]]:
        return self._process(*inputs)

    def _process(
        self,
        windows: FeatureWindowDict,
        motion_windows: FeatureWindowDict | None = None
    ) -> tuple[dict[int, Similarity], dict[int, LeaderScore]]:
        """Process windows and return correlation and leader score dicts."""

        if len(windows) < 2:
            return {}, {}

        track_ids = list(windows.keys())
        window_frames = self.frames(self.settings.window_length)

        # Stack angle windows (N, T, F); missing joints and unfilled slots are NaN
        values = np.stack([w.masked_values()[-window_frames:] for w in windows.values()], axis=0)
        N, T, F = values.shape

        JointAggregator.configure(F)

        # Stack motion windows if enabled (N, T); missing motion stays 0 (no motion)
        motion_values: np.ndarray | None = None
        if self.settings.use_motion_weighting and motion_windows:
            motion_values = np.stack([w.values[-window_frames:, 0] for w in motion_windows.values()], axis=0)

        # Compute correlation tensor
        corr_matrix, lag_matrix, confidence_matrix = self._compute_correlation_tensor(values, motion_values)

        # Build output dicts
        similarity_dict = self._build_similarity_dict(track_ids, corr_matrix, confidence_matrix)
        leader_dict = self._build_leader_dict(track_ids, lag_matrix)

        if self.settings.verbose:
            results = []
            for track_id in track_ids:
                sim_feature = similarity_dict[track_id]
                leader_feature = leader_dict[track_id]
                for other_id in range(self.max_players):
                    if not np.isnan(sim_feature.values[other_id]):
                        sim_val = sim_feature.values[other_id]
                        lead_val = leader_feature.values[other_id]
                        results.append(f"({track_id},{other_id}):corr={sim_val:.3f},lag={lead_val:+.2f}")
            logger.info(f"Pairs: {' | '.join(results)}")

        return similarity_dict, leader_dict

    def _compute_correlation_tensor(
        self,
        values: np.ndarray,
        motion_values: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute pairwise correlation using vectorized FFT-based cross-correlation.

        A joint with a missing sample anywhere in either player's window is left out of that pair: NaN with
        confidence 0.

        Args:
            values: Stacked angle window values (N, T, F), NaN where missing
            motion_values: Stacked motion values (N, T) for weighting, or None

        Returns:
            corr_matrix: Peak correlation per joint (N, N, F) in [0, 1], NaN for joints not read
            lag_matrix: Lag at peak (N, N) normalized to [-1, 1]
            confidence_matrix: Confidence scores (N, N, F)
        """
        N, T, F = values.shape
        max_lag = min(self.frames(self.settings.max_lag), T - 1)
        min_var = self.settings.min_variance
        fft_size = 2 * T

        # A joint that is missing over a whole window has no variance or mean (handled by the NaN mask below)
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=RuntimeWarning)
            # Compute variance per joint (N, F)
            variance = np.nanvar(values, axis=1)  # (N, F)
            # Mean-center the values
            means = np.nanmean(values, axis=1, keepdims=True)  # (N, 1, F)
        centered = values - means  # (N, T, F)

        # Transpose for FFT: (N, F, T)
        centered_t = np.transpose(centered, (0, 2, 1))

        # FFT all signals at once: (N, F, fft_size//2+1)
        all_fft = rfft(centered_t, n=fft_size, axis=2)

        # Cross-correlation for all pairs via broadcasting
        # a_fft[i] * conj(b_fft[j]) for all i,j
        # (N, 1, F, fft) * (1, N, F, fft) → (N, N, F, fft)
        cross_fft = all_fft[:, None, :, :] * np.conj(all_fft[None, :, :, :])

        # IRFFT back to time domain: (N, N, F, fft_size)
        xcorr_full = irfft(cross_fft, n=fft_size, axis=3)

        # Normalization factor: sqrt(var_i * var_j) * T per joint
        # (N, 1, F) * (1, N, F) → (N, N, F)
        norm_factor = np.sqrt(variance[:, None, :] * variance[None, :, :]) * T
        norm_factor = np.maximum(norm_factor, 1e-10)  # avoid div by zero

        # Normalize to Pearson correlation
        xcorr_full = xcorr_full / norm_factor[:, :, :, None]

        # Extract search window: lags from -max_lag to +max_lag
        # xcorr[..., 0] = lag 0, xcorr[..., 1] = lag 1, xcorr[..., -1] = lag -1
        positive_lags = xcorr_full[:, :, :, :max_lag + 1]  # lags 0 to max_lag
        negative_lags = xcorr_full[:, :, :, -max_lag:]     # lags -max_lag to -1
        search_window = np.concatenate([negative_lags, positive_lags], axis=3)  # (N, N, F, 2*max_lag+1)

        # Find peak correlation and lag per joint
        peak_idx = np.argmax(search_window, axis=3)  # (N, N, F)
        peak_corr = np.take_along_axis(search_window, peak_idx[:, :, :, None], axis=3).squeeze(3)  # (N, N, F)
        lag_per_joint = peak_idx - max_lag  # signed lag (N, N, F)

        # Confidence: 1.0 for valid variance, 0.5 for low variance
        low_var_mask = (variance[:, None, :] < min_var) | (variance[None, :, :] < min_var)  # (N, N, F)

        # Fallback for low variance: use mean angle difference
        mean_angles = means[:, 0, :]  # (N, F)
        mean_diff = mean_angles[:, None, :] - mean_angles[None, :, :]  # (N, N, F)
        mean_diff = np.mod(mean_diff + np.pi, 2 * np.pi) - np.pi
        fallback_sim = np.exp(-np.square(mean_diff / 0.8))

        # Apply fallback where variance is low
        peak_corr_remapped = (peak_corr + 1) / 2  # remap [-1, 1] to [0, 1]
        corr_matrix = np.where(low_var_mask, fallback_sim, peak_corr_remapped).astype(np.float32)

        confidence_matrix = np.where(low_var_mask, 0.5, 1.0).astype(np.float32)

        # Handle NaN in input
        nan_mask = np.any(np.isnan(values), axis=1)  # (N, F)
        nan_pair_mask = nan_mask[:, None, :] | nan_mask[None, :, :]  # (N, N, F)
        corr_matrix = np.where(nan_pair_mask, np.nan, corr_matrix)
        confidence_matrix = np.where(nan_pair_mask, 0.0, confidence_matrix)

        # Average lag across joints weighted by |correlation|
        weights = np.abs(peak_corr)  # (N, N, F)
        weights = np.where(nan_pair_mask | low_var_mask, 0.0, weights)
        weight_sum = np.sum(weights, axis=2, keepdims=True)
        weight_sum = np.maximum(weight_sum, 1e-10)
        avg_lag = np.sum(lag_per_joint * weights, axis=2) / weight_sum.squeeze(2)  # (N, N)

        # Normalize lag to [-1, 1]
        lag_matrix = (avg_lag / max_lag).astype(np.float32) if max_lag > 0 else np.zeros((N, N), dtype=np.float32)

        # Motion weighting
        if motion_values is not None:
            mean_motion = np.nanmean(motion_values, axis=1)  # (N,)
            motion_weight = mean_motion[:, None] * mean_motion[None, :]  # (N, N)
            corr_matrix = corr_matrix * motion_weight[:, :, None]

        return corr_matrix, lag_matrix, confidence_matrix

    def _build_similarity_dict(
        self,
        track_ids: list[int],
        corr_matrix: np.ndarray,
        confidence_matrix: np.ndarray
    ) -> dict[int, Similarity]:
        """Build per-pose Similarity dict from correlation matrix; a pair with no joint read is NaN with score 0."""

        N = len(track_ids)
        max_players = self.max_players
        result: dict[int, Similarity] = {}

        for i in range(N):
            values = np.full(max_players, np.nan, dtype=np.float32)
            scores = np.zeros(max_players, dtype=np.float32)

            for j in range(N):
                if i == j:
                    continue

                temp_feature = JointAggregator(
                    values=corr_matrix[i, j],
                    scores=confidence_matrix[i, j]
                )

                aggregated = temp_feature.aggregate(
                    method=self.settings.method,
                    min_confidence=0.0
                )

                # Apply remap
                low, high = self.settings.remap_low, self.settings.remap_high
                if high > low and not np.isnan(aggregated):
                    aggregated = (aggregated - (low + 1) / 2) / ((high - low) / 2)
                    aggregated = float(np.clip(aggregated, 0.0, 1.0))

                track_id_j = track_ids[j]
                if not np.isnan(aggregated):
                    values[track_id_j] = aggregated
                    valid_scores = temp_feature.scores[temp_feature.valid_mask]
                    if len(valid_scores) > 0:
                        scores[track_id_j] = np.mean(valid_scores)

            result[track_ids[i]] = Similarity(values, scores)

        return result

    def _build_leader_dict(
        self,
        track_ids: list[int],
        lag_matrix: np.ndarray
    ) -> dict[int, LeaderScore]:
        """Build per-pose LeaderScore dict from lag matrix."""

        N = len(track_ids)
        max_players = self.max_players
        result: dict[int, LeaderScore] = {}

        for i in range(N):
            values = np.zeros(max_players, dtype=np.float32)
            scores = np.zeros(max_players, dtype=np.float32)

            for j in range(N):
                if i == j:
                    continue

                track_id_j = track_ids[j]
                # Normalize lag to [0, 1] range: 0 = sync, 1 = j leads by max_lag
                values[track_id_j] = (lag_matrix[i, j] + 1) / 2
                scores[track_id_j] = 1.0

            result[track_ids[i]] = LeaderScore(values, scores)

        return result
