"""
ml/hawkes.py
------------
Hawkes Process for order arrival simulation.

A Hawkes process is a self-exciting point process:
  - Each arriving order INCREASES the probability of the next order arriving sooner
  - This captures real market clustering: news → burst of orders → gradual decay

Model:
  λ(t) = μ + Σ α·exp(-β·(t - tᵢ))   for all past events tᵢ < t

  μ = baseline arrival rate
  α = excitement factor (how much each event excites future arrivals)
  β = decay rate (how fast excitement fades)

  Stability condition: α/β < 1  (branching ratio < 1)

Usage:
  hawkes = HawkesProcess(mu=3.0, alpha=0.6, beta=1.5)
  n_arrivals = hawkes.sample_tick()   # returns int: orders this tick
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class HawkesParams:
    mu:    float = 3.0    # baseline rate (orders/tick)
    alpha: float = 0.6    # excitation amplitude
    beta:  float = 1.5    # decay rate
    # Stability: alpha/beta must be < 1
    def __post_init__(self):
        if self.alpha / self.beta >= 1.0:
            raise ValueError(
                f"Unstable Hawkes: α/β = {self.alpha/self.beta:.2f} ≥ 1.0. "
                f"Reduce alpha or increase beta."
            )

    @property
    def branching_ratio(self) -> float:
        return self.alpha / self.beta


class HawkesProcess:
    """
    Discrete-time approximation of a Hawkes process.

    At each tick we:
      1. Compute current intensity λ(t) from history
      2. Sample n ~ Poisson(λ(t)) arrivals
      3. Update the intensity kernel with new events
    """

    def __init__(self, params: HawkesParams = None):
        self.p   = params or HawkesParams()
        self._intensity_residual = 0.0   # carries excitation between ticks
        self._history: list[float] = []  # intensities over time

    def reset(self):
        self._intensity_residual = 0.0
        self._history.clear()

    def sample_tick(self, rng: np.random.Generator) -> int:
        """
        Sample number of order arrivals for one simulation tick.
        Returns an integer ≥ 0.
        """
        # Decay previous excitation
        self._intensity_residual *= np.exp(-self.p.beta)

        # Current intensity
        lam = max(self.p.mu + self._intensity_residual, 0.01)
        self._history.append(lam)

        # Sample arrivals
        n = int(rng.poisson(lam))

        # Each arrival excites future arrivals
        self._intensity_residual += n * self.p.alpha

        return n

    @property
    def current_intensity(self) -> float:
        return self._history[-1] if self._history else self.p.mu

    @property
    def intensity_history(self) -> list:
        return list(self._history)

    def branching_ratio(self) -> float:
        return self.p.branching_ratio


class AdaptiveHawkes(HawkesProcess):
    """
    Hawkes process that adapts α based on recent OFI magnitude.
    High OFI → more self-excitation (momentum traders pile in).
    Low OFI  → falls back toward baseline Poisson.
    """

    def __init__(self, params: HawkesParams = None):
        super().__init__(params)
        self._ofi_history: list[float] = []

    def update_ofi(self, ofi: float):
        """Call this each tick with the latest OFI value."""
        self._ofi_history.append(abs(ofi))

    def sample_tick(self, rng: np.random.Generator) -> int:
        # Adapt alpha based on recent OFI magnitude
        if len(self._ofi_history) >= 5:
            recent_ofi = np.mean(self._ofi_history[-5:])
            # Normalise: high OFI boosts excitation up to 2× base alpha
            ofi_scale = min(1.0 + recent_ofi / 500.0, 2.0)
            orig_alpha = self.p.alpha
            self.p.alpha = min(orig_alpha * ofi_scale,
                               self.p.beta * 0.95)  # keep stable
            n = super().sample_tick(rng)
            self.p.alpha = orig_alpha
        else:
            n = super().sample_tick(rng)
        return n