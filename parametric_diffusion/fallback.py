"""Online ROM solve with a full-residual check and full-order fallback."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from parametric_diffusion.fom import assemble_bands, solve_fom
from parametric_diffusion.rom import residual_bound, solve_rom


@dataclass(frozen=True)
class FallbackResult:
    x: NDArray[np.float64]
    u_rom: NDArray[np.float64]
    u_returned: NDArray[np.float64]
    rho_h: float
    alpha_h: float
    delta: float
    decision: Literal["accept", "fallback"]
    online_fom_calls: int


def solve_with_fallback(
    mu: float, basis: NDArray[np.float64], tau: float
) -> FallbackResult:
    """Return the nodal ROM solution when its bound meets tau, or solve the FOM."""
    x, u_rom = solve_rom(mu, basis)
    n = x.size - 1
    rho_h, alpha_h, delta = residual_bound(mu, assemble_bands(mu, n), u_rom[1:-1])
    if delta <= tau:
        return FallbackResult(x, u_rom, u_rom, rho_h, alpha_h, delta, "accept", 0)

    _, u_fom = solve_fom(mu, n)
    return FallbackResult(x, u_rom, u_fom, rho_h, alpha_h, delta, "fallback", 1)
