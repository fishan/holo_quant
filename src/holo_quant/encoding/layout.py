"""Placement of the named feature blocks inside the encoded vector.

Interpretable blocks take the size their content needs (it depends on the window size W and
the number of Bob's bases B); ``hrr_seq`` has a fixed FFT-friendly size and ``hrr_bag`` takes the
remainder, so the total is always exactly ``dimension``. If ``hrr_bag`` is disabled, the
remainder is zero padding (block ``pad``).
"""
from __future__ import annotations

from dataclasses import dataclass

from ..config import ENCODING_BLOCKS, EncoderConfig

MIN_BAG_DIM = 64


def n_statistics(n_bases: int, lags: int) -> int:
    """z per basis, z overall, autocorrelations at lags 1..L, runs z, no-click fraction per basis."""
    return 2 * n_bases + 2 + lags


def content_sizes(config: EncoderConfig) -> dict[str, int]:
    b, w = len(config.bob_bases), config.window_size
    k = w // 2 + 1
    return {
        "raw": 3 * b * w,
        "centered": b * w,
        "stats": n_statistics(b, config.autocorr_lags),
        "basis_hist": 3 * b,
        "spectrum": b * k,
        "phase": b * k,
    }


@dataclass(frozen=True, eq=False)
class BlockLayout:
    names: tuple[str, ...]          # in vector order, may end with "pad"
    slices: dict[str, slice]
    dimension: int

    @classmethod
    def from_config(cls, config: EncoderConfig) -> "BlockLayout":
        sizes = content_sizes(config)
        order, dims = [], {}
        for name in ENCODING_BLOCKS:
            if name not in config.blocks or name == "hrr_bag":
                continue
            dims[name] = config.hrr_seq_dim if name == "hrr_seq" else sizes[name]
            order.append(name)
        remainder = config.dimension - sum(dims.values())
        if remainder < 0:
            raise ValueError(
                f"blocks need {sum(dims.values())} dimensions but only {config.dimension} are available; "
                "reduce window_size or hrr_seq_dim, or disable blocks"
            )
        if "hrr_bag" in config.blocks:
            if remainder < MIN_BAG_DIM:
                raise ValueError(f"hrr_bag would get only {remainder} dimensions (minimum {MIN_BAG_DIM})")
            dims["hrr_bag"] = remainder
            order.append("hrr_bag")
        elif remainder > 0:
            dims["pad"] = remainder
            order.append("pad")
        slices, start = {}, 0
        for name in order:
            slices[name] = slice(start, start + dims[name])
            start += dims[name]
        return cls(names=tuple(order), slices=slices, dimension=config.dimension)

    def has(self, name: str) -> bool:
        return name in self.slices

    def size(self, name: str) -> int:
        sl = self.slices[name]
        return sl.stop - sl.start

    @property
    def content_blocks(self) -> tuple[str, ...]:
        return tuple(n for n in self.names if n != "pad")

    def describe(self) -> dict[str, list[int]]:
        return {name: [sl.start, sl.stop] for name, sl in self.slices.items()}
