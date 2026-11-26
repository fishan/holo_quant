"""Key-driven HoloCube decoder of QHKC (architecture KH-v1): Bob's two PRE-LOADED key holograms.

Information used: Bob's own record (``BobView``), the agreed ``Protocol`` (K0, K1, frame length L,
basis catalog) and this decoder's declared configuration. No labels, no training, no statistics
of any data set, no simulator object. This module imports only numpy, hashlib, typing, the
stage-3 HoloCube (``holographic.pair``), ``config`` and ``view`` (checked by ``leakage``).

Mathematics (FHRR, dimension D; nb Bob bases, L = key length = frame length):

  codebook   B_beta (beta < nb), P_p (p < L): unit phasors exp(i theta), theta ~ U[0, 2 pi) from a
             generator seeded by SHA-256(KH_DOMAIN | codebook_seed | "basis" or "position").
             ``codebook_kind="orthogonal"`` (diagnostic): B_beta(d) = exp(2 pi i beta L d / D),
             P_p(d) = exp(2 pi i p d / D), requires D >= nb L; then the atoms are exactly orthogonal.
  atom       phi(beta, p) = B_beta (.) P_p                        FHRR binding = element-wise product
  key        H_k = sum_beta sum_p K_k(p) phi(beta, p)            superposition (bundling); built once
             from the agreed keys, before any data
  memory     cube_k (stage-3 HoloCube, FHRR) stores exactly ONE item: H_k, bound to the cube key and
             bundled; FHRR unbinding is exact, so the cube's read-out prototype is H_k / |H_k|
  record     R = sum_i b_i phi(beta_i, slot_i mod L) = sum_(beta,p) c[beta, p] phi(beta, p),
             c[beta, p] = sum of Bob's outcomes b_i = +-1 in cell (beta, p)   (exact identity)
  retrieval  response "correlation" (CubePair resonance, primary):  S_k = Re<R, P_k> / |R|
             response "inner" (diagnostic):                         S_k = Re<R, H_k> / (D n)
  decision   Delta S = S_1 - S_0; symbol 1 if Delta S > tol, 0 if Delta S < -tol;
             tie |Delta S| <= tol -> symbol 0 with tie = True (same convention as decoders.decode_frames);
             empty record (n = 0) -> R = 0, S_0 = S_1 = 0, tie, valid = False
  invalid    not a BobView -> LeakageError; outcomes other than +-1 -> rejected by BobView itself;
             basis catalog different from the agreed Protocol.bob_bases -> ValueError

Equivalence with the matched filter (identified, not hidden). With the Gram matrix
G[a, a'] = <phi_a, phi_a'> = D delta_aa' + E[a, a'] (a = (beta, p)) and kappa_k[beta, p] = K_k(p):

  Re<R, H_k> / (D n) = (1/n) sum_i b_i K_k(slot_i mod L)  +  Re(c^T E kappa_k) / (D n)
                     = S_k(matched filter)                 +  codebook crosstalk.

So the "inner" read-out IS the matched filter plus a fixed crosstalk term of order sqrt(nb L / D);
with the orthogonal codebook E = 0 and it is exactly the matched filter. The "correlation"
read-out is the same linear statistic divided by the positive, key-independent |R| (and |H_k|):
with the orthogonal codebook Delta S = n Delta S_MF / (|c| sqrt(nb L)), i.e. identical decisions.
"""
from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np

from ..config import HolographicConfig
from ..holographic.pair import CubePair
from .view import BobView, Protocol, require_view

KH_DOMAIN = "holo_quant/qhkc/key-holocube/v1"
RESPONSES = ("correlation", "inner")
CODEBOOK_KINDS = ("random", "orthogonal")
_CHUNK = 256


class KeyHoloCubeConfig:
    """Declared decoder configuration (fixed before any data)."""

    __slots__ = ("dimension", "codebook_seed", "response", "codebook_kind", "tie_tolerance")

    def __init__(self, dimension: int = 16_384, codebook_seed: int = 1, response: str = "correlation",
                 codebook_kind: str = "random", tie_tolerance: float = 0.0) -> None:
        if int(dimension) <= 0:
            raise ValueError("dimension must be positive")
        if response not in RESPONSES:
            raise ValueError(f"unknown response {response!r}; available: {RESPONSES}")
        if codebook_kind not in CODEBOOK_KINDS:
            raise ValueError(f"unknown codebook kind {codebook_kind!r}; available: {CODEBOOK_KINDS}")
        if float(tie_tolerance) < 0:
            raise ValueError("tie_tolerance must be >= 0")
        object.__setattr__(self, "dimension", int(dimension))
        object.__setattr__(self, "codebook_seed", int(codebook_seed))
        object.__setattr__(self, "response", str(response))
        object.__setattr__(self, "codebook_kind", str(codebook_kind))
        object.__setattr__(self, "tie_tolerance", float(tie_tolerance))

    def __setattr__(self, *args):                 # immutable after construction
        raise AttributeError("KeyHoloCubeConfig is immutable")

    def describe(self) -> dict:
        return {k: getattr(self, k) for k in self.__slots__}

    def codebook_tag(self) -> tuple:
        return (self.dimension, self.codebook_seed, self.codebook_kind)


def _readonly(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


def _random_phasors(codebook_seed: int, name: str, shape: tuple) -> np.ndarray:
    digest = hashlib.sha256(f"{KH_DOMAIN}|{int(codebook_seed)}|{name}".encode("utf-8")).digest()
    g = np.random.Generator(np.random.PCG64(int.from_bytes(digest[:16], "big")))
    return np.exp(1j * g.uniform(0.0, 2.0 * np.pi, shape))


class HolographicCodebook:
    """Basis atoms B_beta and position atoms P_p; phi(beta, p) = B_beta (.) P_p. Data- and key-independent."""

    def __init__(self, config: KeyHoloCubeConfig, n_bases: int, frame_length: int) -> None:
        d, nb, L = config.dimension, int(n_bases), int(frame_length)
        self.tag = (*config.codebook_tag(), nb, L)
        if config.codebook_kind == "random":
            self.basis_atoms = _readonly(_random_phasors(config.codebook_seed, "basis", (nb, d)))
            self.position_atoms = _readonly(_random_phasors(config.codebook_seed, "position", (L, d)))
        else:
            if d < nb * L:
                raise ValueError(f"orthogonal codebook needs dimension >= {nb * L}")
            k = np.arange(d)
            self.basis_atoms = _readonly(np.exp(2j * np.pi * np.outer(np.arange(nb) * L, k) / d))
            self.position_atoms = _readonly(np.exp(2j * np.pi * np.outer(np.arange(L), k) / d))
        self.n_bases, self.frame_length, self.dimension = nb, L, d

    def superpose(self, counts: np.ndarray) -> np.ndarray:
        """sum_(beta,p) counts[..., beta, p] phi(beta, p) -> (..., D) complex."""
        c = np.asarray(counts, dtype=float)
        if c.shape[-2:] != (self.n_bases, self.frame_length):
            raise ValueError(f"counts must end with shape ({self.n_bases}, {self.frame_length})")
        out = np.zeros(c.shape[:-2] + (self.dimension,), dtype=complex)
        for beta in range(self.n_bases):
            out += (c[..., beta, :] @ self.position_atoms) * self.basis_atoms[beta]
        return out

    def atom(self, beta: int, p: int) -> np.ndarray:
        return self.basis_atoms[beta] * self.position_atoms[p]


def cell_counts(view: BobView, protocol: Protocol) -> np.ndarray:
    """c[beta, p] = sum of Bob's outcomes with basis beta at position p = slot mod L (Bob-local)."""
    v = require_view(view)
    if tuple(v.basis_catalog) != tuple(protocol.bob_bases):
        raise ValueError(f"view basis catalog {v.basis_catalog} differs from the agreed {tuple(protocol.bob_bases)}")
    nb, L = len(v.basis_catalog), protocol.frame_length
    cells = v.basis.astype(np.int64) * L + (v.slot % L)
    return np.bincount(cells, weights=v.outcome.astype(float), minlength=nb * L).reshape(nb, L)


class KeyHoloCubeDecoder:
    """Two stage-3 HoloCubes pre-loaded with the key holograms H_0, H_1; no fit, no labels."""

    name = "key_holocube"

    def __init__(self, protocol: Protocol, config: KeyHoloCubeConfig | None = None,
                 codebook: HolographicCodebook | None = None) -> None:
        if type(protocol) is not Protocol:
            raise TypeError("the decoder is configured from the agreed Protocol only")
        self.config = config or KeyHoloCubeConfig()
        nb, L = len(protocol.bob_bases), protocol.frame_length
        if codebook is None:
            codebook = HolographicCodebook(self.config, nb, L)
        elif codebook.tag != (*self.config.codebook_tag(), nb, L):
            raise ValueError("shared codebook does not match this decoder's configuration")
        self.codebook = codebook
        self._protocol = protocol
        kappa = np.stack([np.tile(protocol.keys.chips(s).astype(float), (nb, 1)) for s in (0, 1)])
        self.key_holograms = _readonly(self.codebook.superpose(kappa))            # (2, D): H_0, H_1
        self.key_norms = _readonly(np.sqrt(np.sum(np.abs(self.key_holograms) ** 2, axis=1)))
        self.pair = CubePair(HolographicConfig(dimension=self.config.dimension, backend="fhrr",
                                               response="correlation"))
        self.pair.fit(self.key_holograms[0:1], self.key_holograms[1:2])          # one item per cube
        self.prototypes = _readonly(np.stack([self.pair.cube_0.prototype(), self.pair.cube_1.prototype()]))
        self.reset()

    # ------------------------------------------------------------------ structure
    def fingerprint(self) -> str:
        """SHA-256 of everything the decoder holds before seeing data (key holograms + cube memories)."""
        h = hashlib.sha256()
        for a in (self.key_holograms, self.pair.cube_0.hologram, self.pair.cube_1.hologram):
            h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()

    # ------------------------------------------------------------------ one trial, accumulated
    def reset(self) -> None:
        self._counts = np.zeros((len(self._protocol.bob_bases), self._protocol.frame_length))
        self._n = 0

    def observe(self, view: BobView) -> None:
        """Accumulate Bob's events (any subset of slots, in any number of calls)."""
        self._counts = self._counts + cell_counts(view, self._protocol)
        self._n += len(view)

    def hologram(self) -> np.ndarray:
        """R of the accumulated history."""
        return self.codebook.superpose(self._counts)

    def result(self) -> dict:
        out = self.retrieve(self.hologram()[None, :], np.array([self._n]))
        return {k: (v[0].item() if isinstance(v, np.ndarray) else v) for k, v in out.items()}

    def decode(self, view: BobView) -> dict:
        """One trial: reset, accumulate ``view``, read out, reset."""
        self.reset()
        self.observe(view)
        out = self.result()
        self.reset()
        return out

    # ------------------------------------------------------------------ batches (identical maths)
    def holograms(self, views: Sequence[BobView]) -> tuple[np.ndarray, np.ndarray]:
        """(R for every view, number of events of every view); each view is its own trial."""
        counts = np.stack([cell_counts(v, self._protocol) for v in views])
        n = np.array([len(require_view(v)) for v in views])
        return self.codebook.superpose(counts), n

    def retrieve(self, holograms: np.ndarray, n_events: np.ndarray) -> dict:
        """Read the two pre-loaded cubes with records R (one row per trial)."""
        r = np.atleast_2d(holograms)
        n = np.asarray(n_events, dtype=float).reshape(-1)
        if self.config.response == "correlation":
            s0, s1 = self.pair.responses(r, "correlation")
        else:
            inner = np.real(r @ np.conj(self.prototypes).T) * self.key_norms[None, :]
            s = inner / (self.config.dimension * np.where(n > 0, n, 1.0))[:, None]
            s0, s1 = s[:, 0], s[:, 1]
        delta = s1 - s0
        tol = self.config.tie_tolerance
        tie = np.abs(delta) <= tol
        return {"s0": s0, "s1": s1, "delta": delta, "symbol": (delta > tol).astype(np.int8),
                "margin": np.abs(delta), "tie": tie, "valid": n > 0, "n": n.astype(np.int64)}

    def decode_many(self, views: Sequence[BobView]) -> dict:
        """Independent trials (no state carried between views; no batch statistics)."""
        parts = []
        for i in range(0, len(views), _CHUNK):
            r, n = self.holograms(views[i:i + _CHUNK])
            parts.append(self.retrieve(r, n))
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    def frames(self, view: BobView) -> dict:
        """Per-frame trials of one series: frame f = slots [f L, (f + 1) L), each decoded on its own."""
        v = require_view(view)
        if tuple(v.basis_catalog) != tuple(self._protocol.bob_bases):
            raise ValueError("view basis catalog differs from the agreed one")
        L = self._protocol.frame_length
        frame = v.slot // L
        nf = int(frame.max()) + 1 if len(v) else 0
        nb = len(v.basis_catalog)
        cells = (frame * nb + v.basis.astype(np.int64)) * L + (v.slot % L)
        counts = np.bincount(cells, weights=v.outcome.astype(float), minlength=nf * nb * L).reshape(nf, nb, L)
        n = np.bincount(frame, minlength=nf)
        return self.retrieve(self.codebook.superpose(counts), n)
