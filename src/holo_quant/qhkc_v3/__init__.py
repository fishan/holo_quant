"""qhkc_v3 -- validation studies of QHKC-sim v3 (docs/qhkc_sim_v3/). The only place where the simulator
under test (``qhkc_sim``) and the independent reference engines (``qhkc_ref``) meet."""

SEED_RANGE = (5201, 5399)
RESERVED = frozenset({20261125, 20261126, 20261127, 20261128, 20261130})


def check_seed(seed: int) -> int:
    """Exploratory v3 range only (agreed 2026-12-25); reserved confirmatory seeds are refused."""
    seed = int(seed)
    if seed in RESERVED or not SEED_RANGE[0] <= seed <= SEED_RANGE[1]:
        raise ValueError(f"seed {seed} is outside the v3 range {SEED_RANGE}")
    return seed
