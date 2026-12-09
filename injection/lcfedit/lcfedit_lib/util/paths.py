"""Relocatable path resolution for the fingerprints project.

All scripts resolve data/model/hparams locations through project_root(), which
honours the FINGERPRINTS_ROOT environment variable and otherwise derives the
root from this file's own location. On another machine, unpack the tree
anywhere and set FINGERPRINTS_ROOT to its root; no source edits required.

Note: models and large stats are NOT bundled with the code package; they must
exist under <root>/models and <root>/LCFEdit (see experiments/README.md).
"""
import os
from pathlib import Path

# experiments/injection (this file lives at .../injection/lcfedit/lcfedit_lib/util/paths.py)
_INJECTION_DIR = Path(__file__).resolve().parents[3]


def _derive_default_root() -> Path:
    """.../experiments 的上一级 = fingerprints 项目根（models/ 与 LCFEdit/ 的所在层）。

    paths.py -> util(0) -> lcfedit_lib(1) -> lcfedit(2) -> injection(3) -> experiments(4)
    -> 项目根(5)。
    """
    return Path(__file__).resolve().parents[5]


def project_root() -> Path:
    """Root of the fingerprints tree (env-overridable)."""
    return Path(os.environ.get("FINGERPRINTS_ROOT") or _derive_default_root())


def lcfedit_root() -> Path:
    """<root>/LCFEdit — hparams / stats / data."""
    return project_root() / "LCFEdit"


def models_root() -> Path:
    """<root>/models — base and injected model checkpoints."""
    return project_root() / "models"


def hparams_dir() -> Path:
    """AlphaEdit/LCFEdit hyperparameter JSONs.

    Prefers the canonical <root>/LCFEdit/hparams/AlphaEdit when present;
    otherwise falls back to the vendored copy shipped with the code package
    (experiments/injection/hparams) for a relocatable install.
    """
    primary = lcfedit_root() / "hparams" / "AlphaEdit"
    if primary.exists():
        return primary
    return _INJECTION_DIR / "hparams"


def stats_dir() -> Path:
    """Per-model mom2 covariance stats."""
    return lcfedit_root() / "stats"


def fp_data_dir() -> Path:
    """Constructed fingerprint JSONs + wiki text cache."""
    return lcfedit_root() / "data"
