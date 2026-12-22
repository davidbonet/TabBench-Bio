"""Python execution defaults composed with the public JSON metadata catalog."""

from dataclasses import asdict, dataclass
from pathlib import Path

from tabbench_bio.model_metadata import PUBLIC_METADATA_FIELDS, load_model_metadata


@dataclass(frozen=True)
class ExecutionSpec:
    device: str
    environment: str = "standard"
    estimator: str | None = None
    aliases: tuple[str, ...] = ()
    hyperparameters: tuple[tuple[str, object], ...] = ()
    inner_validation: bool = False
    required_packages: tuple[str, ...] = ()
    hard_max_cells: int | None = None


@dataclass(frozen=True)
class ModelSpec:
    """Resolved compatibility view; public values are required JSON fields."""

    display: str
    category: str
    description: str
    source_url: str | None
    hidden: bool
    training_data_overlap: bool
    supported_tasks: tuple[str, ...]
    max_features: int | None
    max_classes: int | None
    device: str
    environment: str = "standard"
    estimator: str | None = None
    aliases: tuple[str, ...] = ()
    hyperparameters: tuple[tuple[str, object], ...] = ()
    inner_validation: bool = False
    required_packages: tuple[str, ...] = ()
    hard_max_cells: int | None = None


EXECUTION_REGISTRY = {
    "DUMMY": ExecutionSpec(device="cpu", estimator="tabbench_bio.models.baselines:create_dummy"),
    "KNN": ExecutionSpec(device="cpu", estimator="tabbench_bio.models.baselines:create_knn"),
    "LR": ExecutionSpec(device="cpu", estimator="tabbench_bio.models.baselines:create_lr"),
    "RF": ExecutionSpec(device="cpu", estimator="tabbench_bio.models.baselines:create_rf"),
    "XT": ExecutionSpec(device="cpu", estimator="tabbench_bio.models.baselines:create_xt"),
    "XGB": ExecutionSpec(
        device="gpu",
        estimator="tabbench_bio.models.baselines:create_xgb",
        required_packages=("xgboost",),
    ),
    "NN_TORCH": ExecutionSpec(
        device="gpu",
        estimator="tabbench_bio.models.mlp:create_mlp",
        required_packages=("torch",),
    ),
    "REALMLP": ExecutionSpec(
        device="gpu",
        estimator="tabbench_bio.models.baselines:create_realmlp",
        inner_validation=True,
        required_packages=("pytabkit", "torch"),
    ),
    "TABM": ExecutionSpec(
        device="gpu",
        estimator="tabbench_bio.models.baselines:create_tabm",
        inner_validation=True,
        required_packages=("pytabkit", "torch"),
    ),
    "FTFM": ExecutionSpec(
        device="gpu", environment="ftfm", estimator="tabbench_bio.models.ftfm:create_ftfm"
    ),
    "TABOMICS-8E": ExecutionSpec(
        device="gpu",
        environment="tabomics",
        estimator="tabbench_bio.models.tabomics:create_tabomics",
        hyperparameters=(("n_estimators", 8),),
    ),
    "CAUSILO-1.5": ExecutionSpec(
        device="gpu",
        environment="causilo15",
        estimator="tabbench_bio.models.causilo:create_causilo_15",
    ),
    "GENEICL": ExecutionSpec(
        device="gpu",
        environment="geneicl",
        estimator="tabbench_bio.models.geneicl:create_geneicl",
    ),
    "LIGHTPFN": ExecutionSpec(
        device="gpu",
        environment="lightpfn",
        estimator="tabbench_bio.models.lightpfn:create_lightpfn",
    ),
    "LIGHTPFN-2": ExecutionSpec(
        device="gpu",
        environment="lightpfn2",
        estimator="tabbench_bio.models.lightpfn_2:create_lightpfn_2",
    ),
    "KUMO-TABULAR-MEDIUM": ExecutionSpec(
        device="gpu",
        environment="kumo",
        estimator="tabbench_bio.models.kumo_tabular:create_kumo_medium",
    ),
    "KUMO-TABULAR-LARGE": ExecutionSpec(
        device="gpu",
        environment="kumo",
        estimator="tabbench_bio.models.kumo_tabular:create_kumo_large",
    ),
    "TABSIL-1.5": ExecutionSpec(
        device="gpu",
        environment="tabsil",
        estimator="tabbench_bio.models.tabsil:create_tabsil_1_5",
    ),
    "ILTM": ExecutionSpec(
        device="gpu",
        environment="iltm",
        estimator="tabbench_bio.models.iltm:create_iltm",
        inner_validation=True,
    ),
    "SELDON": ExecutionSpec(
        device="gpu",
        environment="seldon",
        estimator="tabbench_bio.models.seldon:create_seldon",
    ),
    "SELDON-MINI": ExecutionSpec(
        device="gpu",
        environment="seldon",
        estimator="tabbench_bio.models.seldon:create_seldon_mini",
    ),
    "LATTICE": ExecutionSpec(
        device="gpu",
        environment="lattice",
        estimator="tabbench_bio.models.lattice:create_lattice",
    ),
    "FIREPFN": ExecutionSpec(
        device="gpu",
        environment="firepfn",
        estimator="tabbench_bio.models.firepfn:create_firepfn",
    ),
    "TABPFN-V4-API": ExecutionSpec(
        device="cpu",
        environment="tabpfn4api",
        estimator="tabbench_bio.models.tabpfn_v4_api:create_model",
        required_packages=("tabpfn_client",),
        hard_max_cells=20_480_000_000,
    ),
    "TABPFN-V3.5": ExecutionSpec(
        device="gpu",
        environment="tabpfn35",
        estimator="tabbench_bio.models.tabpfn_v3_5:create_tabpfn_v3_5",
        aliases=("TABPFNV35",),
        required_packages=("tabpfn", "tabpfn_extensions", "torch"),
    ),
    "TABPFN-WIDE-5K-NE3": ExecutionSpec(
        device="gpu",
        estimator="tabbench_bio.models.tabpfn_wide:create_tabpfn_wide",
        hyperparameters=(("model_name", "wide-v2-5k"), ("n_estimators", 3)),
        required_packages=("tabpfnwide", "tabpfn_extensions", "torch"),
    ),
    "AUTOGLUON": ExecutionSpec(
        device="gpu",
        environment="autogluon",
        inner_validation=True,
        required_packages=(
            "autogluon.tabular",
            "catboost",
            "lightgbm",
            "xgboost",
            "pytabkit",
            "tabpfn",
            "tabicl",
            "tabdpt",
            "torch",
            "loguru",
            "einx",
            "transformers",
        ),
    ),
}


def load_registry(metadata_path: Path | None = None) -> dict[str, ModelSpec]:
    """Join validated JSON metadata with Python execution definitions."""
    metadata = load_model_metadata(metadata_path)
    missing = EXECUTION_REGISTRY.keys() - metadata.keys()
    if missing:
        raise ValueError(f"Missing public metadata for execution models: {sorted(missing)}")
    registry = {}
    for key, execution in EXECUTION_REGISTRY.items():
        public = {field: metadata[key][field] for field in PUBLIC_METADATA_FIELDS}
        public["supported_tasks"] = tuple(public["supported_tasks"])
        registry[key] = ModelSpec(**public, **asdict(execution))
    return registry


_PUBLIC_METADATA = load_model_metadata()
MODEL_REGISTRY = load_registry()
MODEL_ALIASES = {alias: key for key, spec in EXECUTION_REGISTRY.items() for alias in spec.aliases}
MODEL_CATEGORY = {key: entry["category"] for key, entry in _PUBLIC_METADATA.items()}
MODEL_DISPLAY = {key: entry["display"] for key, entry in _PUBLIC_METADATA.items()}
REGULAR_MAX_FEATURES = {
    key: spec.max_features for key, spec in MODEL_REGISTRY.items() if spec.max_features is not None
}


def canonical_model_key(key: str) -> str:
    key = key.upper()
    return MODEL_ALIASES[key] if key in MODEL_ALIASES else key


def model_entry(entry: dict) -> dict:
    key = canonical_model_key(entry["key"])
    parent = canonical_model_key(entry["base_model"]) if "base_model" in entry else key
    defaults = {}
    if parent in EXECUTION_REGISTRY:
        spec = EXECUTION_REGISTRY[parent]
        defaults = {"environment": spec.environment, "device": spec.device}
    return {**defaults, **entry, "key": key}
