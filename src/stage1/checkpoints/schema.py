"""Dataclasses, validation rules, and canonical state_dict key specs for H-JEPA bundles.

All Stage I modules consume architecture dimensions dynamically from `model_manifest.yaml`
parsed via `BundleManifest`. No checkpoint-specific dimensions are hardcoded anywhere in
the core pipeline.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import yaml

SCHEMA_VERSION = "1.0.0"
MODULE_NAMES: Tuple[str, ...] = ("E1", "E2", "E3", "A1", "A2", "A3", "P1", "P2", "P3")
REQUIRED_STRIDES: Tuple[int, int, int] = (1, 2, 2)
DEFAULT_SCHEMA_PATH = Path("configs/stage1/schemas/model_manifest.schema.json")


class ManifestValidationError(ValueError):
    """Raised when a bundle manifest violates the canonical Stage I contract."""


@dataclass(frozen=True)
class ProvenanceSpec:
    origin: str
    created_at: str
    description: str
    author: str = ""
    repo_url: str = ""
    commit_or_version: str = ""
    source_checkpoint_path: str = ""
    source_checkpoint_sha256: str = ""
    training_domain: str = ""


@dataclass(frozen=True)
class HierarchySpec:
    num_levels: int
    temporal_strides: Tuple[int, int, int]
    latent_dims: Tuple[int, int, int]
    window_sizes: Tuple[int, int, int]
    action_offsets: Tuple[int, int, int]
    horizons: Tuple[int, int, int]
    action_embed_dims: Optional[Tuple[int, int, int]] = None


@dataclass(frozen=True)
class InputSpec:
    modality: str
    in_channels: int
    image_height: int
    image_width: int
    use_depth: bool
    mean: Tuple[float, float, float]
    std: Tuple[float, float, float]
    value_range: Tuple[float, float] = (0.0, 1.0)


@dataclass(frozen=True)
class ActionSpec:
    action_dim: int
    names: Tuple[str, ...]
    mean: Tuple[float, ...]
    std: Tuple[float, ...]
    low: Optional[Tuple[float, ...]] = None
    high: Optional[Tuple[float, ...]] = None


@dataclass(frozen=True)
class AdaLNSpec:
    enabled: bool
    modulation_outputs: int = 6
    cond_activation: str = "silu"
    eps: float = 1e-6


@dataclass(frozen=True)
class E1ModuleSpec:
    arch_type: str
    patch_size: int
    embed_dim: int
    num_blocks: int
    num_heads: int
    mlp_ratio: float
    out_dim: int
    use_cls_token: bool = True
    norm_eps: float = 1e-6
    qkv_bias: bool = True


@dataclass(frozen=True)
class LatentEncoderSpec:
    arch_type: str
    in_dim: int
    hidden_dim: int
    out_dim: int
    window_size: int
    stride: int
    norm_eps: float = 1e-6


@dataclass(frozen=True)
class ActionEncoderSpec:
    arch_type: str
    in_dim: int
    hidden_dim: int
    out_dim: int
    interval_size: int
    stride: int
    norm_eps: float = 1e-6


@dataclass(frozen=True)
class PredictorSpec:
    arch_type: str
    in_dim: int
    action_dim: int
    embed_dim: int
    num_blocks: int
    num_heads: int
    mlp_ratio: float
    out_dim: int
    max_seq_len: int
    causal: bool = True
    norm_eps: float = 1e-6
    qkv_bias: bool = True


@dataclass(frozen=True)
class BundleManifest:
    schema_version: str
    source_tag: str
    provenance: ProvenanceSpec
    weights_file: str
    weights_sha256: str
    dtype: str
    hierarchy: HierarchySpec
    input_spec: InputSpec
    action_spec: ActionSpec
    adaln_spec: AdaLNSpec
    e1: E1ModuleSpec
    e2: LatentEncoderSpec
    e3: LatentEncoderSpec
    a1: ActionEncoderSpec
    a2: ActionEncoderSpec
    a3: ActionEncoderSpec
    p1: PredictorSpec
    p2: PredictorSpec
    p3: PredictorSpec
    synthetic_test_only: bool = False
    raw: Dict[str, Any] = field(default_factory=dict, repr=False)

    def get_state_encoder_spec(self, level: int):
        if level == 1:
            return self.e1
        if level == 2:
            return self.e2
        if level == 3:
            return self.e3
        raise ValueError(f"Invalid level {level}; expected 1, 2, or 3.")

    def get_action_encoder_spec(self, level: int) -> ActionEncoderSpec:
        if level == 1:
            return self.a1
        if level == 2:
            return self.a2
        if level == 3:
            return self.a3
        raise ValueError(f"Invalid level {level}; expected 1, 2, or 3.")

    def get_predictor_spec(self, level: int) -> PredictorSpec:
        if level == 1:
            return self.p1
        if level == 2:
            return self.p2
        if level == 3:
            return self.p3
        raise ValueError(f"Invalid level {level}; expected 1, 2, or 3.")

    def num_patches(self) -> int:
        gh = self.input_spec.image_height // self.e1.patch_size
        gw = self.input_spec.image_width // self.e1.patch_size
        return gh * gw

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "source_tag": self.source_tag,
            "synthetic_test_only": self.synthetic_test_only,
            "provenance": {
                "origin": self.provenance.origin,
                "author": self.provenance.author,
                "repo_url": self.provenance.repo_url,
                "commit_or_version": self.provenance.commit_or_version,
                "source_checkpoint_path": self.provenance.source_checkpoint_path,
                "source_checkpoint_sha256": self.provenance.source_checkpoint_sha256,
                "training_domain": self.provenance.training_domain,
                "created_at": self.provenance.created_at,
                "description": self.provenance.description,
            },
            "weights_file": self.weights_file,
            "weights_sha256": self.weights_sha256,
            "dtype": self.dtype,
            "hierarchy": {
                "num_levels": self.hierarchy.num_levels,
                "temporal_strides": list(self.hierarchy.temporal_strides),
                "latent_dims": list(self.hierarchy.latent_dims),
                "action_embed_dims": list(self.hierarchy.action_embed_dims)
                if self.hierarchy.action_embed_dims is not None
                else [self.a1.out_dim, self.a2.out_dim, self.a3.out_dim],
                "window_sizes": list(self.hierarchy.window_sizes),
                "action_offsets": list(self.hierarchy.action_offsets),
                "horizons": list(self.hierarchy.horizons),
            },
            "input_spec": {
                "modality": self.input_spec.modality,
                "in_channels": self.input_spec.in_channels,
                "image_height": self.input_spec.image_height,
                "image_width": self.input_spec.image_width,
                "use_depth": self.input_spec.use_depth,
                "value_range": list(self.input_spec.value_range),
                "mean": list(self.input_spec.mean),
                "std": list(self.input_spec.std),
            },
            "action_spec": {
                "action_dim": self.action_spec.action_dim,
                "names": list(self.action_spec.names),
                **({"low": list(self.action_spec.low)} if self.action_spec.low is not None else {}),
                **({"high": list(self.action_spec.high)} if self.action_spec.high is not None else {}),
                "mean": list(self.action_spec.mean),
                "std": list(self.action_spec.std),
            },
            "adaln_spec": {
                "enabled": self.adaln_spec.enabled,
                "modulation_outputs": self.adaln_spec.modulation_outputs,
                "cond_activation": self.adaln_spec.cond_activation,
                "eps": self.adaln_spec.eps,
            },
            "modules": {
                "E1": {
                    "arch_type": self.e1.arch_type,
                    "patch_size": self.e1.patch_size,
                    "embed_dim": self.e1.embed_dim,
                    "num_blocks": self.e1.num_blocks,
                    "num_heads": self.e1.num_heads,
                    "mlp_ratio": self.e1.mlp_ratio,
                    "out_dim": self.e1.out_dim,
                    "use_cls_token": self.e1.use_cls_token,
                    "norm_eps": self.e1.norm_eps,
                    "qkv_bias": self.e1.qkv_bias,
                },
                "E2": self._latent_dict(self.e2),
                "E3": self._latent_dict(self.e3),
                "A1": self._action_dict(self.a1),
                "A2": self._action_dict(self.a2),
                "A3": self._action_dict(self.a3),
                "P1": self._pred_dict(self.p1),
                "P2": self._pred_dict(self.p2),
                "P3": self._pred_dict(self.p3),
            },
        }

    @staticmethod
    def _latent_dict(s: LatentEncoderSpec) -> Dict[str, Any]:
        return {
            "arch_type": s.arch_type,
            "in_dim": s.in_dim,
            "hidden_dim": s.hidden_dim,
            "out_dim": s.out_dim,
            "window_size": s.window_size,
            "stride": s.stride,
            "norm_eps": s.norm_eps,
        }

    @staticmethod
    def _action_dict(s: ActionEncoderSpec) -> Dict[str, Any]:
        return {
            "arch_type": s.arch_type,
            "in_dim": s.in_dim,
            "hidden_dim": s.hidden_dim,
            "out_dim": s.out_dim,
            "interval_size": s.interval_size,
            "stride": s.stride,
            "norm_eps": s.norm_eps,
        }

    @staticmethod
    def _pred_dict(s: PredictorSpec) -> Dict[str, Any]:
        return {
            "arch_type": s.arch_type,
            "in_dim": s.in_dim,
            "action_dim": s.action_dim,
            "embed_dim": s.embed_dim,
            "num_blocks": s.num_blocks,
            "num_heads": s.num_heads,
            "mlp_ratio": s.mlp_ratio,
            "out_dim": s.out_dim,
            "max_seq_len": s.max_seq_len,
            "causal": s.causal,
            "norm_eps": s.norm_eps,
            "qkv_bias": s.qkv_bias,
        }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _require(mapping: Mapping[str, Any], keys: List[str], ctx: str) -> None:
    for k in keys:
        if k not in mapping:
            raise ManifestValidationError(f"Missing required field '{ctx}.{k}'")


def _check_positive_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise ManifestValidationError(f"Field '{name}' must be a positive integer, got {val!r}")
    return val


def validate_manifest_dict(data: Mapping[str, Any]) -> None:
    """Validate manifest dictionary strictly against the Stage I contract (no external deps)."""
    if not isinstance(data, Mapping):
        raise ManifestValidationError("Manifest root must be a YAML/JSON object.")

    allowed_top = {
        "schema_version",
        "source_tag",
        "synthetic_test_only",
        "provenance",
        "weights_file",
        "weights_sha256",
        "dtype",
        "hierarchy",
        "input_spec",
        "action_spec",
        "adaln_spec",
        "modules",
    }
    extra_top = set(data.keys()) - allowed_top
    if extra_top:
        raise ManifestValidationError(f"Unexpected top-level fields: {sorted(extra_top)}")

    _require(
        data,
        [
            "schema_version",
            "source_tag",
            "provenance",
            "weights_file",
            "weights_sha256",
            "dtype",
            "hierarchy",
            "input_spec",
            "action_spec",
            "adaln_spec",
            "modules",
        ],
        "manifest",
    )

    if data["schema_version"] != SCHEMA_VERSION:
        raise ManifestValidationError(
            f"Unsupported schema_version {data['schema_version']!r}; expected {SCHEMA_VERSION!r}"
        )

    if not isinstance(data["source_tag"], str) or not re.match(r"^[a-z0-9][a-z0-9_-]*$", data["source_tag"]):
        raise ManifestValidationError(f"Invalid source_tag: {data['source_tag']!r}")

    weights_file = data["weights_file"]
    if not isinstance(weights_file, str) or not re.match(r"^[A-Za-z0-9_.-]+\.(safetensors|pt)$", weights_file):
        raise ManifestValidationError(
            f"Invalid weights_file {weights_file!r}; must end with .safetensors or .pt"
        )

    sha = data["weights_sha256"]
    if not isinstance(sha, str) or not re.match(r"^[a-f0-9]{64}$", sha):
        raise ManifestValidationError(f"Invalid weights_sha256 {sha!r}; expected 64-char lowercase hex")

    if data["dtype"] not in ("float32", "float16", "bfloat16"):
        raise ManifestValidationError(f"Unsupported dtype {data['dtype']!r}")

    prov = data["provenance"]
    _require(prov, ["origin", "created_at", "description"], "provenance")

    hier = data["hierarchy"]
    _require(
        hier,
        ["num_levels", "temporal_strides", "latent_dims", "window_sizes", "action_offsets", "horizons"],
        "hierarchy",
    )
    if hier["num_levels"] != 3:
        raise ManifestValidationError(f"hierarchy.num_levels must be 3, got {hier['num_levels']!r}")
    if tuple(hier["temporal_strides"]) != REQUIRED_STRIDES:
        raise ManifestValidationError(
            f"hierarchy.temporal_strides must be {list(REQUIRED_STRIDES)}, got {hier['temporal_strides']!r}"
        )
    for field_name in ("latent_dims", "window_sizes", "action_offsets", "horizons"):
        vals = hier[field_name]
        if not isinstance(vals, list) or len(vals) != 3:
            raise ManifestValidationError(f"hierarchy.{field_name} must be a list of 3 integers")

    inp = data["input_spec"]
    _require(inp, ["modality", "in_channels", "image_height", "image_width", "use_depth", "mean", "std"], "input_spec")
    if inp["modality"] != "rgb_monocular":
        raise ManifestValidationError(f"input_spec.modality must be 'rgb_monocular', got {inp['modality']!r}")
    if inp["in_channels"] != 3:
        raise ManifestValidationError(f"input_spec.in_channels must be 3, got {inp['in_channels']!r}")
    if inp["use_depth"] is not False:
        raise ManifestValidationError("input_spec.use_depth must be false (RGB monocular only).")
    if len(inp["mean"]) != 3 or len(inp["std"]) != 3 or any(s <= 0 for s in inp["std"]):
        raise ManifestValidationError("input_spec.mean/std must have 3 floats with std > 0.")

    act = data["action_spec"]
    _require(act, ["action_dim", "names", "mean", "std"], "action_spec")
    adim = _check_positive_int(act["action_dim"], "action_spec.action_dim")
    if len(act["names"]) != adim or len(act["mean"]) != adim or len(act["std"]) != adim:
        raise ManifestValidationError("action_spec.names/mean/std must match action_dim length.")
    if any(s <= 0 for s in act["std"]):
        raise ManifestValidationError("action_spec.std entries must be > 0.")

    adaln = data["adaln_spec"]
    _require(adaln, ["enabled", "modulation_outputs", "cond_activation"], "adaln_spec")
    if adaln["modulation_outputs"] not in (4, 6):
        raise ManifestValidationError("adaln_spec.modulation_outputs must be 4 or 6.")
    if adaln["cond_activation"] not in ("silu", "gelu", "relu", "none"):
        raise ManifestValidationError(f"Unsupported adaln_spec.cond_activation: {adaln['cond_activation']!r}")

    mods = data["modules"]
    _require(mods, list(MODULE_NAMES), "modules")
    extra_mods = set(mods.keys()) - set(MODULE_NAMES)
    if extra_mods:
        raise ManifestValidationError(f"Unexpected module keys in manifest.modules: {sorted(extra_mods)}")

    e1 = mods["E1"]
    _require(e1, ["arch_type", "patch_size", "embed_dim", "num_blocks", "num_heads", "mlp_ratio", "out_dim", "use_cls_token"], "modules.E1")
    if e1["arch_type"] != "vit":
        raise ManifestValidationError("modules.E1.arch_type must be 'vit'")
    if e1["embed_dim"] % e1["num_heads"] != 0:
        raise ManifestValidationError("modules.E1.embed_dim must be divisible by num_heads")
    if inp["image_height"] % e1["patch_size"] != 0 or inp["image_width"] % e1["patch_size"] != 0:
        raise ManifestValidationError(
            f"image_size ({inp['image_height']}x{inp['image_width']}) must be divisible by E1.patch_size ({e1['patch_size']})"
        )

    for lvl, name in ((2, "E2"), (3, "E3")):
        m = mods[name]
        _require(m, ["arch_type", "in_dim", "hidden_dim", "out_dim", "window_size", "stride"], f"modules.{name}")
        if m["arch_type"] != "mlp":
            raise ManifestValidationError(f"modules.{name}.arch_type must be 'mlp'")
        if m["stride"] != REQUIRED_STRIDES[lvl - 1]:
            raise ManifestValidationError(f"modules.{name}.stride must be {REQUIRED_STRIDES[lvl - 1]}")
        expected_in = hier["latent_dims"][lvl - 2] * m["window_size"]
        if m["in_dim"] != expected_in:
            raise ManifestValidationError(
                f"modules.{name}.in_dim ({m['in_dim']}) != latent_dims[{lvl-2}] * window_size ({expected_in})"
            )

    for lvl, name in ((1, "A1"), (2, "A2"), (3, "A3")):
        m = mods[name]
        _require(m, ["arch_type", "in_dim", "hidden_dim", "out_dim", "interval_size", "stride"], f"modules.{name}")
        if m["arch_type"] != "mlp":
            raise ManifestValidationError(f"modules.{name}.arch_type must be 'mlp'")
        if m["stride"] != REQUIRED_STRIDES[lvl - 1]:
            raise ManifestValidationError(f"modules.{name}.stride must be {REQUIRED_STRIDES[lvl - 1]}")

    if mods["A1"]["in_dim"] != adim * mods["A1"]["interval_size"]:
        raise ManifestValidationError("modules.A1.in_dim must equal action_dim * interval_size")
    if mods["A2"]["in_dim"] != mods["A1"]["out_dim"] * mods["A2"]["interval_size"]:
        raise ManifestValidationError("modules.A2.in_dim must equal A1.out_dim * A2.interval_size")
    if mods["A3"]["in_dim"] != mods["A2"]["out_dim"] * mods["A3"]["interval_size"]:
        raise ManifestValidationError("modules.A3.in_dim must equal A2.out_dim * A3.interval_size")

    for lvl, name in ((1, "P1"), (2, "P2"), (3, "P3")):
        m = mods[name]
        _require(
            m,
            ["arch_type", "in_dim", "action_dim", "embed_dim", "num_blocks", "num_heads", "mlp_ratio", "out_dim", "max_seq_len", "causal"],
            f"modules.{name}",
        )
        if m["arch_type"] != "causal_transformer":
            raise ManifestValidationError(f"modules.{name}.arch_type must be 'causal_transformer'")
        if m["causal"] is not True:
            raise ManifestValidationError(f"modules.{name}.causal must be true")
        if m["embed_dim"] % m["num_heads"] != 0:
            raise ManifestValidationError(f"modules.{name}.embed_dim must be divisible by num_heads")
        if m["in_dim"] != hier["latent_dims"][lvl - 1]:
            raise ManifestValidationError(f"modules.{name}.in_dim must match hierarchy.latent_dims[{lvl-1}]")
        if m["out_dim"] != hier["latent_dims"][lvl - 1]:
            raise ManifestValidationError(f"modules.{name}.out_dim must match hierarchy.latent_dims[{lvl-1}]")
        if m["action_dim"] != mods[f"A{lvl}"]["out_dim"]:
            raise ManifestValidationError(f"modules.{name}.action_dim must match A{lvl}.out_dim")


def _dict_to_manifest(data: Dict[str, Any]) -> BundleManifest:
    validate_manifest_dict(data)
    prov = data["provenance"]
    hier = data["hierarchy"]
    inp = data["input_spec"]
    act = data["action_spec"]
    adaln = data["adaln_spec"]
    mods = data["modules"]

    return BundleManifest(
        schema_version=data["schema_version"],
        source_tag=data["source_tag"],
        synthetic_test_only=bool(data.get("synthetic_test_only", False)),
        provenance=ProvenanceSpec(
            origin=prov["origin"],
            created_at=prov["created_at"],
            description=prov["description"],
            author=prov.get("author", ""),
            repo_url=prov.get("repo_url", ""),
            commit_or_version=prov.get("commit_or_version", ""),
            source_checkpoint_path=prov.get("source_checkpoint_path", ""),
            source_checkpoint_sha256=prov.get("source_checkpoint_sha256", ""),
            training_domain=prov.get("training_domain", ""),
        ),
        weights_file=data["weights_file"],
        weights_sha256=data["weights_sha256"],
        dtype=data["dtype"],
        hierarchy=HierarchySpec(
            num_levels=int(hier["num_levels"]),
            temporal_strides=tuple(int(x) for x in hier["temporal_strides"]),  # type: ignore[arg-type]
            latent_dims=tuple(int(x) for x in hier["latent_dims"]),  # type: ignore[arg-type]
            window_sizes=tuple(int(x) for x in hier["window_sizes"]),  # type: ignore[arg-type]
            action_offsets=tuple(int(x) for x in hier["action_offsets"]),  # type: ignore[arg-type]
            horizons=tuple(int(x) for x in hier["horizons"]),  # type: ignore[arg-type]
            action_embed_dims=tuple(int(x) for x in hier["action_embed_dims"])  # type: ignore[arg-type]
            if "action_embed_dims" in hier
            else None,
        ),
        input_spec=InputSpec(
            modality=inp["modality"],
            in_channels=int(inp["in_channels"]),
            image_height=int(inp["image_height"]),
            image_width=int(inp["image_width"]),
            use_depth=bool(inp["use_depth"]),
            mean=tuple(float(x) for x in inp["mean"]),  # type: ignore[arg-type]
            std=tuple(float(x) for x in inp["std"]),  # type: ignore[arg-type]
            value_range=tuple(float(x) for x in inp.get("value_range", [0.0, 1.0])),  # type: ignore[arg-type]
        ),
        action_spec=ActionSpec(
            action_dim=int(act["action_dim"]),
            names=tuple(str(x) for x in act["names"]),
            mean=tuple(float(x) for x in act["mean"]),
            std=tuple(float(x) for x in act["std"]),
            low=tuple(float(x) for x in act["low"]) if "low" in act else None,
            high=tuple(float(x) for x in act["high"]) if "high" in act else None,
        ),
        adaln_spec=AdaLNSpec(
            enabled=bool(adaln["enabled"]),
            modulation_outputs=int(adaln["modulation_outputs"]),
            cond_activation=str(adaln["cond_activation"]),
            eps=float(adaln.get("eps", 1e-6)),
        ),
        e1=E1ModuleSpec(
            arch_type=mods["E1"]["arch_type"],
            patch_size=int(mods["E1"]["patch_size"]),
            embed_dim=int(mods["E1"]["embed_dim"]),
            num_blocks=int(mods["E1"]["num_blocks"]),
            num_heads=int(mods["E1"]["num_heads"]),
            mlp_ratio=float(mods["E1"]["mlp_ratio"]),
            out_dim=int(mods["E1"]["out_dim"]),
            use_cls_token=bool(mods["E1"]["use_cls_token"]),
            norm_eps=float(mods["E1"].get("norm_eps", 1e-6)),
            qkv_bias=bool(mods["E1"].get("qkv_bias", True)),
        ),
        e2=LatentEncoderSpec(**{**mods["E2"], "norm_eps": float(mods["E2"].get("norm_eps", 1e-6))}),
        e3=LatentEncoderSpec(**{**mods["E3"], "norm_eps": float(mods["E3"].get("norm_eps", 1e-6))}),
        a1=ActionEncoderSpec(**{**mods["A1"], "norm_eps": float(mods["A1"].get("norm_eps", 1e-6))}),
        a2=ActionEncoderSpec(**{**mods["A2"], "norm_eps": float(mods["A2"].get("norm_eps", 1e-6))}),
        a3=ActionEncoderSpec(**{**mods["A3"], "norm_eps": float(mods["A3"].get("norm_eps", 1e-6))}),
        p1=PredictorSpec(**{**mods["P1"], "norm_eps": float(mods["P1"].get("norm_eps", 1e-6)), "qkv_bias": bool(mods["P1"].get("qkv_bias", True))}),
        p2=PredictorSpec(**{**mods["P2"], "norm_eps": float(mods["P2"].get("norm_eps", 1e-6)), "qkv_bias": bool(mods["P2"].get("qkv_bias", True))}),
        p3=PredictorSpec(**{**mods["P3"], "norm_eps": float(mods["P3"].get("norm_eps", 1e-6)), "qkv_bias": bool(mods["P3"].get("qkv_bias", True))}),
        raw=data,
    )


def load_manifest(path: Path) -> BundleManifest:
    path = Path(path)
    if path.is_dir():
        path = path / "model_manifest.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) if path.suffix in (".yaml", ".yml") else json.load(f)
    return _dict_to_manifest(data)


def save_manifest(manifest: BundleManifest, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(manifest.to_dict(), f, sort_keys=False, allow_unicode=True)
    return path


def expected_canonical_keys(manifest: BundleManifest) -> Dict[str, Tuple[int, ...]]:
    """Return exact mapping of canonical state_dict keys -> tensor shapes for all 9 modules."""
    shapes: Dict[str, Tuple[int, ...]] = {}

    # E1: ViT Visual Encoder
    e1 = manifest.e1
    n_patches = manifest.num_patches()
    seq_len_e1 = n_patches + (1 if e1.use_cls_token else 0)
    d = e1.embed_dim
    mlp_h = int(round(d * e1.mlp_ratio))
    c_in = manifest.input_spec.in_channels
    p = e1.patch_size

    shapes["E1.patch_embed.proj.weight"] = (d, c_in, p, p)
    shapes["E1.patch_embed.proj.bias"] = (d,)
    if e1.use_cls_token:
        shapes["E1.cls_token"] = (1, 1, d)
    shapes["E1.pos_embed"] = (1, seq_len_e1, d)
    for i in range(e1.num_blocks):
        pre = f"E1.blocks.{i}"
        shapes[f"{pre}.norm1.weight"] = (d,)
        shapes[f"{pre}.norm1.bias"] = (d,)
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            shapes[f"{pre}.attn.{proj}.weight"] = (d, d)
            if e1.qkv_bias or proj == "out_proj":
                shapes[f"{pre}.attn.{proj}.bias"] = (d,)
        shapes[f"{pre}.norm2.weight"] = (d,)
        shapes[f"{pre}.norm2.bias"] = (d,)
        shapes[f"{pre}.mlp.fc1.weight"] = (mlp_h, d)
        shapes[f"{pre}.mlp.fc1.bias"] = (mlp_h,)
        shapes[f"{pre}.mlp.fc2.weight"] = (d, mlp_h)
        shapes[f"{pre}.mlp.fc2.bias"] = (d,)
    shapes["E1.norm.weight"] = (d,)
    shapes["E1.norm.bias"] = (d,)
    shapes["E1.out_proj.weight"] = (e1.out_dim, d)
    shapes["E1.out_proj.bias"] = (e1.out_dim,)

    # E2, E3: Compositional Latent Encoders (MLP)
    for name, spec in (("E2", manifest.e2), ("E3", manifest.e3)):
        shapes[f"{name}.in_norm.weight"] = (spec.in_dim,)
        shapes[f"{name}.in_norm.bias"] = (spec.in_dim,)
        shapes[f"{name}.fc1.weight"] = (spec.hidden_dim, spec.in_dim)
        shapes[f"{name}.fc1.bias"] = (spec.hidden_dim,)
        shapes[f"{name}.fc2.weight"] = (spec.out_dim, spec.hidden_dim)
        shapes[f"{name}.fc2.bias"] = (spec.out_dim,)
        shapes[f"{name}.out_norm.weight"] = (spec.out_dim,)
        shapes[f"{name}.out_norm.bias"] = (spec.out_dim,)

    # A1, A2, A3: Action Encoders (MLP)
    for name, spec in (("A1", manifest.a1), ("A2", manifest.a2), ("A3", manifest.a3)):
        shapes[f"{name}.fc1.weight"] = (spec.hidden_dim, spec.in_dim)
        shapes[f"{name}.fc1.bias"] = (spec.hidden_dim,)
        shapes[f"{name}.fc2.weight"] = (spec.out_dim, spec.hidden_dim)
        shapes[f"{name}.fc2.bias"] = (spec.out_dim,)
        shapes[f"{name}.out_norm.weight"] = (spec.out_dim,)
        shapes[f"{name}.out_norm.bias"] = (spec.out_dim,)

    # P1, P2, P3: Causal Action-Conditioned Transformer Predictors
    adaln_mult = manifest.adaln_spec.modulation_outputs
    for name, spec in (("P1", manifest.p1), ("P2", manifest.p2), ("P3", manifest.p3)):
        pd = spec.embed_dim
        ph = int(round(pd * spec.mlp_ratio))
        shapes[f"{name}.in_proj.weight"] = (pd, spec.in_dim)
        shapes[f"{name}.in_proj.bias"] = (pd,)
        shapes[f"{name}.pos_embed"] = (1, spec.max_seq_len, pd)
        shapes[f"{name}.action_proj.weight"] = (pd, spec.action_dim)
        shapes[f"{name}.action_proj.bias"] = (pd,)
        for i in range(spec.num_blocks):
            pre = f"{name}.blocks.{i}"
            shapes[f"{pre}.norm1.weight"] = (pd,)
            shapes[f"{pre}.norm1.bias"] = (pd,)
            if manifest.adaln_spec.enabled:
                shapes[f"{pre}.adaln.linear.weight"] = (adaln_mult * pd, pd)
                shapes[f"{pre}.adaln.linear.bias"] = (adaln_mult * pd,)
            for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
                shapes[f"{pre}.attn.{proj}.weight"] = (pd, pd)
                if spec.qkv_bias or proj == "out_proj":
                    shapes[f"{pre}.attn.{proj}.bias"] = (pd,)
            shapes[f"{pre}.norm2.weight"] = (pd,)
            shapes[f"{pre}.norm2.bias"] = (pd,)
            shapes[f"{pre}.mlp.fc1.weight"] = (ph, pd)
            shapes[f"{pre}.mlp.fc1.bias"] = (ph,)
            shapes[f"{pre}.mlp.fc2.weight"] = (pd, ph)
            shapes[f"{pre}.mlp.fc2.bias"] = (pd,)
        shapes[f"{name}.norm.weight"] = (pd,)
        shapes[f"{name}.norm.bias"] = (pd,)
        shapes[f"{name}.out_proj.weight"] = (spec.out_dim, pd)
        shapes[f"{name}.out_proj.bias"] = (spec.out_dim,)

    return shapes
