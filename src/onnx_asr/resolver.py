"""Resolve model files from local directories or Hugging Face Hub."""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from glob import has_magic
from pathlib import Path
from typing import Generic, Self, TypeAlias, TypedDict, TypeVar, Unpack, cast

from onnx_asr.utils import (
    InvalidModelTypeInConfigError,
    ModelFileNotFoundError,
    ModelNotSupportedError,
    ModelPathNotDirectoryError,
    MoreThanOneModelFileFoundError,
    NoModelNameOrPathSpecifiedError,
)

T = TypeVar("T")
T_co = TypeVar("T_co", covariant=True)


class ResolverOptions(TypedDict, total=False):
    """Keyword options forwarded to the resolver."""

    local_dir: str | Path | None
    repo_id: str | None
    revision: str | None
    subfolder: str | None
    offline: bool | None


@dataclass(frozen=True)
class OptionalFile:
    """A glob pattern whose role is omitted when no file matches."""

    pattern: str


FilePattern: TypeAlias = str | OptionalFile


@dataclass(frozen=True)
class ModelSpec(Generic[T_co]):
    """Describe the implementation and file layout of a model export.

    Attributes:
        model_type: Class used to instantiate the model.
        file_patterns: Callable that takes a quantization name (or `None` for the
            default) and returns file roles mapped to glob patterns relative to the
            model directory. Wrap a pattern in `OptionalFile` to allow a missing file.
        repo_id: Default Hugging Face repository when this specification is selected
            directly, not when it is inferred from `config.json`.
        revision: Default Hub branch, tag, or commit.
        subfolder: Default directory containing the export.
        quantization: Default quantization variant of the export.

    """

    model_type: type[T_co]
    file_patterns: Callable[[str | None], Mapping[str, FilePattern]]
    repo_id: str | None = None
    revision: str | None = None
    subfolder: str | None = None
    quantization: str | None = None


@dataclass(frozen=True)
class ModelFiles:
    """Local paths by role, parsed export configuration and optional model card metadata."""

    paths: dict[str, Path]
    config: dict[str, object] = field(default_factory=dict)
    metadata: dict[str, object] = field(default_factory=dict)


class Resolver(Generic[T]):
    """Select a model specification and locate its files locally or on the Hub."""

    def __init__(
        self,
        models: ModelSpec[T] | Mapping[str, ModelSpec[T]],
        *,
        local_dir: str | Path | None = None,
        repo_id: str | None = None,
        revision: str | None = None,
        subfolder: str | None = None,
        offline: bool | None = None,
    ):
        """Create a resolver for a model source.

        Args:
            models: A fixed model specification or a mapping of names to specifications.
                When inferring from the source, use `model_type` from `config.json` as the lookup key.
            local_dir: Local directory or download destination.
            repo_id: Explicit Hub repository ID, overriding any specification default.
            revision: Hub branch, tag, or commit hash. Ignored for local files.
            subfolder: Exact relative directory within the repository or local directory.
                `None` uses the default subfolder, and `""` selects the root.
            offline: Use only local files or the Hub cache if true. If false, a Hub
                repository is required. If omitted, use offline mode when the local
                directory already exists.

        """
        if isinstance(models, Mapping):
            model_spec, model_specs = None, models
        else:
            model_spec, model_specs = models, None

        if model_spec is not None and (repo_id is None or repo_id == model_spec.repo_id):
            repo_id = model_spec.repo_id
            if revision is None:
                revision = model_spec.revision
            if subfolder is None:
                subfolder = model_spec.subfolder

        self.repo_id = repo_id
        self.revision = revision
        self.subfolder = self._validate_subfolder(subfolder)

        self.local_dir = Path(local_dir) if local_dir is not None else None
        if self.local_dir is not None and self.local_dir.exists() and not self.local_dir.is_dir():
            raise ModelPathNotDirectoryError(self.local_dir)

        self.offline = offline if offline is not None else self.local_dir is not None and self.local_dir.exists()

        if not (self.repo_id or (self.offline and self.local_dir)):
            raise NoModelNameOrPathSpecifiedError

        if model_spec:
            self.model_spec = model_spec
        else:
            assert model_specs is not None
            self.model_spec = self._resolve_model_spec(model_specs)

    @classmethod
    def from_model(
        cls,
        model: str,
        models: ModelSpec[T] | Mapping[str, ModelSpec[T]],
        **kwargs: Unpack[ResolverOptions],
    ) -> Self:
        """Create a resolver from a model name, Hub repository ID, or local path.

        A Hub ID replaces an omitted `repo_id`. A path starting with `./` is used instead of `local_dir`.
        """
        model_spec = models.get(model) if isinstance(models, Mapping) else None
        if model.startswith("./"):
            if kwargs.get("local_dir") is not None:
                msg = "Specify the local directory either in 'model' or via 'path' ('local_dir'), not both."
                raise ValueError(msg)
            kwargs["local_dir"] = model
        elif "/" in model and kwargs.get("repo_id") is None:
            kwargs["repo_id"] = model
        elif model_spec is None:
            raise ModelNotSupportedError(model)

        return cls(model_spec or models, **kwargs)

    @staticmethod
    def _validate_subfolder(subfolder: str | None) -> Path:
        path = Path(subfolder or "")
        if path.anchor or ".." in path.parts or has_magic(path.as_posix()):
            msg = f"Subfolder must be a relative path without '..' or glob patterns: {path}"
            raise ValueError(msg)
        return path

    def _resolve_model_spec(self, model_specs: Mapping[str, ModelSpec[T]]) -> ModelSpec[T]:
        config_model_type = self.resolve_config(required=True).get("model_type")
        if not isinstance(config_model_type, str) or "/" in config_model_type or config_model_type not in model_specs:
            raise InvalidModelTypeInConfigError(str(config_model_type))
        return model_specs[config_model_type]

    @property
    def model_type(self) -> type[T]:
        """Return the model class from the resolved specification."""
        return self.model_spec.model_type

    def _download(self, files: list[str], *, local_files_only: bool) -> Path:
        from huggingface_hub import snapshot_download  # noqa: PLC0415
        from huggingface_hub.errors import LocalEntryNotFoundError  # noqa: PLC0415

        files = list(dict.fromkeys(files))
        files += [
            path.with_suffix(suffix).as_posix()
            for file in files
            if (path := Path(file)).suffix == ".onnx"
            for suffix in (".ort", ".onnx?data")
        ]
        for file in files:
            if Path(file).parts.count("**") > 1:
                msg = f"At most one '**' component is allowed in file pattern: {file}"
                raise ValueError(msg)
        # Hub filters require a separate pattern for zero directory levels.
        files = [
            *files,
            *(file.replace("**/", "") for file in files if "**/" in file),
        ]

        assert self.repo_id is not None
        try:
            return Path(
                snapshot_download(
                    self.repo_id,
                    revision=self.revision,
                    local_dir=self.local_dir,
                    local_files_only=local_files_only,
                    allow_patterns=files,
                )
            )
        except LocalEntryNotFoundError as e:
            # Use the same missing-file error for local paths and Hub snapshots.
            filename = "<missing files in local snapshot>"
            raise ModelFileNotFoundError(filename, self.repo_id) from e

    @staticmethod
    def _match_files(root: Path, patterns: Mapping[str, FilePattern]) -> dict[str, Path]:
        files = {}
        for role, pattern in patterns.items():
            name = pattern.pattern if isinstance(pattern, OptionalFile) else pattern
            matches = [file for file in root.glob(name) if file.is_file()]
            if not matches and name.endswith(".onnx"):
                matches = [file for file in root.glob(name.removesuffix(".onnx") + ".ort") if file.is_file()]
            if len(matches) > 1:
                raise MoreThanOneModelFileFoundError(name, root)
            if matches:
                files[role] = matches[0]
            elif not isinstance(pattern, OptionalFile):
                raise ModelFileNotFoundError(name, root)
        return files

    def _resolve_files(self, patterns: Mapping[str, FilePattern], *, extra: tuple[str, ...] = ()) -> dict[str, Path]:
        required = [p for p in patterns.values() if isinstance(p, str)]
        optional = [p.pattern for p in patterns.values() if isinstance(p, OptionalFile)]
        for local_only in (True, False):
            names = required if local_only and required else required + optional
            try:
                root = self.local_dir if local_only else None
                root = root or self._download([*names, *extra], local_files_only=local_only)
                files = self._match_files(root, patterns)
            except ModelFileNotFoundError:
                if local_only and not self.offline:
                    continue
                if required:
                    raise
                return {}
            if files or self.offline:
                return files
        return {}

    def resolve_config(self, *, required: bool = False) -> dict[str, object]:
        """Read config.json, raising ModelFileNotFoundError if required and missing."""
        name = (self.subfolder / "config.json").as_posix()
        path = self._resolve_files({"config": name if required else OptionalFile(name)}).get("config")
        return self._read_config(path)

    @staticmethod
    def _read_config(path: Path | None) -> dict[str, object]:
        if path is None:
            return {}
        config = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise InvalidModelTypeInConfigError(str(config))
        return config

    def resolve_metadata(self) -> dict[str, object]:
        """Read the repository's model card, returning an empty dict if unavailable."""
        try:
            paths = self._resolve_files({"readme": OptionalFile("README.md")})
        except (ImportError, OSError):
            return {}
        return self._read_metadata(paths.get("readme"))

    @staticmethod
    def _read_metadata(path: Path | None) -> dict[str, object]:
        if path is None:
            return {}
        try:
            from huggingface_hub import ModelCard  # noqa: PLC0415
        except ImportError:
            return {}

        try:
            card = ModelCard(path.read_text(encoding="utf-8"), ignore_metadata_errors=True)
            return cast(dict[str, object], card.data.to_dict())  # type: ignore[no-untyped-call]
        except Exception:  # noqa: BLE001
            return {}

    def resolve_model(self, *, quantization: str | None = None) -> ModelFiles:
        """Locate the model files, downloading missing files when online.

        Args:
            quantization: Existing export variant, or `None` to use the default files.

        Returns:
            Local paths, parsed configuration and metadata from the resolved files.

        """
        if quantization is None:
            quantization = self.model_spec.quantization
        config = (self.subfolder / "config.json").as_posix()
        patterns: dict[str, FilePattern] = {"config": OptionalFile(config), "readme": OptionalFile("README.md")}
        for role, pattern in self.model_spec.file_patterns(quantization).items():
            if isinstance(pattern, OptionalFile):
                patterns[role] = OptionalFile((self.subfolder / pattern.pattern).as_posix())
            else:
                patterns[role] = (self.subfolder / pattern).as_posix()
        paths = self._resolve_files(patterns, extra=(config, (self.subfolder / "config.yaml").as_posix()))
        return ModelFiles(paths, self._read_config(paths.get("config")), self._read_metadata(paths.get("readme")))
