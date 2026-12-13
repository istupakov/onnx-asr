"""Resolve model files from local directories or Hugging Face Hub."""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from glob import has_magic
from pathlib import Path
from typing import Generic, Self, TypeAlias, TypedDict, TypeVar, Unpack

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
        with self.resolve_config().open("rt", encoding="utf-8") as f:
            config = json.load(f)

        config_model_type = config.get("model_type") if isinstance(config, dict) else None
        if not isinstance(config_model_type, str) or "/" in config_model_type or config_model_type not in model_specs:
            raise InvalidModelTypeInConfigError(str(config_model_type))
        return model_specs[config_model_type]

    @property
    def model_type(self) -> type[T]:
        """Return the model class from the resolved specification."""
        return self.model_spec.model_type

    def _download_config(self, *, local_files_only: bool) -> Path:
        config_path = self.subfolder / "config.json"
        snapshot_path = self._download([config_path.as_posix()], local_files_only=local_files_only)
        return self._find_file(snapshot_path / self.subfolder, config_path.name)

    def _download_model(self, quantization: str | None, *, local_files_only: bool) -> Path:
        patterns = self.model_spec.file_patterns(quantization)
        files = ["config.json", "config.yaml"]
        for pattern in patterns.values():
            if isinstance(pattern, OptionalFile):
                if local_files_only:
                    continue
                pattern = pattern.pattern
            files.append(pattern)
        files += [
            str(file_path.with_suffix(suffix))
            for file in files
            if (file_path := Path(file)).suffix == ".onnx"
            for suffix in (".ort", ".onnx?data")
        ]
        patterns_to_download = [(self.subfolder / file).as_posix() for file in files]
        if not local_files_only:
            patterns_to_download.append("README.md")
        return self._download(patterns_to_download, local_files_only=local_files_only)

    def _download(self, files: list[str], *, local_files_only: bool) -> Path:
        from huggingface_hub import snapshot_download  # noqa: PLC0415
        from huggingface_hub.errors import LocalEntryNotFoundError  # noqa: PLC0415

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
    def _find_file(path: Path, filename: str) -> Path:
        files = [file for file in path.glob(filename) if file.is_file()]
        if not files and Path(filename).suffix == ".onnx":
            files = [file for file in path.glob(str(Path(filename).with_suffix(".ort"))) if file.is_file()]
        if len(files) > 1:
            raise MoreThanOneModelFileFoundError(filename, path)
        if files:
            return files[0]
        raise ModelFileNotFoundError(filename, path)

    def _resolve_model_files(self, root: Path, quantization: str | None) -> dict[str, Path]:
        path = root / self.subfolder
        files = {}
        for key, pattern in self.model_spec.file_patterns(quantization).items():
            if isinstance(pattern, OptionalFile):
                try:
                    files[key] = self._find_file(path, pattern.pattern)
                except ModelFileNotFoundError:
                    continue
            else:
                files[key] = self._find_file(path, pattern)
        if (config := path / "config.json").is_file():
            files["config"] = config
        if (readme := root / "README.md").is_file():
            files["readme"] = readme
        return files

    def resolve_config(self) -> Path:
        """Locate `config.json` in the selected model directory."""
        try:
            if self.local_dir:
                return self._find_file(self.local_dir / self.subfolder, "config.json")
            return self._download_config(local_files_only=True)
        except FileNotFoundError:
            if self.offline:
                raise
            return self._download_config(local_files_only=False)

    def resolve_model(self, *, quantization: str | None = None) -> dict[str, Path]:
        """Locate the model files, downloading missing files when online.

        Args:
            quantization: Existing export variant, or `None` to use the default files.

        Returns:
            Paths keyed by file role, including optional `config` and `readme`.

        """
        if quantization is None:
            quantization = self.model_spec.quantization
        try:
            root = self.local_dir or self._download_model(quantization, local_files_only=True)
            return self._resolve_model_files(root, quantization)
        except FileNotFoundError:
            if self.offline:
                raise
            return self._resolve_model_files(self._download_model(quantization, local_files_only=False), quantization)
