"""Download ImageNet weights for timm backbones and store them as safe state dict files.

    .venv/bin/python scripts/fetch_pretrained.py convnext_atto convnext_pico efficientnet_b0 --out data/pretrained

For every model name (optionally with a timm tag, for example convnext_nano.d1h_in1k) this
  1. reads the download URL from the model's timm pretrained_cfg ("url" field) and accepts it only
     if it is a GitHub release of the timm repository and the weights are licensed Apache-2.0;
     when the model's default tag has no such URL, the first other tag of the same architecture
     that has one is used and named in the output;
  2. downloads the file and checks that its SHA256 starts with the hash embedded in the file name
     (timm release files are named <model>-<first 8 hex digits of the SHA256>.pth);
  3. reads it WITHOUT executing arbitrary pickle code: zip-format files with
     torch.load(weights_only=True), legacy-format files (most timm releases) with an unpickler that
     can construct nothing but tensors and OrderedDict;
  4. writes <name>.safe.pth, a plain {parameter name: tensor} dict in the zip format that
     torch.load(weights_only=True) and timm accept, and checks that timm can build the
     single-channel model from it.

Use the result in a training config:
    backbone: convnext_atto
    pretrained_file: data/pretrained/convnext_atto_d2-01bb0f51.safe.pth

The downloaded legacy file is deleted after conversion unless --keep-download is given, because
loading it with plain torch.load would run whatever its pickle contains.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import os
import pickle
import re
import sys
import types
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import timm
import torch
from timm.models import get_pretrained_cfg

ALLOWED_LICENSE = "apache-2.0"
# Only release assets of the timm repository (under its former and its current owner).
_RELEASE_URL = re.compile(r"^/(rwightman|huggingface)/pytorch-image-models/releases/download/[^/]+/[^/]+\.pth$")
_HASH_IN_NAME = re.compile(r"-([0-9a-f]{8,64})\.pth$")
MAX_DOWNLOAD_BYTES = 2 * 1024**3
_CHUNK = 1 << 20

# Everything a legacy-format state dict needs. Storage type names are resolved by PyTorch itself
# to dtypes; any other global in the pickle stream is refused.
_ALLOWED_GLOBALS = {
    ("collections", "OrderedDict"): collections.OrderedDict,
    ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2,
    ("torch._utils", "_rebuild_parameter"): torch._utils._rebuild_parameter,
}


class _AllowlistUnpickler(pickle.Unpickler):
    """Unpickler that resolves only the globals in _ALLOWED_GLOBALS."""

    def find_class(self, module: str, name: str):  # noqa: ANN201 - signature fixed by pickle
        try:
            return _ALLOWED_GLOBALS[(module, name)]
        except KeyError:
            raise pickle.UnpicklingError(f"refused to load global {module}.{name}: not a plain tensor state dict") from None


def _allowlist_pickle_module() -> types.ModuleType:
    """A stand-in for the pickle module that torch.load can use, limited to the allowlist."""
    module = types.ModuleType("allowlist_pickle")
    module.Unpickler = _AllowlistUnpickler
    module.load = lambda f, **kwargs: _AllowlistUnpickler(f, **kwargs).load()
    return module


@dataclass(frozen=True)
class Source:
    """Where the weights of one model come from."""

    requested: str  # the name given on the command line
    model: str  # timm name with tag, for example "convnext_atto.d2_in1k"
    url: str
    file_name: str  # for example "convnext_atto_d2-01bb0f51.pth"
    sha256_prefix: str


def _github_release_source(requested: str, model: str) -> Source | None:
    """The Source for one tagged timm model, or None if it has no acceptable URL."""
    cfg = get_pretrained_cfg(model)
    if cfg is None or not cfg.url:
        return None
    parts = urllib.parse.urlsplit(cfg.url)
    if parts.scheme != "https" or parts.netloc != "github.com" or not _RELEASE_URL.match(parts.path):
        return None
    if str(cfg.license or "").lower() != ALLOWED_LICENSE:
        return None
    file_name = parts.path.rsplit("/", 1)[1]
    match = _HASH_IN_NAME.search(file_name)
    if match is None:
        return None
    return Source(requested=requested, model=model, url=cfg.url, file_name=file_name, sha256_prefix=match.group(1))


def resolve_source(name: str) -> Source:
    """Find Apache-2.0 GitHub release weights for a timm model name (with or without a tag).

    Raises ValueError when the model is unknown or has no such weights (several larger models
    are only on the Hugging Face hub; use pretrained: true on a machine with internet for those).
    """
    architecture, _, tag = name.partition(".")
    if architecture not in timm.list_models():
        raise ValueError(f"{name}: unknown timm model {architecture!r}")
    tagged = timm.list_pretrained(f"{architecture}.*")
    if tag:
        if name not in tagged:
            raise ValueError(f"{name}: timm has no pretrained tag {tag!r} for {architecture} (available: {tagged})")
        candidates = [name]
    else:
        default = get_pretrained_cfg(architecture)
        default_name = f"{architecture}.{default.tag}" if default is not None and default.tag else None
        # The default tag first, then the other tags in timm's order.
        candidates = [m for m in tagged if m == default_name] + [m for m in tagged if m != default_name]
    for model in candidates:
        source = _github_release_source(name, model)
        if source is not None:
            return source
    raise ValueError(
        f"{name}: no {ALLOWED_LICENSE} weights on a timm GitHub release with a hash in the file name "
        f"(checked {candidates or 'no pretrained tags'}). Use pretrained: true where the Hugging Face hub is reachable."
    )


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(source: Source, dest: Path, timeout: float = 60.0) -> None:
    """Download source.url to dest and verify the SHA256 prefix; dest is written only on success."""
    part = dest.with_name(dest.name + ".part")
    digest = hashlib.sha256()
    request = urllib.request.Request(source.url, headers={"User-Agent": "fetch-pretrained"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, open(part, "wb") as f:
            total = 0
            for chunk in iter(lambda: response.read(_CHUNK), b""):
                total += len(chunk)
                if total > MAX_DOWNLOAD_BYTES:
                    raise ValueError(f"{source.url}: download exceeds {MAX_DOWNLOAD_BYTES} bytes")
                digest.update(chunk)
                f.write(chunk)
        if not digest.hexdigest().startswith(source.sha256_prefix):
            raise ValueError(f"{source.file_name}: SHA256 is {digest.hexdigest()[:16]}..., expected it to start with {source.sha256_prefix}")
        os.replace(part, dest)
    finally:
        part.unlink(missing_ok=True)


def load_state_dict_safely(path: Path) -> tuple[dict[str, torch.Tensor], str]:
    """Read a checkpoint file as {name: tensor} without running arbitrary pickle code.

    Returns (state dict, how it was read). A checkpoint that wraps its weights in a single
    "state_dict" or "model" entry is unwrapped. Raises ValueError for anything that is not a flat
    mapping from str to tensor, and pickle.UnpicklingError when the file refers to a global that
    is not on the allowlist.
    """
    if zipfile.is_zipfile(path):
        loaded, how = torch.load(path, map_location="cpu", weights_only=True), "zip format, torch weights_only loader"
    else:
        loaded = torch.load(path, map_location="cpu", pickle_module=_allowlist_pickle_module(), weights_only=False)
        how = "legacy format, allowlist unpickler"
    for wrapper in ("state_dict", "model"):
        if isinstance(loaded, dict) and isinstance(loaded.get(wrapper), dict):
            loaded = loaded[wrapper]
            break
    if not isinstance(loaded, dict) or not loaded:
        raise ValueError(f"{path.name}: expected a state dict, got {type(loaded).__name__}")
    state: dict[str, torch.Tensor] = {}
    for key, value in loaded.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise ValueError(f"{path.name}: entry {key!r} is {type(value).__name__}, not a tensor")
        tensor = value.detach().clone().contiguous()
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"{path.name}: tensor {key!r} holds non-finite values")
        state[key] = tensor
    return state, how


def convert(src: Path, dst: Path) -> tuple[int, str]:
    """Write the weights in src as a safe zip-format state dict at dst; returns (tensor count, how src was read)."""
    state, how = load_state_dict_safely(src)
    part = dst.with_name(dst.name + ".part")
    try:
        torch.save(state, part)
        check = torch.load(part, map_location="cpu", weights_only=True)
        if list(check) != list(state) or not all(torch.equal(check[k], state[k]) for k in state):
            raise ValueError(f"{dst.name}: the converted file does not reproduce the weights")
        os.replace(part, dst)
    finally:
        part.unlink(missing_ok=True)
    return len(state), how


def check_with_timm(source: Source, safe_path: Path) -> int:
    """Build the single-channel, headless model from the converted file; returns its parameter count."""
    model = timm.create_model(source.model, pretrained=True, pretrained_cfg_overlay={"file": str(safe_path)}, in_chans=1, num_classes=0)
    return sum(p.numel() for p in model.parameters())


def fetch(name: str, out_dir: Path, keep_download: bool = False, force: bool = False, timeout: float = 60.0) -> Path:
    """Fetch, verify, and convert the weights of one model; returns the path of the .safe.pth file."""
    source = resolve_source(name)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / source.file_name
    safe_path = out_dir / (source.file_name[: -len(".pth")] + ".safe.pth")
    label = f"{name} ({source.model})"
    if safe_path.exists() and not force:
        torch.load(safe_path, map_location="cpu", weights_only=True)
        print(f"{label}: {safe_path} already exists, kept (use --force to fetch again)")
        return safe_path

    if raw_path.exists() and not force and sha256_of(raw_path).startswith(source.sha256_prefix):
        print(f"{label}: using the existing download {raw_path} (SHA256 prefix {source.sha256_prefix} verified)")
        downloaded = False
    else:
        print(f"{label}: downloading {source.url}")
        download(source, raw_path, timeout=timeout)
        print(f"{name}: {raw_path.stat().st_size / 1e6:.1f} MB, SHA256 prefix {source.sha256_prefix} verified")
        downloaded = True
    n_tensors, how = convert(raw_path, safe_path)
    n_params = check_with_timm(source, safe_path)
    if downloaded and not keep_download:
        raw_path.unlink()
    print(f"{name}: wrote {safe_path} ({n_tensors} tensors; source was {how}); timm builds {source.model} with 1 input channel from it ({n_params / 1e6:.2f} M parameters)")
    return safe_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", help="timm model names, optionally with a tag (convnext_atto, convnext_nano.d1h_in1k, ...)")
    ap.add_argument("--out", type=Path, default=Path("data/pretrained"), help="output directory (default: data/pretrained)")
    ap.add_argument("--keep-download", action="store_true", help="keep the original downloaded file next to the converted one")
    ap.add_argument("--force", action="store_true", help="download and convert again even if the files exist")
    ap.add_argument("--timeout", type=float, default=60.0, help="network timeout in seconds")
    args = ap.parse_args(argv)

    failed = []
    for name in args.models:
        try:
            path = fetch(name, args.out, keep_download=args.keep_download, force=args.force, timeout=args.timeout)
            print(f"    backbone: {name.split('.')[0]}\n    pretrained_file: {path}")
        except Exception as error:  # noqa: BLE001 - report every model, then exit non-zero
            failed.append(name)
            print(f"{name}: FAILED: {error}", file=sys.stderr)
    if failed:
        print(f"failed: {', '.join(failed)}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
