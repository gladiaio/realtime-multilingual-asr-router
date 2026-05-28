#!/usr/bin/env python3
"""
Download ML models for Realtime Multilingual ASR Router.

Downloads three model types:
1. Silero VAD (ONNX) - Voice Activity Detection
2. Kroko ASR (ONNX) - Automatic Speech Recognition (Zipformer streaming, multi-language)
   Downloaded from the official Banafo/Kroko-ASR community models on HuggingFace and
   extracted from the Kroko .data container format into sherpa-onnx compatible ONNX files.
3. Russian Zipformer (ONNX) - sherpa-onnx files fetched directly from Hugging Face (no .data extraction)
4. VoxLingua107 (PyTorch) - Language Identification

Usage:
    uv run scripts/download_models.py
    uv run scripts/download_models.py --languages en fr de --chunk-size 64
    python scripts/download_models.py
"""

import argparse
import json
import os
import struct
import sys
import tempfile
from pathlib import Path
from shutil import rmtree
from urllib.request import Request, urlopen

from huggingface_hub import hf_hub_download

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

# Silero VAD - Direct GitHub raw ONNX file
SILERO_VAD_URL = "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx"

# Kroko ASR community models — official source: https://huggingface.co/Banafo/Kroko-ASR
KROKO_COMMUNITY_REPO = "Banafo/Kroko-ASR"

# All languages available in the community model repo
KROKO_ALL_LANGS = ("de", "en", "es", "fr", "it", "iw", "nl", "pt", "sv", "tr")

# Default download set (minimal starter install)
KROKO_DEFAULT_LANGS = ("en", "fr", "es")

# SV only ships a 64-chunk model; everything else has both 64 and 128.
_KROKO_LANG_AVAILABLE_CHUNKS: dict[str, tuple[int, ...]] = dict.fromkeys(KROKO_ALL_LANGS, (64, 128))
_KROKO_LANG_AVAILABLE_CHUNKS["sv"] = (64,)

# Standard ONNX artifact names produced by extraction
KROKO_FILES = ("encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt")

# Russian Zipformer — ONNX files on the Hub (no Kroko .data container)
# https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-small-ru-vosk-2025-08-16
RU_ZIPFORMER_REPO = "csukuangfj/sherpa-onnx-streaming-zipformer-small-ru-vosk-2025-08-16"
RU_ASR_FILES = KROKO_FILES
RU_LANG = "ru"

# All ASR language codes accepted by --languages
ALL_ASR_LANGS = tuple(dict.fromkeys((*KROKO_ALL_LANGS, RU_LANG)))

# VoxLingua107 - downloads via SpeechBrain
VOXLINGUA_SOURCE = "speechbrain/lang-id-voxlingua107-ecapa"

# Target directories
# Allow overriding the default repo-local ./models path (e.g. LR_MODELS_DIR=/models).
MODELS_DIR = Path(os.environ.get("LR_MODELS_DIR", str(project_root / "models")))
SILERO_DIR = MODELS_DIR / "silero_vad"
ASR_MODELS_DIR = MODELS_DIR / "streaming_transducers"
LID_MODEL_DIR = MODELS_DIR / "voxLingua107-ecapa-tdnn"

# Kroko .data extraction helpers
# (Ported from reverse_engineer_kroko_data_format/extract_kroko_community_model.py)
# Kroko container format (from kroko-onnx ModelData.cc):
#   [u32 header_len (native endian)] [header JSON bytes] [payload bytes]
# Free-model payload layout:
#   [u32 len][encoder bytes]
#   [u32 len][decoder bytes]
#   [u32 len][joiner bytes]
#   [u32 len][tokens bytes]


def _parse_header_and_payload(data: bytes) -> tuple[str, dict, bytes]:
    """Return (endian, header_dict, payload_bytes) from a raw .data file."""
    if len(data) < 4:
        raise ValueError("File too small to contain header length")

    size = len(data)
    for endian in ("<", ">"):
        header_len = struct.unpack_from(endian + "I", data, 0)[0]
        if header_len <= 0 or header_len > size - 4:
            continue
        header_bytes = data[4 : 4 + header_len]
        try:
            header = json.loads(header_bytes)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        payload = data[4 + header_len :]
        return endian, header, payload

    le = struct.unpack_from("<I", data, 0)[0]
    be = struct.unpack_from(">I", data, 0)[0]
    raise ValueError(f"Failed to parse header JSON. header_len le={le} be={be} file_size={size}")


def _read_blocks(payload: bytes, endian: str) -> tuple[bytes, bytes, bytes, bytes]:
    """Parse the four length-prefixed blocks from a free-model payload."""
    off = 0

    def read_block() -> bytes:
        nonlocal off
        if off + 4 > len(payload):
            raise ValueError("Truncated payload while reading block length")
        (n,) = struct.unpack_from(endian + "I", payload, off)
        off += 4
        if n < 0 or off + n > len(payload):
            raise ValueError(f"Invalid block length {n} at offset {off}")
        b = payload[off : off + n]
        off += n
        return b

    encoder = read_block()
    decoder = read_block()
    joiner = read_block()
    tokens = read_block()
    return encoder, decoder, joiner, tokens


def extract_kroko_data(data_path: Path, out_dir: Path) -> None:
    """
    Extract a Kroko .data file into sherpa-onnx compatible artifacts.

    Only handles free/community models (no decryption needed).
    Raises ValueError if the model header indicates it is not free.
    """
    data = data_path.read_bytes()
    endian, header, payload = _parse_header_and_payload(data)

    if not bool(header.get("free", False)):
        raise ValueError(
            f"Model '{data_path.name}' is not a community model "
            "(header free=false). Only Banafo/Kroko-ASR community bundles are supported."
        )

    encoder, decoder, joiner, tokens_bytes = _read_blocks(payload, endian=endian)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "encoder.onnx").write_bytes(encoder)
    (out_dir / "decoder.onnx").write_bytes(decoder)
    (out_dir / "joiner.onnx").write_bytes(joiner)
    (out_dir / "tokens.txt").write_bytes(tokens_bytes)


# Directory creation


def create_directories(languages: tuple[str, ...], chunk_size: int) -> None:
    """Create model directory structure for the requested languages and chunk size."""
    print("Creating model directories...")
    SILERO_DIR.mkdir(parents=True, exist_ok=True)

    if os.environ.get("LR_REFRESH_ASR_MODELS_DIR") == "1" and ASR_MODELS_DIR.exists():
        # Safety: only delete within the configured MODELS_DIR.
        try:
            ASR_MODELS_DIR.relative_to(MODELS_DIR)
        except ValueError as exc:
            raise RuntimeError(f"Refusing to delete unexpected path: {ASR_MODELS_DIR}") from exc
        print(f"Refreshing ASR models directory: {ASR_MODELS_DIR}")
        rmtree(ASR_MODELS_DIR)

    for lang in languages:
        (ASR_MODELS_DIR / str(chunk_size) / lang).mkdir(parents=True, exist_ok=True)

    LID_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print("Directories created.")


def _kroko_languages(languages: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(lang for lang in languages if lang in KROKO_ALL_LANGS)


# Silero VAD download


def download_silero_vad() -> bool:
    """Download Silero VAD ONNX model from GitHub."""
    print("\nDownloading Silero VAD...")
    dest_path = SILERO_DIR / "silero_vad.onnx"

    if dest_path.exists():
        print("Silero VAD already exists, skipping.")
        size_mb = dest_path.stat().st_size / 1024 / 1024
        print(f"   Model size: {size_mb:.2f} MB")
        return True

    try:
        print("   Downloading from GitHub...")
        print(f"   URL: {SILERO_VAD_URL}")

        request = Request(SILERO_VAD_URL, headers={"User-Agent": "Mozilla/5.0"})  # noqa: S310

        with urlopen(request, timeout=60) as response:  # noqa: S310
            total_size = int(response.headers.get("content-length", 0))

            with dest_path.open("wb") as f:
                downloaded = 0
                read_chunk = 8192

                while True:
                    chunk = response.read(read_chunk)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)

                    if total_size > 0:
                        percent = (downloaded / total_size) * 100
                        mb_downloaded = downloaded / 1024 / 1024
                        mb_total = total_size / 1024 / 1024
                        print(f"   Progress: {percent:.1f}% ({mb_downloaded:.1f}MB / {mb_total:.1f}MB)", end="\r")

            if total_size > 0:
                print()

        size_mb = dest_path.stat().st_size / 1024 / 1024
        print(f"Downloaded Silero VAD ({size_mb:.2f} MB).")
        return True

    except Exception as e:
        print(f"Failed to download Silero VAD: {e}")
        if dest_path.exists():
            dest_path.unlink()
        return False


# Kroko ASR download + extraction


def _kroko_data_filename(lang: str, chunk_size: int) -> str:
    return f"Kroko-{lang.upper()}-Community-{chunk_size}-L-Streaming-001.data"


def download_kroko_asr(languages: tuple[str, ...], chunk_size: int) -> bool:
    """
    Download Kroko ASR community models from Banafo/Kroko-ASR on HuggingFace,
    extract the .data container into sherpa-onnx compatible ONNX files, and
    place them under models/streaming_transducers/<chunk_size>/<lang>/.
    """
    print(f"\nDownloading Kroko ASR community models (chunk_size={chunk_size})...")
    print(f"   Source repo : {KROKO_COMMUNITY_REPO}")
    print(f"   Languages   : {', '.join(lang.upper() for lang in languages)}")

    all_success = True

    for lang in languages:
        available_chunks = _KROKO_LANG_AVAILABLE_CHUNKS.get(lang, (64, 128))
        if chunk_size not in available_chunks:
            print(
                f"\n   WARNING: {lang.upper()}: chunk_size={chunk_size} not available "
                f"(available: {available_chunks}). Skipping."
            )
            all_success = False
            continue

        lang_dir = ASR_MODELS_DIR / str(chunk_size) / lang
        lang_dir.mkdir(parents=True, exist_ok=True)

        # Check if all ONNX artifacts are already present
        if all((lang_dir / f).exists() for f in KROKO_FILES):
            sizes = {f: (lang_dir / f).stat().st_size / 1024 / 1024 for f in KROKO_FILES}
            total_mb = sum(sizes.values())
            print(f"\n   {lang.upper()}-{chunk_size}: all files present ({total_mb:.1f} MB total), skipping.")
            continue

        filename = _kroko_data_filename(lang, chunk_size)
        print(f"\n   Language: {lang.upper()} — downloading {filename}...")

        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_path = Path(tmp_dir) / filename

                print(f"   Fetching from HuggingFace ({KROKO_COMMUNITY_REPO})...")
                hf_hub_download(
                    repo_id=KROKO_COMMUNITY_REPO,
                    filename=filename,
                    local_dir=tmp_dir,
                    local_dir_use_symlinks=False,
                )

                data_size_mb = tmp_path.stat().st_size / 1024 / 1024
                print(f"   Downloaded {filename} ({data_size_mb:.1f} MB), extracting ONNX artifacts...")

                extract_kroko_data(tmp_path, lang_dir)

            # Verify extraction
            missing = [f for f in KROKO_FILES if not (lang_dir / f).exists()]
            if missing:
                print(f"   ERROR: extraction incomplete, missing: {missing}")
                all_success = False
            else:
                sizes = {f: (lang_dir / f).stat().st_size / 1024 / 1024 for f in KROKO_FILES}
                print(f"   {lang.upper()}-{chunk_size}: extracted OK")
                for fname, mb in sizes.items():
                    print(f"      {fname}: {mb:.2f} MB")

        except Exception as e:
            print(f"   ERROR: failed for {lang.upper()}-{chunk_size}: {e}")
            all_success = False

    return all_success


def download_ru_zipformer(chunk_size: int) -> bool:
    """
    Download Russian streaming Zipformer ONNX files from Hugging Face (no .data extraction).

    Installed under models/streaming_transducers/<chunk_size>/ru/ (same layout as Kroko).
    """
    print(f"\nDownloading Russian Zipformer ASR (chunk_size={chunk_size})...")
    print(f"   Source repo : {RU_ZIPFORMER_REPO}")
    print("   Format      : ONNX files on the Hub (encoder, decoder, joiner, tokens.txt)")

    lang_dir = ASR_MODELS_DIR / str(chunk_size) / RU_LANG
    lang_dir.mkdir(parents=True, exist_ok=True)

    if all((lang_dir / f).exists() for f in RU_ASR_FILES):
        sizes = {f: (lang_dir / f).stat().st_size / 1024 / 1024 for f in RU_ASR_FILES}
        total_mb = sum(sizes.values())
        print(f"   RU-{chunk_size}: all files present ({total_mb:.1f} MB total), skipping.")
        return True

    all_success = True
    for filename in RU_ASR_FILES:
        dest = lang_dir / filename
        try:
            print(f"   Fetching {filename}...")
            cached = hf_hub_download(
                repo_id=RU_ZIPFORMER_REPO,
                filename=filename,
                local_dir=str(lang_dir),
                local_dir_use_symlinks=False,
            )
            cached_path = Path(cached)
            if cached_path.resolve() != dest.resolve() and cached_path.exists():
                dest.write_bytes(cached_path.read_bytes())
        except Exception as e:
            print(f"   ERROR: failed to download {filename}: {e}")
            all_success = False

    missing = [f for f in RU_ASR_FILES if not (lang_dir / f).exists()]
    if missing:
        print(f"   ERROR: RU model incomplete, missing: {missing}")
        return False

    sizes = {f: (lang_dir / f).stat().st_size / 1024 / 1024 for f in RU_ASR_FILES}
    print(f"   RU-{chunk_size}: OK")
    for fname, mb in sizes.items():
        print(f"      {fname}: {mb:.2f} MB")
    return all_success


# VoxLingua107 download


def download_voxlingua107() -> bool:
    """Download VoxLingua107 via SpeechBrain."""
    print("\nDownloading VoxLingua107 language ID model...")
    print("   (Using SpeechBrain auto-download)")

    if LID_MODEL_DIR.exists() and any(LID_MODEL_DIR.iterdir()):
        files = list(LID_MODEL_DIR.rglob("*"))
        if len([f for f in files if f.is_file()]) > 0:
            total_size = sum(f.stat().st_size for f in files if f.is_file())
            size_mb = total_size / 1024 / 1024
            print("VoxLingua107 already exists, skipping.")
            print(f"   Total size: {size_mb:.2f} MB")
            return True

    try:
        from speechbrain.inference.classifiers import EncoderClassifier

        print(f"   Loading from: {VOXLINGUA_SOURCE}")
        print(f"   Save directory: {LID_MODEL_DIR}")
        print("   This may take a few minutes on first download...")

        EncoderClassifier.from_hparams(source=VOXLINGUA_SOURCE, savedir=str(LID_MODEL_DIR), run_opts={"device": "cpu"})

        print("VoxLingua107 downloaded and cached.")

        if LID_MODEL_DIR.exists():
            files = list(LID_MODEL_DIR.rglob("*"))
            total_size = sum(f.stat().st_size for f in files if f.is_file())
            size_mb = total_size / 1024 / 1024
            print(f"   Model files: {len([f for f in files if f.is_file()])} files")
            print(f"   Total size: {size_mb:.2f} MB")

        return True

    except Exception as e:
        print(f"Failed to download VoxLingua107: {e}")
        print(f"   Error type: {type(e).__name__}")
        import traceback

        traceback.print_exc()
        return False


# Verification


def verify_models(languages: tuple[str, ...], chunk_size: int) -> bool:
    """Verify all models were downloaded."""
    print("\nVerifying model downloads...")

    all_valid = True

    silero_model = SILERO_DIR / "silero_vad.onnx"
    if silero_model.exists() and silero_model.stat().st_size > 0:
        size_mb = silero_model.stat().st_size / 1024 / 1024
        print(f"Silero VAD: OK ({size_mb:.2f} MB)")
    else:
        print("Silero VAD: missing or empty")
        all_valid = False

    for lang in _kroko_languages(languages):
        available_chunks = _KROKO_LANG_AVAILABLE_CHUNKS.get(lang, (64, 128))
        if chunk_size not in available_chunks:
            print(f"WARNING: Kroko ASR ({lang.upper()}-{chunk_size}): not available, skipped")
            continue

        lang_dir = ASR_MODELS_DIR / str(chunk_size) / lang
        lang_valid = True
        for filename in KROKO_FILES:
            model_path = lang_dir / filename
            if not model_path.exists() or model_path.stat().st_size == 0:
                print(f"Kroko ASR ({lang.upper()}-{chunk_size}): missing {filename}")
                lang_valid = False

        if lang_valid:
            print(f"Kroko ASR ({lang.upper()}-{chunk_size}): all files present")
        else:
            all_valid = False

    if RU_LANG in languages:
        ru_dir = ASR_MODELS_DIR / str(chunk_size) / RU_LANG
        ru_valid = True
        for filename in RU_ASR_FILES:
            model_path = ru_dir / filename
            if not model_path.exists() or model_path.stat().st_size == 0:
                print(f"Russian Zipformer (ru-{chunk_size}): missing {filename}")
                ru_valid = False
        if ru_valid:
            print(f"Russian Zipformer (ru-{chunk_size}): all files present")
        else:
            all_valid = False

    # Check VoxLingua107
    if LID_MODEL_DIR.exists() and any(LID_MODEL_DIR.iterdir()):
        files = list(LID_MODEL_DIR.rglob("*"))
        total_size = sum(f.stat().st_size for f in files if f.is_file())
        size_mb = total_size / 1024 / 1024
        print(f"VoxLingua107: OK ({size_mb:.2f} MB)")
    else:
        print("VoxLingua107: missing")
        all_valid = False

    return all_valid


# CLI


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download ML models for Realtime Multilingual ASR Router.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
ASR languages (pass only what you need):
  Kroko (.data): {", ".join(KROKO_ALL_LANGS)} (sv only supports chunk_size=64)
  Hub ONNX: ru ({RU_ZIPFORMER_REPO})

Examples:
  uv run scripts/download_models.py
  uv run scripts/download_models.py --languages de en es fr it iw nl pt sv tr ru
  uv run scripts/download_models.py --languages en fr es de --chunk-size 64
  uv run scripts/download_models.py --languages ru
""",
    )
    parser.add_argument(
        "--languages",
        nargs="+",
        default=list(KROKO_DEFAULT_LANGS),
        choices=list(ALL_ASR_LANGS),
        metavar="LANG",
        help=(
            f"ASR languages to download. Choices: {', '.join(ALL_ASR_LANGS)}. "
            f"Default: {', '.join(KROKO_DEFAULT_LANGS)}."
        ),
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=64,
        choices=[64, 128],
        help="Kroko ASR chunk size variant to download. Default: 64.",
    )
    return parser.parse_args()


def main() -> int:
    """Main download orchestration."""
    args = parse_args()

    languages: tuple[str, ...] = tuple(args.languages)
    chunk_size: int = args.chunk_size
    kroko_langs = _kroko_languages(languages)

    print("=" * 60)
    print("ML Model Download Script")
    print("Realtime Multilingual ASR Router")
    print("=" * 60)
    print(f"ASR languages : {', '.join(lang.upper() for lang in languages)}")
    print(f"Chunk size    : {chunk_size}")

    create_directories(languages, chunk_size)

    silero_success = download_silero_vad()
    kroko_success = download_kroko_asr(kroko_langs, chunk_size) if kroko_langs else True
    ru_success = download_ru_zipformer(chunk_size) if RU_LANG in languages else True
    voxlingua_success = download_voxlingua107()

    print("\n" + "=" * 60)
    all_valid = verify_models(languages, chunk_size)
    print("=" * 60)

    if all_valid and silero_success and kroko_success and ru_success and voxlingua_success:
        print("\nAll models downloaded successfully.")
        print("\nNext step: run the test suite (model-backed tests need the weights above)")
        print("  uv run pytest")
        return 0

    print("\nSome models failed to download.")
    print("\nPlease check errors above and retry")
    return 1


if __name__ == "__main__":
    sys.exit(main())
