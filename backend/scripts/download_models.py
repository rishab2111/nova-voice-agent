"""Download the local Kokoro TTS model files into backend/models/.

python -m scripts.download_models
"""

import sys
import urllib.request
from pathlib import Path

BASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
FILES = ["kokoro-v1.0.int8.onnx", "voices-v1.0.bin"]


def main() -> None:
    out = Path("models")
    out.mkdir(exist_ok=True)
    for name in FILES:
        dest = out / name
        if dest.exists():
            print(f"✓ {dest} already present")
            continue
        print(f"↓ {name} ...", flush=True)
        tmp = dest.with_suffix(".part")
        urllib.request.urlretrieve(f"{BASE}/{name}", tmp)
        tmp.rename(dest)
        print(f"✓ {dest} ({dest.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    sys.exit(main())
