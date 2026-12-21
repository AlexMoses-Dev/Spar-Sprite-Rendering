"""Check the local checkpoint and compare a CPU render with the release PNGs."""

import hashlib
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

ROOT = Path(__file__).resolve().parent
# Pin the digest to the released weights so a different checkpoint fails early.
EXPECTED = "f7f2faf3631551eaddad4f573a5049c5c75dfdd75b93b1a496df1e13cba8c3b3"


def main():
    # Catch a missing LFS download before loading PyTorch.
    with (ROOT / "weights/spar-v2.17.pt").open("rb") as checkpoint:
        if hashlib.file_digest(checkpoint, "sha256").hexdigest() != EXPECTED:
            raise SystemExit("Checkpoint checksum mismatch")

    # Render into a scratch folder so the bundled examples stay intact.
    with TemporaryDirectory() as output:
        # Exercise the same command a user runs from the project folder.
        subprocess.run(
            [sys.executable, str(ROOT / "render.py"), "--output", output], check=True
        )
        for size in (32, 64, 128):
            # Match each output to the bundled PNG at the same native size.
            name = f"spar-{size}.png"
            with (
                Image.open(Path(output) / name) as actual,
                Image.open(ROOT / "examples" / name) as expected,
            ):
                if actual.size != (size, size) or actual.mode != "RGBA":
                    raise SystemExit(f"Unexpected image format for {name}")
                # Compare decoded pixels so PNG compression settings do not matter.
                if actual.tobytes() != expected.tobytes():
                    raise SystemExit(f"Pixel mismatch for {name}")
            print(f"{name} matches the reference pixels")


if __name__ == "__main__":
    main()
