"""Container entry point: fetch the trained model once, then start the viewer on $PORT.

The model (the outputs-online-sample folder, as a .zip or .tar.gz archive) is not in git. Put the archive somewhere
private (for example an Azure Blob or S3 object) and give its download address, with any access token in it, as the
MODEL_ARCHIVE_SECRET_URL secret. The address is never printed.
"""

import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
# The root filesystem may be read-only (AIHostingz's default): the model and every cache go under /tmp.
WORK_DIR = Path(os.environ.get("VIEWER_WORK_DIR", "/tmp/viewer"))
MODEL_NAME = "outputs-online-sample"


def safe_extract(archive: Path, dest: Path) -> None:
    """Extracts a zip or tar archive, refusing members that would land outside dest."""
    root = dest.resolve()

    def inside(name: str) -> bool:
        return (root / name).resolve().is_relative_to(root)

    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            bad = [n for n in z.namelist() if not inside(n)]
            if bad:
                raise SystemExit(f"Refusing the model archive: {bad[0]} points outside the app folder.")
            z.extractall(dest)
    else:
        with tarfile.open(archive) as t:
            members = t.getmembers()
            bad = [m.name for m in members if not inside(m.name) or m.issym() or m.islnk()]
            if bad:
                raise SystemExit(f"Refusing the model archive: {bad[0]} is a link or points outside the app folder.")
            t.extractall(dest, members=members)


def fetch_model(dest: Path) -> None:
    url = os.environ.get("MODEL_ARCHIVE_SECRET_URL", "").strip()
    if not url:
        raise SystemExit(
            "No trained model: set the MODEL_ARCHIVE_SECRET_URL secret to the download address of an archive "
            "(.zip or .tar.gz) of the outputs-online-sample folder."
        )
    print("Downloading the trained model ...", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "model"
        with urllib.request.urlopen(url, timeout=300) as response, open(archive, "wb") as out:
            shutil.copyfileobj(response, out)
        safe_extract(archive, dest)
    if not (dest / MODEL_NAME).is_dir():
        raise SystemExit("The model archive has no outputs-online-sample folder at its top level.")
    print("Model ready.", flush=True)


def main() -> None:
    for name, sub in (("HOME", "home"), ("XDG_CACHE_HOME", "cache"), ("MPLCONFIGDIR", "matplotlib")):
        os.environ[name] = str(WORK_DIR / sub)  # the image's home folder may be read-only
        Path(os.environ[name]).mkdir(parents=True, exist_ok=True)
    # A model baked into the image or mounted next to this file (local runs) is used as it is.
    run_dir = APP_DIR if (APP_DIR / MODEL_NAME).is_dir() else WORK_DIR
    if not (run_dir / MODEL_NAME).is_dir():
        fetch_model(run_dir)
    os.chdir(run_dir)
    os.execv(sys.executable, [sys.executable, str(APP_DIR / "run_online_sample_viewer.py")])


if __name__ == "__main__":
    main()
