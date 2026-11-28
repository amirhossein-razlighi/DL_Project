"""Download DVM-CAR tables and (optionally) images from Figshare into data/raw/.

Usage:
    uv run python scripts/download_dvm.py                 # tables + front-view subset (~0.96 GB)
    uv run python scripts/download_dvm.py --full-images   # also the full 14.6 GB image zip

Files come from Figshare article 19586296 (https://deepvisualmarketing.github.io/).
Each file is checked against its MD5 and then unzipped into data/raw/<name>/.
If a download fails, get the file manually from the URL printed and put it in data/raw/.
"""

import argparse
import hashlib
import urllib.request
import zipfile
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

# name -> (figshare download url, md5)
FILES = {
    "tables_V2.0.zip": ("https://ndownloader.figshare.com/files/38754867", "976faec043b205dec230939b0b059004"),
    "Confirmed_fronts.zip": ("https://ndownloader.figshare.com/files/34792480", "c103301f316fe9e59d1b3621c644a88c"),
}
FULL_IMAGES = {
    "resized_DVM_v2.zip": ("https://ndownloader.figshare.com/files/34792453", "1e846cb5172b1d7e865f4f7932a73a60"),
}


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research download script)"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total and done % (50 << 20) < (1 << 20):
                print(f"  {dest.name}: {done / 1e6:.0f}/{total / 1e6:.0f} MB", flush=True)
    tmp.rename(dest)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--full-images", action="store_true", help="also download the 14.6 GB full image set")
    args = p.parse_args()

    files = dict(FILES)
    if args.full_images:
        files.update(FULL_IMAGES)

    RAW.mkdir(parents=True, exist_ok=True)
    for name, (url, md5) in files.items():
        dest = RAW / name
        if dest.exists() and md5sum(dest) == md5:
            print(f"[ok] {name} already downloaded")
        else:
            print(f"[get] {name} from {url}")
            try:
                download(url, dest)
            except Exception as e:  # noqa: BLE001
                raise SystemExit(f"Download failed for {name}: {e}\nDownload it manually from {url} into {RAW}/")
            got = md5sum(dest)
            if got != md5:
                raise SystemExit(f"MD5 mismatch for {name}: got {got}, expected {md5}")
        out_dir = RAW / dest.stem
        if not out_dir.exists():
            print(f"[unzip] {name} -> {out_dir}")
            with zipfile.ZipFile(dest) as z:
                z.extractall(out_dir)
    print("Done. Contents of data/raw:")
    for p_ in sorted(RAW.iterdir()):
        print("  ", p_.name)


if __name__ == "__main__":
    main()
