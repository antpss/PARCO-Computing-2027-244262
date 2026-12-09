"""Download the SNAP benchmark datasets in manifest.json and record byte-level provenance.

Decompression preserves the source text; graph cleaning happens in the C loader.
Published graph statistics are reference values, not assumed cleaned sizes.
"""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--datasets", nargs="+")
    args = parser.parse_args()
    manifest = json.loads(Path(__file__).with_name("manifest.json").read_text())
    if args.datasets and set(args.datasets) - {d["name"] for d in manifest}:
        parser.error("unknown dataset name")
    raw, processed = args.root / "data/raw", args.root / "data/processed"
    raw.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)
    metadata_path = args.root / "data/provenance.json"
    provenance = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    for dataset in manifest:
        name = dataset["name"]
        if args.datasets and name not in args.datasets:
            continue
        archive, output = raw / f"{name}.txt.gz", processed / f"{name}.edges"
        downloaded = not archive.exists()
        if downloaded:
            with tempfile.TemporaryFile() as temp:
                with urlopen(dataset["url"], timeout=120) as response:
                    shutil.copyfileobj(response, temp)
                temp.seek(0)
                with archive.open("xb") as destination:
                    shutil.copyfileobj(temp, destination)
        compressed_hash = sha256(archive)
        previous = provenance.get(name)
        if previous and compressed_hash != previous["archive_sha256"]:
            raise SystemExit(f"{name}: compressed file changed since recorded retrieval")
        # A truncated gzip fails before the prepared input is installed.
        with tempfile.TemporaryDirectory(dir=processed) as directory:
            temp_path = Path(directory) / "decompressed.edges"
            with gzip.open(archive, "rb") as source, temp_path.open("wb") as destination:
                shutil.copyfileobj(source, destination)
            prepared_hash = sha256(temp_path)
            if output.exists() and sha256(output) != prepared_hash:
                raise SystemExit(f"{name}: existing prepared file differs; inspect it first")
            if not output.exists():
                temp_path.replace(output)
        provenance[name] = {
            **dataset,
            "archive": str(archive.relative_to(args.root)),
            "prepared": str(output.relative_to(args.root)),
            "archive_sha256": compressed_hash,
            "prepared_sha256": prepared_hash,
            "recorded_utc": previous["recorded_utc"] if previous else datetime.now(timezone.utc).isoformat(),
            "retrieval": "downloaded by fetch.py" if downloaded else
                         (previous["retrieval"] if previous else "existing archive; original retrieval unknown"),
            "preparation": "gzip decompression only; cleaning and orientation in triangle_count",
        }
        metadata_path.write_text(json.dumps(provenance, indent=2) + "\n")
        print(f"{name}: ready; prepared SHA256 {prepared_hash}")


if __name__ == "__main__":
    main()
