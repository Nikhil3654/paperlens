"""Download and validate the original SciFact dataset without heavy dependencies."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlopen

from src.scifact import DATA_FILES, DATASET_URL, validate_dataset


def download_dataset(data_dir: Path, overwrite: bool = False) -> None:
    """Download only the four official JSONL files from the SciFact archive."""
    data_dir = Path(data_dir)
    present = [name for name in DATA_FILES if (data_dir / name).exists()]
    if len(present) == len(DATA_FILES) and not overwrite:
        return
    if present and not overwrite:
        raise FileExistsError("Incomplete SciFact download; rerun with --overwrite")

    with tempfile.TemporaryDirectory(prefix="scifact-") as tmp:
        temp = Path(tmp)
        archive_path = temp / "data.tar.gz"
        with urlopen(DATASET_URL, timeout=120) as response, archive_path.open("wb") as target:
            shutil.copyfileobj(response, target)

        with tarfile.open(archive_path, "r:gz") as archive:
            members = {member.name.removeprefix("./"): member for member in archive.getmembers()}
            for filename in DATA_FILES:
                member = members.get(f"data/{filename}")
                if member is None or not member.isfile() or member.size > 100_000_000:
                    raise ValueError(f"Official SciFact archive is missing {filename}")
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError(f"Cannot read {filename} from SciFact archive")
                with source, (temp / filename).open("wb") as target:
                    shutil.copyfileobj(source, target)

        validate_dataset(temp)
        data_dir.mkdir(parents=True, exist_ok=True)
        for filename in DATA_FILES:
            shutil.move(str(temp / filename), str(data_dir / filename))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Download and validate SciFact")
    parser.add_argument("--data-dir", type=Path, default=Path("data/scifact"))
    parser.add_argument("--download", action="store_true", help="Fetch the official public dataset")
    parser.add_argument("--overwrite", action="store_true", help="Replace an incomplete or outdated dataset")
    parser.add_argument("--report", type=Path, default=Path("reports/scifact_dataset.json"))
    args = parser.parse_args(argv)

    if args.download:
        download_dataset(args.data_dir, overwrite=args.overwrite)
    report = validate_dataset(args.data_dir)
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    report["git_commit"] = revision
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved dataset report: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
