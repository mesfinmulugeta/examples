"""Download the example corpus into data/test.jsonl.

Source: https://huggingface.co/datasets/jinaai/cities_wiki_clustering
(the dataset ships a single gzipped file, test.jsonl.gz).

Usage:
    pipenv run python download_data.py              # -> data/test.jsonl
    pipenv run python download_data.py --out DIR    # -> DIR/test.jsonl
"""

import argparse
import gzip
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "jinaai/cities_wiki_clustering"
FILENAME = "test.jsonl.gz"
DEFAULT_OUT = Path(__file__).parent / "data"


def download(out_dir: Path = DEFAULT_OUT, force: bool = False) -> Path:
    target = out_dir / "test.jsonl"
    if target.exists() and not force:
        print(f"{target} already exists ({target.stat().st_size:,} bytes); use --force to re-download.")
        return target
    out_dir.mkdir(parents=True, exist_ok=True)
    gz_path = hf_hub_download(repo_id=REPO_ID, repo_type="dataset", filename=FILENAME)
    with gzip.open(gz_path, "rb") as src, open(target, "wb") as dst:
        shutil.copyfileobj(src, dst)
    print(f"Wrote {target} ({target.stat().st_size:,} bytes)")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory")
    parser.add_argument("--force", action="store_true", help="overwrite an existing file")
    args = parser.parse_args()
    download(args.out, args.force)
