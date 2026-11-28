"""Download the public dataset subsets used by DocuVision AI into data/raw/.

Run:  venv\\Scripts\\python scripts\\download_datasets.py

Sources (verified before use, see documentation/DATASET_CARD.md):
  FUNSD   https://guillaumejaume.github.io/FUNSD/  (16.8 MB zip, non-commercial research use)
  CORD-v2 huggingface.co/datasets/naver-clova-ix/cord-v2 (CC-BY-4.0) - test, validation, 1 of 4 train shards only
  Invoices huggingface.co/datasets/katanaml-org/invoices-donut-data-v1 (MIT, 198 MB)
  RVL-CDIP subset huggingface.co/datasets/jordyvl/rvl_cdip_100_examples_per_class (180 MB; RVL-CDIP research terms)
Re-running is safe: existing files are skipped.
"""
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from huggingface_hub import hf_hub_download  # noqa: E402
from config.settings import DATA  # noqa: E402

RAW = DATA / "raw"

HF_FILES = {
    "cord": ("naver-clova-ix/cord-v2", [
        "data/test-00000-of-00001-9c204eb3f4e11791.parquet",
        "data/validation-00000-of-00001-cc3c5779fe22e8ca.parquet",
        "data/train-00000-of-00004-b4aaeceff1d90ecb.parquet"]),
    "invoices": ("katanaml-org/invoices-donut-data-v1", [
        "data/train-00000-of-00001-a5c51039eab2980a.parquet",
        "data/validation-00000-of-00001-b8a5c4a6237baf25.parquet",
        "data/test-00000-of-00001-56af6bd5ff7eb34d.parquet"]),
    "rvl_cdip_small": ("jordyvl/rvl_cdip_100_examples_per_class", [
        "data/train-00000-of-00001-81f1d229db782541.parquet",
        "data/validation-00000-of-00001-00031909a6e73300.parquet",
        "data/test-00000-of-00001-d5e0db6590d27073.parquet"]),
}


def download_funsd():
    out = RAW / "funsd"
    if (out / "dataset").exists():
        print("FUNSD already present"); return
    out.mkdir(parents=True, exist_ok=True)
    zpath = out / "dataset.zip"
    print("Downloading FUNSD ...")
    urllib.request.urlretrieve("https://guillaumejaume.github.io/FUNSD/dataset.zip", zpath)
    with zipfile.ZipFile(zpath) as z:
        for m in z.namelist():  # guard against path traversal in the archive
            if m.startswith("/") or ".." in Path(m).parts:
                raise RuntimeError(f"unsafe path in zip: {m}")
        z.extractall(out)
    zpath.unlink()
    print("FUNSD extracted to", out)


def download_hf():
    for name, (repo, files) in HF_FILES.items():
        for f in files:
            dest = RAW / name / Path(f).name
            if dest.exists():
                print("skip", dest.name); continue
            print(f"Downloading {repo}/{f} ...")
            p = hf_hub_download(repo, f, repo_type="dataset", local_dir=RAW / name / "_hf")
            dest.parent.mkdir(parents=True, exist_ok=True)
            Path(p).replace(dest)


if __name__ == "__main__":
    download_funsd()
    download_hf()
    print("Done. Sizes:")
    for d in sorted(RAW.iterdir()):
        size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
        print(f"  {d.name:16s} {size/1e6:8.1f} MB")
