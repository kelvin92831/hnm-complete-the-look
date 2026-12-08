# -*- coding: utf-8 -*-
"""
下載 H&M 資料集到 data/hnm（只用 Python 標準函式庫）。

來源：Qdrant 的 filtered-ANN benchmark 公開資料集
    https://storage.googleapis.com/ann-filtered-benchmark/datasets/hnm.tgz   （約 1 GB）
解壓後的資料夾裡有 vectors.npy、payloads.jsonl、tests.jsonl，本程式把它們搬到 data/hnm。

用法：
    python download_data.py                 # 下載＋解壓到 data/hnm
    python download_data.py --keep-archive  # 保留下載的 hnm.tgz
"""
import argparse
import os
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

URL = "https://storage.googleapis.com/ann-filtered-benchmark/datasets/hnm.tgz"
NEEDED = ("vectors.npy", "payloads.jsonl", "tests.jsonl")
HERE = Path(__file__).resolve().parent


def download(url, dest):
    if dest.exists():
        print(f"已有 {dest}，略過下載")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"下載 {url}")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:,.0f} / {total / 1e6:,.0f} MB ({done / total:.0%})", end="", flush=True)
    print()
    tmp.rename(dest)


def extract(archive, dest):
    print(f"解壓 {archive.name} ...")
    with tarfile.open(archive) as t:
        try:
            t.extractall(dest, filter="data")      # Python 3.12（及 3.11.4+）的安全模式
        except TypeError:
            for m in t.getmembers():               # 較舊的 Python：自己擋掉絕對路徑與 ..
                p = Path(m.name)
                if p.is_absolute() or ".." in p.parts:
                    raise SystemExit(f"壓縮檔內有不安全的路徑：{m.name}")
            t.extractall(dest)


def find_dataset_dir(root):
    for d, _, files in os.walk(root):
        if all(n in files for n in NEEDED):
            return Path(d)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=str(HERE / "data"))
    ap.add_argument("--keep-archive", action="store_true")
    args = ap.parse_args()

    root = Path(args.data_root)
    target = root / "hnm"
    if all((target / n).exists() for n in NEEDED):
        print(f"資料已就緒：{target}")
        return
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "hnm.tgz"
    download(URL, archive)
    tmp = root / "_extract"
    shutil.rmtree(tmp, ignore_errors=True)
    extract(archive, tmp)
    found = find_dataset_dir(tmp)
    if found is None:
        raise SystemExit(f"解壓後找不到 {', '.join(NEEDED)}，請檢查 {tmp}")
    target.mkdir(parents=True, exist_ok=True)
    for f in found.iterdir():
        shutil.move(str(f), str(target / f.name))
    shutil.rmtree(tmp, ignore_errors=True)
    if not args.keep_archive:
        archive.unlink()
    print(f"完成：{target}")
    for n in NEEDED:
        print(f"  {n:15s} {(target / n).stat().st_size / 1e6:8,.0f} MB")


if __name__ == "__main__":
    sys.exit(main())
