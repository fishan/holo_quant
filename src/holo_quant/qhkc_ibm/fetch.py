"""Downloads the two published data sets from Zenodo and checks the MD5 sums given there: python -m holo_quant.qhkc_ibm.fetch [folder]"""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

from .records import NEW, OLD


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "dataset-download/1.0"}), timeout=90) as r:
        return r.read()


def main(root: Path) -> None:
    for record in (OLD, NEW):
        (root / record).mkdir(parents=True)                                              # refuses to touch an existing copy
        for f in json.loads(get(f"https://zenodo.org/api/records/{record}"))["files"]:
            body = get(f["links"]["self"])
            if "md5:" + hashlib.md5(body).hexdigest() != f["checksum"]:
                raise SystemExit(f"{f['key']}: wrong checksum")
            (root / record / Path(f["key"]).name).write_bytes(body)
        print(record, "ok")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "datasets/external_qhkc/ibm_nosignal"))
