"""Put every archive file the notebooks read into notebooks/data/, and check each against its record.

The record is habtrain/archive_files.csv for the VizieR files (plus the reprint checksum a second
source may carry, in habtrain/data.py), and HGCA_SHA256 in habtrain/orbits.py for the catalog of
accelerations.

CI runs this before the notebooks, so a file that changed fails the job here, with its name, instead
of quietly changing a notebook's numbers. A file already in notebooks/data/ (from CI's cache, or an
earlier run) is checked the same way as a new download.

With --every-source it downloads nothing into notebooks/data/. Instead it gets every file from each
of its sources other than CDS and checks each copy, so a second source that has gone away fails CI
instead of failing a member on the day CDS is down. CDS itself is only reported.

    uv run python scripts/fetch_archive_files.py
    uv run python scripts/fetch_archive_files.py --every-source
"""

import argparse
import hashlib
import sys
from pathlib import Path

import habtrain as ht

NOTEBOOK_DATA = Path(__file__).parent.parent / "notebooks" / "data"


def fetch_all() -> int:
    ht.data.CACHE = str(NOTEBOOK_DATA)  # where the notebooks look, since they run from notebooks/
    changed = []
    for path in ht.data.SHA256:
        actual = hashlib.sha256(ht.data.fetch(path)).hexdigest()
        if actual not in ht.data.accepted_checksums(path):
            changed.append(f"{path}: sha256 {actual}, recorded {ht.data.SHA256[path]}")
    catalog = ht.orbits.hgca_path()  # checked as it downloads; checked again here in case it came from the cache
    actual = hashlib.sha256(catalog.read_bytes()).hexdigest()
    if actual != ht.orbits.HGCA_SHA256:
        changed.append(f"{catalog.name}: sha256 {actual}, recorded {ht.orbits.HGCA_SHA256} in habtrain/orbits.py")
    if changed:
        print("These archive files differ from their records:", *changed, sep="\n  ")
        return 1
    print(f"All {len(ht.data.SHA256)} archive files and the catalog of accelerations match their records.")
    return 0


def check_every_source() -> int:
    failed = []
    for path in ht.data.SHA256:
        for source in ht.data.sources(path):
            try:
                raw = ht.data._download(source)
            except (*ht.data.DOWNLOAD_ERRORS, ValueError) as error:
                result = f"failed ({error})"
            else:
                actual = hashlib.sha256(raw).hexdigest()
                result = "ok"
                if actual not in ht.data.accepted_checksums(path):
                    result = f"not the recorded file (sha256 {actual})"
            print(f"{path:30} {source.name:30} {result}")
            if result != "ok" and source.name != ht.data.CDS_NAME:
                failed.append(f"{path} from {source.name}: {result}")
    if failed:
        print("These second sources no longer give the recorded file:", *failed, sep="\n  ")
        return 1
    print("Every archive file comes from its second source and matches its record.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--every-source", action="store_true", help="check every source other than CDS")
    if parser.parse_args().every_source:
        return check_every_source()
    return fetch_all()


if __name__ == "__main__":
    sys.exit(main())
