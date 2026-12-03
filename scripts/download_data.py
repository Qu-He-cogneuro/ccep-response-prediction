"""Re-fetch or verify immutable research files from the checked-in provenance table."""

import argparse, csv, hashlib
from pathlib import Path
from fetch_lpfc import fetch


def main(verify):
    items = list(csv.DictReader(open("data/metadata/provenance.csv")))
    for item in items:
        if item["operation"] != "download":
            continue
        if verify:
            p = Path(item["path"])
            with open(p, "rb") as f:
                actual = hashlib.file_digest(f, "sha256").hexdigest()
            if actual != item["sha256"]:
                raise ValueError("Hash mismatch: " + str(p))
        else:
            fetch(dict(item, url=item["source_url"]))
    print("All recorded download hashes verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    main(parser.parse_args().verify_only)
