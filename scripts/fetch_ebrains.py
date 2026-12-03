"""Fetch public DOI-pinned current-release numerical files from the saved manifest."""

import concurrent.futures, json
from pathlib import Path
from fetch_lpfc import fetch

if __name__ == "__main__":
    items = json.loads(Path("data/metadata/ebrains_download_manifest.json").read_text())
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for _ in ex.map(fetch, items):
            pass
    print("Downloaded", len(items), "files")
