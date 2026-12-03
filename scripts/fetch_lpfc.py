"""Download only the commit-pinned public numerical files in the manifest."""

import concurrent.futures, json, pathlib, urllib.request, hashlib


def fetch(item):
    p = pathlib.Path(item["path"])
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        temporary = p.with_suffix(p.suffix + ".part")
        hasher = hashlib.sha256()
        with urllib.request.urlopen(item["url"], timeout=120) as r, open(temporary, "wb") as f:
            while block := r.read(1024 * 1024):
                f.write(block)
                hasher.update(block)
        if item.get("sha256") and hasher.hexdigest() != item["sha256"]:
            temporary.unlink()
            raise ValueError("Download hash mismatch: " + str(p))
        temporary.replace(p)
    with open(p, "rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if item.get("sha256") and actual != item["sha256"]:
        raise ValueError("Existing file hash mismatch: " + str(p))
    return str(p)


if __name__ == "__main__":
    items = json.loads(pathlib.Path("data/metadata/lpfc_download_manifest.json").read_text())
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for _ in ex.map(fetch, items):
            pass
    print(f"Downloaded {len(items)} pinned files")
