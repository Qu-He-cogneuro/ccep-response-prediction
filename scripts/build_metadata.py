"""Build exact source, file-hash, release and availability inventories."""

import csv, hashlib, json, re
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd

DATE = "2026-09-14"


def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    sources = {
        "data/metadata/seguin_crossref.json": (
            "https://api.crossref.org/works/10.1016/j.neuron.2023.01.027",
            "10.1016/j.neuron.2023.01.027",
            "Crossref bibliographic metadata",
        ),
        "data/external/ebrains_app.js": (
            "https://search.kg.ebrains.eu/assets/index-BmQ0HEzE.js",
            "",
            "EBRAINS web application; upstream software license",
        ),
        "data/metadata/mica_annex_tree.txt": (
            "https://github.com/conpdatasets/mica-mics/tree/00e225a421065a915edffc10d4e9dca2af28f28f",
            "",
            "Git tree snapshot of downloaded DataLad metadata; CC0 dataset",
        ),
        "data/raw/f-tract_v2112.zip": (
            "https://zenodo.org/api/records/7015415/files/f-tract_v2112.zip/content",
            "10.5281/zenodo.7015415",
            "CC-BY-4.0 metadata; research-only wording in description",
        ),
        "data/external/ftract_atlas.html": (
            "https://www.f-tract.eu/atlas/",
            "",
            "research use only",
        ),
        "data/metadata/zenodo_7015415.json": (
            "https://zenodo.org/api/records/7015415",
            "10.5281/zenodo.7015415",
            "CC-BY-4.0",
        ),
        "data/metadata/lpfc_tree.json": (
            "https://api.github.com/repos/ins-amu/LPFC_F-TRACT/git/trees/main?recursive=1",
            "10.1093/brain/awaf317",
            "not specified for repository data",
        ),
        "data/metadata/mica_tree.json": (
            "https://api.github.com/repos/conpdatasets/mica-mics/git/trees/master?recursive=1",
            "10.1038/s41597-022-01682-y",
            "CC0 dataset",
        ),
        "data/metadata/mica_DATS.json": (
            "https://raw.githubusercontent.com/conpdatasets/mica-mics/master/DATS.json",
            "10.1038/s41597-022-01682-y",
            "CC0 dataset",
        ),
        "data/metadata/micapipe_tree.json": (
            "https://api.github.com/repos/MICA-MNI/micapipe/git/trees/master?recursive=1",
            "",
            "see upstream license; verify atlas-specific terms before redistribution",
        ),
        "data/metadata/micaopen_tree.json": (
            "https://api.github.com/repos/MICA-MNI/micaopen/git/trees/master?recursive=1",
            "",
            "not assessed; metadata only",
        ),
        "data/metadata/datacite_ftract.json": (
            "https://api.datacite.org/dois?query=titles.title:F-TRACT&page%5Bsize%5D=25",
            "",
            "DataCite metadata",
        ),
        "data/metadata/datacite_ftract_exact.json": (
            "https://api.datacite.org/dois?query=titles.title:%22F-TRACT%22&page%5Bsize%5D=100",
            "",
            "DataCite metadata",
        ),
        "data/metadata/ebrains_2307.json": (
            "https://search.kg.ebrains.eu/api/groups/public/documents/ea46bcd6-d19b-479a-8d45-ecc486e3c8b1",
            "10.25493/5AM4-J3F",
            "CC-BY-NC-SA-4.0",
        ),
        "data/metadata/ebrains_2307_files.json": (
            "https://search.kg.ebrains.eu/api/groups/public/repositories/38cdf354-50bb-4ab2-8873-52596a5d460f/files",
            "10.25493/5AM4-J3F",
            "CC-BY-NC-SA-4.0",
        ),
        "data/external/ebrains_2307.html": (
            "https://search.kg.ebrains.eu/instances/ea46bcd6-d19b-479a-8d45-ecc486e3c8b1",
            "10.25493/5AM4-J3F",
            "metadata",
        ),
        "data/external/ftract2307_descriptor.pdf": (
            "https://data-proxy.ebrains.eu/api/permalinks/d982710f-73e8-486c-b30c-27e3819b4c88",
            "10.25493/5AM4-J3F",
            "CC-BY-NC-SA-4.0",
        ),
        "data/external/seguin_article.xml": (
            "https://api.elsevier.com/content/article/PII:S0896627323000776?httpAccept=text/xml",
            "10.1016/j.neuron.2023.01.027",
            "Elsevier user license; bibliographic metadata only",
        ),
        "data/external/hcp_s1200.html": (
            "https://www.humanconnectome.org/study/hcp-young-adult/document/1200-subjects-data-release",
            "",
            "HCP data use terms; metadata only",
        ),
        "data/metadata/ccep_datacite.json": (
            "https://api.datacite.org/dois/10.25493/SV5Z-FSB",
            "10.25493/SV5Z-FSB",
            "registry says CC-BY-NC-SA-4.0; current access requires DUA",
        ),
        "data/metadata/ccep_ebrains.json": (
            "https://search.kg.ebrains.eu/api/groups/public/documents/ebe50517-41d5-4029-9355-04f1e49e23c8",
            "10.25493/SV5Z-FSB",
            "restricted; EBRAINS Data Use Agreement",
        ),
        "data/metadata/mica_example_pointer.txt": (
            "https://raw.githubusercontent.com/conpdatasets/mica-mics/64158cf7e32318170c05b63fde74b1191302671e/MICs_release/derivatives/micapipe/sub-HC001/ses-01/dwi/sub-HC001_ses-01_space-dwinative_atlas-glasser360_desc-sc.txt",
            "",
            "CC0; DataLad pointer, not numerical data",
        ),
        "data/external/mica_example_sc.txt": (
            "https://sftp.conp.ca/users/MICA/MICs_release/derivatives/micapipe/sub-HC001/ses-01/dwi/sub-HC001_ses-01_space-dwinative_atlas-glasser360_desc-sc.txt",
            "",
            "CC0",
        ),
    }
    records = []
    for name, license, doi in [
        ("lpfc", "not specified for repository data", "10.1093/brain/awaf317"),
        ("ebrains", "CC-BY-NC-SA-4.0", "10.25493/5AM4-J3F"),
        ("mica", "CC0 dataset; template assets upstream terms", "10.1038/s41597-022-01682-y"),
    ]:
        manifest = Path(f"data/metadata/{name}_download_manifest.json")
        items = json.loads(manifest.read_text())
        for item in items:
            p = Path(item["path"])
            sha = digest(p)
            item["sha256"] = sha
            records.append(
                {
                    "path": str(p),
                    "source_url": item["url"],
                    "doi": doi,
                    "access_date_utc": DATE,
                    "license": license,
                    "bytes": p.stat().st_size,
                    "sha256": sha,
                    "commit": item.get("commit", item.get("tree_commit", "")),
                    "operation": "download",
                }
            )
        manifest.write_text(json.dumps(items, indent=2))
    for path, (url, doi, license) in sources.items():
        p = Path(path)
        records.append(
            {
                "path": path,
                "source_url": url,
                "doi": doi,
                "access_date_utc": DATE,
                "license": license,
                "bytes": p.stat().st_size,
                "sha256": digest(p),
                "commit": "",
                "operation": (
                    "git metadata snapshot" if path.endswith("mica_annex_tree.txt") else "download"
                ),
            }
        )
    # Every extracted numeric member has its own hash and parent archive path.
    for row in pd.read_csv("data/metadata/archive_members.csv").to_dict("records"):
        records.append(
            {
                "path": "data/raw/f-tract_v2112.zip!" + row["member"],
                "source_url": sources["data/raw/f-tract_v2112.zip"][0] + "#member=" + row["member"],
                "doi": "10.5281/zenodo.7015415",
                "access_date_utc": DATE,
                "license": sources["data/raw/f-tract_v2112.zip"][2],
                "bytes": row["bytes"],
                "sha256": row["sha256"],
                "commit": "",
                "operation": "archive member",
            }
        )
    pd.DataFrame(records).to_csv("data/metadata/provenance.csv", index=False)
    # Releases inspected only through their metadata are labelled as such.
    releases = []
    historic = [
        ("1706", 174, "MarsAtlas", "10.18709/perscido.2017.10.ds138", "DS138"),
        ("1708", 174, "MarsAtlas", "10.18709/perscido.2017.10.ds129", "DS129"),
        (
            "1712",
            213,
            "MarsAtlas;Brodmann;AAL;MaxProbMap",
            "10.18709/perscido.2017.12.ds166",
            "DS166",
        ),
        (
            "1903",
            315,
            "MarsAtlas;HCP-MMP1;Lausanne60/125/250",
            "10.18709/perscido.2019.04.ds242",
            "DS242",
        ),
        (
            "1910",
            321,
            "AAL;AICHA;Brodmann;Freesurfer;Hammers;HCP-MMP1;Lausanne33/60/125/250/500;MarsAtlas",
            "10.18709/perscido.2020.03.ds294",
            "DS294",
        ),
        ("2102", 648, "same families as 1910", "10.18709/perscido.2021.04.ds331", "DS331"),
    ]
    for release, n, atlas, doi, ds in historic:
        releases.append(
            {
                "dataset": "F-TRACT",
                "release": release,
                "subjects_advertised": n,
                "atlas": atlas,
                "status": "metadata verified; numerical archive not downloaded",
                "doi": doi,
                "url": "https://perscido.univ-grenoble-alpes.fr/datasets/" + ds,
                "license": "research-only wording on atlas website; per-release license unresolved",
                "raw_or_aggregate": "aggregate atlas",
                "access_date": DATE,
            }
        )
    for x in json.loads(Path("data/metadata/datacite_ftract_exact.json").read_text())["data"]:
        a = x["attributes"]
        title = a["titles"][0]["title"]
        m = re.search(r"F-TRACT_P_(\d+)_v(\d+)", title)
        if m:
            releases.append(
                {
                    "dataset": "F-TRACT",
                    "release": f"P_{m[1]}_v{m[2]}",
                    "subjects_advertised": 613 if m[1] in ["01", "11"] else None,
                    "atlas": "23 verified for P_11_v2307; see other release metadata",
                    "status": (
                        "923 files downloaded and audited"
                        if m[1] == "11" and m[2] == "2307"
                        else "DOI metadata verified; numerical files not downloaded"
                    ),
                    "doi": a["doi"],
                    "url": a["url"],
                    "license": ";".join(r["rights"] for r in a["rightsList"]),
                    "raw_or_aggregate": "aggregate atlas; variants are not independent cohorts",
                    "access_date": DATE,
                }
            )
    releases.extend(
        [
            {
                "dataset": "F-TRACT",
                "release": "2112",
                "subjects_advertised": 780,
                "atlas": "11 file-verified parcellations; 5 all-NaN probability families",
                "status": "full ZIP downloaded; 374 numeric CSV matrices audited",
                "doi": "10.5281/zenodo.7015415",
                "url": "https://zenodo.org/records/7015415",
                "license": "CC-BY-4.0 registry; research-only prose conflict",
                "raw_or_aggregate": "aggregate; pickles present but not deserialized",
                "access_date": DATE,
            },
            {
                "dataset": "LPFC_F-TRACT",
                "release": "0589077da765e9d33383a338fe0b3e7afce89808",
                "subjects_advertised": None,
                "atlas": "Lausanne mixed-resolution; main efferent matrix 22x72",
                "status": "454 numerical/support files downloaded",
                "doi": "10.1093/brain/awaf317",
                "url": "https://github.com/ins-amu/LPFC_F-TRACT",
                "license": "no top-level data license found; bundled MIT utility license is not data license",
                "raw_or_aggregate": "aggregate only",
                "access_date": DATE,
            },
            {
                "dataset": "MICA-MICs",
                "release": "64158cf7e32318170c05b63fde74b1191302671e",
                "subjects_advertised": 50,
                "atlas": "Glasser360 downloaded; 18 atlas schemes advertised overall",
                "status": "150 subject matrices; 6 label/template resources downloaded",
                "doi": "10.1038/s41597-022-01682-y",
                "url": "https://portal.conp.ca/dataset?id=projects/mica-mics",
                "license": "CC0 dataset; template assets separate",
                "raw_or_aggregate": "subject-level normative MRI derivatives; raw MRI not downloaded",
                "access_date": DATE,
            },
            {
                "dataset": "HCP",
                "release": "S1200",
                "subjects_advertised": 1206,
                "atlas": "raw/preprocessed MRI; Seguin used 1000 normative subjects",
                "status": "metadata archived; subject derivatives not downloaded; access terms required",
                "doi": "",
                "url": "https://www.humanconnectome.org/study/hcp-young-adult/document/1200-subjects-data-release",
                "license": "HCP data use terms",
                "raw_or_aggregate": "subject-level MRI available under terms",
                "access_date": DATE,
            },
            {
                "dataset": "CCEP Medical Informatics Platform",
                "release": "current metadata vs DOI registry discrepancy",
                "subjects_advertised": "300 current; 217 DOI registry",
                "atlas": "BIDS-iEEG; subject-level",
                "status": "restricted access verified; metadata only downloaded",
                "doi": "10.25493/SV5Z-FSB",
                "url": "https://search.kg.ebrains.eu/instances/ebe50517-41d5-4029-9355-04f1e49e23c8",
                "license": "current EBRAINS DUA; DOI registry CC-BY-NC-SA differs",
                "raw_or_aggregate": "pseudonymized subject-level; not openly downloadable",
                "access_date": DATE,
            },
        ]
    )
    registered = {
        x["attributes"]["doi"]: x["attributes"]
        for x in json.loads(Path("data/metadata/datacite_ftract_exact.json").read_text())["data"]
    }
    for record in releases:
        rights = registered.get(record["doi"], {}).get("rightsList", [])
        if "perscido" in record["doi"] and rights:
            record["license"] = ";".join(r["rights"] for r in rights)
        if record["dataset"] == "F-TRACT" and record["release"] in [x[0] for x in historic]:
            release = record["release"]
            for field in ["probability", "peak_latency"]:
                record[field] = "advertised; bytes not inspected"
            for field in ["amplitude", "onset_latency", "duration", "integral"]:
                record[field] = (
                    "not advertised in first release"
                    if release == "1706"
                    else "advertised; bytes not inspected"
                )
            record["velocity_delay"] = (
                "not advertised"
                if release == "1706"
                else "velocity advertised; DCM delays advertised from 1910"
            )
            record["age_stratification"] = (
                "0-15 and 15-100 advertised" if release in ["1910", "2102"] else "not verified"
            )
            record["sampling_counts"] = "not verified"
            record["coordinates"] = "not verified"
            record["uncertainty"] = (
                "p-values advertised" if release in ["1708", "1712"] else "not verified"
            )
        else:
            for field in [
                "probability",
                "peak_latency",
                "amplitude",
                "onset_latency",
                "duration",
                "integral",
                "velocity_delay",
                "age_stratification",
                "sampling_counts",
                "coordinates",
                "uncertainty",
            ]:
                record[field] = "see data_availability.csv and per-file inventories"
    pd.DataFrame(releases).to_csv("data/metadata/dataset_inventory.csv", index=False)
    avail = [
        [
            "F-TRACT 2112",
            "yes",
            "not in CSV",
            "yes",
            "yes",
            "yes",
            "yes",
            "yes",
            "model-derived yes",
            "two bins",
            "labels; response-masked distances",
            "not in CSV; pickle unassessed",
            "aggregate",
        ],
        [
            "F-TRACT P_11_v2307",
            "yes",
            "pair and implantation counts",
            "yes",
            "latency_start and onset_delay distinct",
            "yes",
            "yes",
            "yes",
            "model-derived yes",
            "adult only",
            "labels; independent coordinates from MICA template",
            "MAD per feature; counts; no patient identities",
            "aggregate",
        ],
        [
            "LPFC published matrices",
            "yes",
            "pair and implantation counts",
            "not provided",
            "not provided",
            "mean/median plus quartiles",
            "not provided",
            "not provided",
            "not provided",
            "not stratified",
            "index files and meshes; private original label order",
            "CI half-width; not cluster-robust",
            "aggregate",
        ],
        [
            "MICA-MICs",
            "not perturbational",
            "50 independent MRI participants",
            "not perturbational",
            "not perturbational",
            "not perturbational",
            "not perturbational",
            "not perturbational",
            "SC/FC/GD normative only",
            "healthy adults",
            "verified HCP labels and independent template coordinates",
            "subject SC/FC variation available",
            "subject MRI derivatives",
        ],
        [
            "HCP S1200",
            "not perturbational",
            "release 1206; modality-specific counts differ",
            "not perturbational",
            "not perturbational",
            "not perturbational",
            "not perturbational",
            "not perturbational",
            "normative MRI only",
            "young adults",
            "available under terms; not downloaded",
            "subject MRI variation",
            "subject MRI",
        ],
        [
            "CCEP MIP",
            "derive if access granted",
            "300 current vs217 registry",
            "not audited",
            "not audited",
            "not audited",
            "not audited",
            "not audited",
            "not audited",
            "not audited",
            "restricted BIDS-iEEG metadata",
            "not audited",
            "restricted subject-level",
        ],
    ]
    pd.DataFrame(
        avail,
        columns=[
            "dataset",
            "probability",
            "sampling",
            "amplitude",
            "onset_latency",
            "peak_latency",
            "duration",
            "integral",
            "velocity_delay",
            "age",
            "coordinates",
            "uncertainty",
            "level",
        ],
    ).to_csv("data/metadata/data_availability.csv", index=False)
    print(
        "Provenance records",
        len(records),
        "downloaded files",
        sum(r["operation"] == "download" for r in records),
        "release/resource records",
        len(releases),
    )


if __name__ == "__main__":
    main()
