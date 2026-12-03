"""
Step 1. Download the public data into data/raw/.   python src/download_data.py

Sources
  Amazon Mining Watch detections (Earth Genome / Pulitzer Center, CC-BY-4.0)
  Amazon Mining Watch coverage boundary (earthrise-media/mining-detector on GitHub)
  Natural Earth 1:10m country borders v5.1.2 (public domain)
  HydroRIVERS v1.0, South America (hydrosheds.org)

Total download: roughly 0.5 GB. Files already present are skipped.

Pinned data: the results in results/ were produced with the files downloaded on 2026-12-01, identified by the
SHA-256 checksums below. The Amazon Mining Watch file is served from a live URL and is updated as new detections
come in (and as provisional ones are confirmed), so a later download may differ. The script checks every file
and stops if one does not match; run with --accept-new-data to continue with newer data (results will differ).
"""
import argparse
import hashlib
import os
import shutil
import urllib.request
import zipfile

from config import AMW, RAW

EXT = f"{RAW}/ext"
FILES = {
    f"{RAW}/amazon_basin_detections.geojson":
        "https://data.source.coop/earthgenome/amazon-mining-watch/amazon_basin_detections.geojson",
    f"{RAW}/Amazon_ACA.geojson":
        "https://raw.githubusercontent.com/earthrise-media/mining-detector/main/data/boundaries/Amazon_ACA.geojson",
    f"{RAW}/ne_10m_admin_0_countries.geojson":
        "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_10m_admin_0_countries.geojson",
    f"{EXT}/hydrorivers_sa.zip":
        "https://data.hydrosheds.org/file/HydroRIVERS/HydroRIVERS_v10_sa_shp.zip",
}


DOWNLOADED = "2026-12-01"
SHA256 = {
    f"{RAW}/amazon_basin_detections.geojson": "0202476b76b0766947ece1920d3db27ce64cfd01f60b5568bd58c2b594c5f69b",
    f"{RAW}/Amazon_ACA.geojson": "899358d6675167ac41b31d87e7f383217a074e8847d57a0d440e2f7e8cf72597",
    f"{RAW}/ne_10m_admin_0_countries.geojson": "239eec57ac17f100a11e2536cffc56752c318b50ae765b0918ff7aab4ce8f255",
    f"{EXT}/hydrorivers_sa.zip": "38bfdcdfcc0698b1b37c1700434bcd65e792244d704153f055969f356d5cc7d5",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(path, url):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        print(f"skip  {path}")
        return
    print(f"get   {path}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research data download)"})
    tmp = path + ".part"
    with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    os.replace(tmp, path)  # only keep complete downloads


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--accept-new-data", action="store_true",
                    help="continue even if a file differs from the version used for the published results")
    a = ap.parse_args()
    os.makedirs(EXT, exist_ok=True)
    for path, url in FILES.items():
        fetch(path, url)
    changed = [p for p, h in SHA256.items() if sha256(p) != h]
    if changed:
        msg = (f"These files differ from the versions downloaded on {DOWNLOADED} and used for results/:\n  "
               + "\n  ".join(changed))
        if not a.accept_new_data:
            raise SystemExit(msg + "\nRerun with --accept-new-data to use them anyway (results will differ).")
        print("WARNING: " + msg)
    else:
        print(f"all files match the versions downloaded on {DOWNLOADED}")
    if not os.path.exists(f"{EXT}/HydroRIVERS_v10_sa_shp"):
        with zipfile.ZipFile(f"{EXT}/hydrorivers_sa.zip") as z:
            z.extractall(EXT)
    # Mining detections: GeoJSON -> Parquet (much faster to read)
    if not os.path.exists(AMW):
        import geopandas as gpd
        gpd.read_file(f"{RAW}/amazon_basin_detections.geojson").to_parquet(AMW)
    print("done")


if __name__ == "__main__":
    main()
