"""
Step 1. Download the public data into data/raw/.   python src/download_data.py

Sources
  Amazon Mining Watch detections (Earth Genome / Pulitzer Center, CC-BY-4.0)
  Amazon Mining Watch coverage boundary (earthrise-media/mining-detector on GitHub)
  Natural Earth 1:10m country borders v5.1.2 (public domain)
  HydroRIVERS v1.0, South America (hydrosheds.org)
  RAISG indigenous territories 2018 (via WRI's public ArcGIS mirror; name, category, status, country only)
  Optional, not downloaded: RAISG natural protected areas. RAISG shares this shapefile only with registered users
  (free; raisg.org/en/maps). Unzip it into data/raw/raisg_protected_areas/ and src/expected_counts.py uses it.

Total download: roughly 0.5 GB. Files already present are skipped.

Pinned data: the results in results/ were produced with the files downloaded on 2026-12-01, identified by the
SHA-256 checksums below. The Amazon Mining Watch file is served from a live URL and is updated as new detections
come in (and as provisional ones are confirmed), so a later download may differ. The script checks every file
and stops if one does not match; run with --accept-new-data to continue with newer data (results will differ).
"""
import argparse
import hashlib
import json
import os
import shutil
import urllib.parse
import urllib.request
import zipfile

from config import AMW, INDIGENOUS, RAW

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


WRI = "https://gis.wri.org/server/rest/services/Amazon_Mining"
INDIGENOUS_COUNT = 3675   # territories in the version used for results/


def download_arcgis(layer, path, fields, page=1000):
    """All features of an ArcGIS map-server layer as GeoJSON (paged; geometry simplified to ~100 m)."""
    feats, start = [], 0
    while True:
        q = urllib.parse.urlencode({"where": "1=1", "outFields": fields, "outSR": 4326, "f": "geojson",
                                    "resultRecordCount": page, "resultOffset": start, "orderByFields": "OBJECTID",
                                    "maxAllowableOffset": 0.001})
        req = urllib.request.Request(f"{WRI}/{layer}/query?{q}",
                                     headers={"User-Agent": "Mozilla/5.0 (research data download)"})
        with urllib.request.urlopen(req, timeout=300) as r:
            got = json.load(r).get("features", [])
        feats += got
        if len(got) < page:
            break
        start += len(got)
    with open(path + ".part", "w") as f:
        json.dump({"type": "FeatureCollection", "features": feats}, f)
    os.replace(path + ".part", path)
    return len(feats)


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
    if not os.path.exists(INDIGENOUS):
        print(f"get   {INDIGENOUS}")
        download_arcgis("Indigenous_territories_RAISG/MapServer/0", INDIGENOUS, "pais,categoria,nombre,status")
    with open(INDIGENOUS) as f:
        n = len(json.load(f)["features"])
    if n != INDIGENOUS_COUNT:
        print(f"WARNING: {INDIGENOUS} has {n} territories, not {INDIGENOUS_COUNT} as in the version used for results/")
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
