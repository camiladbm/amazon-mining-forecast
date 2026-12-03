"""
Step 1. Download the public data into data/raw/.   python src/download_data.py

Sources
  Amazon Mining Watch detections (Earth Genome / Pulitzer Center, CC-BY-4.0)
  Amazon Mining Watch coverage boundary (earthrise-media/mining-detector on GitHub)
  Natural Earth 1:10m country borders v5.1.2 (public domain)
  HydroRIVERS v1.0, South America (hydrosheds.org)

Total download: roughly 0.5 GB. Files already present are skipped.
"""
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
    os.makedirs(EXT, exist_ok=True)
    for path, url in FILES.items():
        fetch(path, url)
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
