"""Unduh ulang sumber publik ke arsip terpisah. Tidak memerlukan kunci API."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from hashlib import sha256
import json
import requests
from requests.adapters import HTTPAdapter

TAHUN = range(2012, 2026)
SUMBER = {
    "raw/metadata.json": "https://www.geoboundaries.org/api/current/gbOpen/IDN/ADM1/",
    "raw/oni.ascii.txt": "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt",
    "raw/dmi.csv": "https://psl.noaa.gov/data/timeseries/month/data/dmi.had.long.csv",
}
for tahun in TAHUN:
    nama = f"modis_{tahun}_Indonesia.csv"
    SUMBER["raw/" + nama] = f"https://firms.modaps.eosdis.nasa.gov/data/country/modis/{tahun}/{nama}"
    SUMBER[f"nc/{tahun}1015.nc"] = (
        "https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/"
        f"v2.1/access/avhrr/{tahun}10/oisst-avhrr-v02r01.{tahun}1015.nc")


def unduh(tujuan):
    if tujuan.exists():
        raise FileExistsError(f"Arsip sudah ada: {tujuan}")
    sementara = tujuan.with_suffix(".part")
    with requests.Session() as sesi, ZipFile(sementara, "w", ZIP_DEFLATED) as zipdata:
        sesi.mount("https://", HTTPAdapter(max_retries=3))
        sumber = SUMBER.copy()
        for nama in list(SUMBER) + ["raw/id.geojson"]:
            respons = sesi.get(sumber[nama], timeout=(15, 180))
            respons.raise_for_status()
            isi = respons.content
            if nama == "raw/metadata.json":
                sumber["raw/id.geojson"] = json.loads(isi)["gjDownloadURL"]
            if not isi or b"<html" in isi[:300].lower():
                raise ValueError(f"Respons tidak valid: {nama}")
            if "modis_" in nama and (not isi.startswith(b"latitude,longitude")
                                     or isi.count(b"\n") <= 10001):
                raise ValueError(f"Periksa arsip tahunan: {nama}")
            zipdata.writestr(nama, isi)
            print(nama, sha256(isi).hexdigest())
    sementara.rename(tujuan)


if __name__ == "__main__":
    unduh(Path(__file__).resolve().parent / "data" / "unduhan_baru.zip")
