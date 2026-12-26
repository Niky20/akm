# %% 1. Persiapan

import os
os.environ["OMP_NUM_THREADS"] = "1"
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
from itertools import product
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shapely
from netCDF4 import Dataset, num2date
from sklearn.ensemble import RandomForestRegressor
from IPython.display import display

DATA = Path("data")
ARSIP = DATA / "arsip.zip"
HASIL = Path("hasil")
HASIL.mkdir(exist_ok=True)
TAHUN = range(2012, 2026)
KAL = pd.date_range("2012-01-01", "2025-12-31")
UJI = pd.Timestamp("2023-01-01")
with ZipFile(ARSIP) as z:
    assert z.testzip() is None
    sidik = {s: sha256(z.read(s)).hexdigest() for s in z.namelist()}
for x in DATA.glob("*.xlsx"):
    sidik[x.name] = sha256(x.read_bytes()).hexdigest()
pd.Series(sidik, name="sha256").to_csv(HASIL / "sidik_input.csv")
import warnings
from matplotlib.colors import LinearSegmentedColormap
from sklearn.inspection import permutation_importance
from statsmodels.discrete.discrete_model import NegativeBinomial, Poisson
from xgboost import XGBRegressor
SEED = 42
GRAFIK = HASIL
WARNA = {
    "biru": "#2a78d6", "oranye": "#eb6834", "aqua": "#1baf7a",  # seri 1-3
    "merah": "#e34948",                                          # nilai positif / hangat
    "biru_muda": "#cde2fb", "tinta": "#0b0b0b", "teks": "#52514e",
    "redup": "#898781", "dasar": "#c3c2b7", "grid": "#e1e0d9",
}
DIVERGEN = LinearSegmentedColormap.from_list(
    "biru_abu_merah", ["#1c5cab", "#86b6ef", "#f0efec", "#f2a19a", "#c23b3a"])
NAMA_BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]

plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "axes.edgecolor": WARNA["dasar"], "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": WARNA["grid"], "grid.linewidth": 0.6,
    "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlecolor": WARNA["tinta"], "axes.labelcolor": WARNA["teks"], "axes.labelsize": 9.5,
    "xtick.color": WARNA["dasar"], "ytick.color": WARNA["dasar"],
    "xtick.labelcolor": WARNA["teks"], "ytick.labelcolor": WARNA["teks"],
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 1.6,
})


def simpan(fig, nama):
    # Simpan grafik ke hasil lalu tampilkan.
    fig.savefig(GRAFIK / f"{nama}.png")
    plt.show()


def ribuan(n):
    # Bilangan bulat dengan titik sebagai pemisah ribuan.
    return f"{int(round(n)):,}".replace(",", ".")

# %% 2. Membaca data mentah

PUSAT = {"Weda": (0.4764089, 128.0012881), "Obi": (-1.5614331, 127.4210337)}

def jarak_km(lat, lon, pusat):
    p, q = np.radians(pusat)
    a, b = np.radians(lat), np.radians(lon)
    h = np.sin((a-p)/2)**2 + np.cos(a)*np.cos(p)*np.sin((b-q)/2)**2
    return 12742 * np.arcsin(np.sqrt(h.clip(0, 1)))

def baca_titik(z):
    fitur = json.loads(z.read("raw/id.geojson"))["features"]
    mu, = [g for g in fitur if g["properties"]["shapeISO"] == "ID-MU"]
    batas = shapely.make_valid(shapely.geometry.shape(mu["geometry"]))
    shapely.prepare(batas)
    audit, kumpulan = [], []
    for tahun in TAHUN:
        df = pd.read_csv(z.open(f"raw/modis_{tahun}_Indonesia.csv"),
                         parse_dates=["acq_date"], dtype={"version": str})
        t = df.acq_date.dt
        assert len(df) > 10000 and t.year.eq(tahun).all() and t.month.nunique() == 12
        assert df.instrument.eq("MODIS").all() and df.confidence.between(0, 100).all()
        assert df.latitude.between(-90, 90).all() and df.longitude.between(-180,180).all()
        assert df.type.isin([0, 1, 2, 3]).all()
        kunci = ["latitude","longitude","acq_date","acq_time","satellite"]
        unik = df.drop_duplicates(kunci)
        prov = unik[shapely.intersects_xy(batas, unik.longitude, unik.latitude)]
        lolos = prov[(prov.type == 0) & (prov.confidence >= 30)].copy()
        audit.append([tahun, df.version.iloc[0], len(df), len(df)-len(unik), len(prov), len(lolos)])
        kumpulan.append(lolos)
    return pd.concat(kumpulan, ignore_index=True), pd.DataFrame(audit, columns=[
        "tahun","versi","Indonesia","kembar","provinsi","kandidat"]).set_index("tahun")

with ZipFile(ARSIP) as z:
    titik, audit = baca_titik(z)

# %% 3. Praproses

jarak = pd.DataFrame({k: jarak_km(titik.latitude, titik.longitude, v)
                      for k, v in PUSAT.items()})
titik["lokasi"] = jarak.idxmin(axis=1)
titik["km"] = jarak.min(axis=1)
for radius in (0, 1, 3, 5):
    buang = (titik.acq_date.dt.year >= 2020) & (titik.km <= radius) & (radius > 0)
    audit[f"r{radius}"] = titik[~buang].groupby(titik.acq_date.dt.year).size().reindex(audit.index, fill_value=0)
    if radius == 3:
        titik["dikeluarkan"] = buang
y = titik[~titik.dikeluarkan].groupby("acq_date").size().reindex(KAL, fill_value=0).rename("y")
assert (audit.r0 >= audit.r1).all() and (audit.r1 >= audit.r3).all() and (audit.r3 >= audit.r5).all()
assert y.sum() == audit.r3.sum()
titik.to_csv(HASIL / "titik_dan_jarak.csv", index=False)
audit.to_csv(HASIL / "audit_tahunan.csv")
display(audit)
print(audit.drop(columns="versi").sum(), titik[titik.dikeluarkan].lokasi.value_counts())
print("Nol, total dan uji:", y.eq(0).mean(), y.loc[UJI:].eq(0).mean())

# %% 3.1 Verifikasi SST

def lokal(awalan):
    file, = DATA.glob(awalan + "*.xlsx")
    df = pd.read_excel(file, sheet_name="Harian", index_col="tanggal")
    assert df.index.equals(KAL) and not df.isna().any().any()
    return df

sst = lokal("sst_")
hujan = lokal("curah_").curah_hujan_mm_hari
assert hujan.ge(0).all() and sst.sst_C.between(15, 40).all()
assert (sst.sst_min_sel_C <= sst.sst_C).all() and (sst.sst_C <= sst.sst_maks_sel_C).all()
with ZipFile(ARSIP) as z:
    cek = []
    for tahun in TAHUN:
        tanggal = pd.Timestamp(tahun, 10, 15)
        with Dataset("mem", memory=z.read(f"nc/{tahun}1015.nc")) as nc:
            waktu = nc["time"]
            assert num2date(waktu[0], waktu.units).strftime("%Y%m%d") == f"{tahun}1015"
            lat, lon = nc["lat"][:], nc["lon"][:]
            blok = nc["sst"][0, 0, abs(lat)<3, (lon>124)&(lon<130)]
            assert blok.count() == sst.at[tanggal, "sel_laut"]
            cek.append((tanggal, blok.count(), blok.mean(), sst.at[tanggal,"sst_C"]))
    oni = pd.read_csv(z.open("raw/oni.ascii.txt"), sep=r"\s+")
    dmi = pd.read_csv(z.open("raw/dmi.csv"), skiprows=1, names=["bulan","DMI"],
                      index_col=0, parse_dates=[0]).DMI
uji_sst = pd.DataFrame(cek, columns=["tanggal","sel","NOAA","lokal"])
uji_sst["selisih_abs"] = abs(uji_sst.NOAA - uji_sst.lokal)
assert uji_sst.selisih_abs.max() < 0.00051
uji_sst.to_csv(HASIL / "cek_sst.csv", index=False)
display(uji_sst)

# %% 3.2 ENSO dan IOD

musim = "DJF JFM FMA MAM AMJ MJJ JJA JAS ASO SON OND NDJ".split()
bulan = oni.SEAS.map(dict(zip(musim, range(1,13))))
oni.index = pd.to_datetime(dict(year=oni.YR, month=bulan, day=1))
assert oni.index.is_unique and dmi.index.is_unique
periode = KAL.to_period("M").to_timestamp()
data = pd.DataFrame({"y":y, "hujan":hujan, "sst":sst.sst_C,
                     "ONI":oni.ANOM.reindex(periode - pd.DateOffset(months=3)).to_numpy(),
                     "DMI":dmi.reindex(periode - pd.DateOffset(months=2)).to_numpy()})
assert data[["ONI","DMI"]].abs().lt(6).all().all()
data.to_csv(HASIL / "harian.csv")
display(data.describe().round(3))
data["anomali_sst"] = sst.anomali_sst_C
harian = data.rename(columns={"y":"hotspot"})
bulanan = harian.groupby(KAL.to_period("M")).agg({"hotspot":"sum","hujan":"mean","sst":"mean"})
data.to_csv(HASIL/"harian.csv")

# %% 4. Eksplorasi iklim

fig,ax = plt.subplots(figsize=(9,4.4))
ax.axis("off")
steps = ["1. Arsip tahunan MODIS\nBatas provinsi dan iklim NOAA",
         "2. Tipe 0 dan keyakinan ≥ 30\nRadius industri sejak 2020",
         "3. Pemeriksaan SST dan indeks\nEksplorasi harian dan bulanan",
         "4. Target dan fitur berjeda\nUji informasi masa depan",
         "5. Lima validasi tahunan\nJendela latih meluas",
         "6. RF, NB2 dan XGBoost\nRegresi jumlah hotspot",
         "7. Uji 2023–2025\nHarian dan tujuh horizon",
         "8. Galat dan interpretasi\nPerbandingan pada 156 minggu"]
for i,teks in enumerate(steps):
    x = .24 if i<4 else .76
    v = .87-.245*(i if i<4 else 7-i)
    ax.text(x,v,teks,ha="center",va="center",fontsize=12,
            bbox=dict(boxstyle="round,pad=.48",fc="#eef5ff",ec="#2a78d6"))
    if i==3:
        ax.annotate("",(.56,v),(.44,v),arrowprops=dict(arrowstyle="->"))
    elif i!=7:
        arah = -1 if i<3 else 1
        ax.annotate("",(x,v+.164*arah),(x,v+.08*arah),arrowprops=dict(arrowstyle="->"))
simpan(fig,"g1")
with ZipFile(ARSIP) as z:
    batas = {"features":[f for f in json.loads(z.read("raw/id.geojson"))["features"]
                         if f["properties"]["shapeISO"]=="ID-MU"]}
fig,axes = plt.subplots(1,2,figsize=(10,4.7),layout="constrained")
for ax in axes:
    for area in batas["features"]:
        for pol in shapely.get_parts(shapely.geometry.shape(area["geometry"])):
            ax.plot(*pol.exterior.xy,color="#87939f",lw=.6)
    ax.set_aspect("equal")
    ax.set(xlabel="Bujur (°BT)",ylabel="Lintang (°)")
keep = titik[~titik.dikeluarkan]
for ax,df,nama,warna in zip(axes,[keep,titik[titik.dikeluarkan]],["Diterima","Dikeluarkan"],["#2a78d6","#de5535"]):
    ax.scatter(df.longitude,df.latitude,s=10,alpha=.6,c=warna)
    ax.set_title(f"{nama} ({len(df):,} titik)".replace(",","."))
for nama,(lat,lon) in PUSAT.items():
    axes[1].annotate(nama,(lon,lat),xytext=(10,7),textcoords="offset points")
simpan(fig,"g2")
ik = bulanan.copy()
ik.index = ik.index.to_timestamp()
ik["ONI"],ik["DMI"] = oni.ANOM,dmi
fig,axes = plt.subplots(2,1,figsize=(10,4),sharex=True,layout="constrained")
for ax,n in zip(axes,["ONI","DMI"]):
    ax.bar(ik.index,ik[n],width=30,color=np.where(ik[n]>=0,"#d75235","#2a78d6"))
    ax.set(ylabel=n+" (°C)")
simpan(fig,"g3")
korelasi = ik.corr(method="spearman")
ik.to_csv(HASIL/"bulanan.csv")
display(korelasi.round(3))
fig,ax = plt.subplots(figsize=(6.5,3.6),layout="constrained")
ax.grid(False)
ax.imshow(korelasi,vmin=-1,vmax=1,cmap=DIVERGEN,aspect="auto")
ax.set_xticks(range(5),ik.columns)
ax.set_yticks(range(5),ik.columns)
for i,j in product(range(5),repeat=2):
    ax.text(j,i,f"{korelasi.iloc[i,j]:.2f}",ha="center",va="center",
            color="white" if abs(korelasi.iloc[i,j])>.65 else "black")
simpan(fig,"g4")

# %% 5. Pembentukan target

y = harian["hotspot"]
display(pd.Series({
    "jumlah hari": ribuan(len(y)),
    "total hotspot": ribuan(y.sum()),
    "hari dengan hotspot": f"{ribuan((y > 0).sum())} ({(y > 0).mean():.1%})",
    "rerata per hari": f"{y.mean():.3f}",
    "varians": f"{y.var():.3f}",
    "rasio varians/rerata": f"{y.var() / y.mean():.1f}",
    "median | persentil 95 | persentil 99": f"{y.median():.0f} | {y.quantile(0.95):.0f} | {y.quantile(0.99):.0f}",
    "maksimum": f"{y.max()} hotspot pada {y.idxmax().date()}",
    "hari tanpa hotspot: aktual vs Poisson": f"{(y == 0).mean():.1%} vs {np.exp(-y.mean()):.1%}",
}, name="target Y_t").to_frame())

fig, sumbu = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [2.2, 1]})
ax = sumbu[0]
ax.bar(bulanan.index.to_timestamp(), bulanan["hotspot"], width=24, color=WARNA["biru"], linewidth=0)
puncak = bulanan["hotspot"].idxmax()
ax.annotate(f"{NAMA_BULAN[puncak.month - 1]} {puncak.year}: {bulanan['hotspot'].max()} hotspot",
            (puncak.to_timestamp(), bulanan["hotspot"].max()), xytext=(8, -2), textcoords="offset points",
            fontsize=8, color=WARNA["teks"], va="top")
ax.set(title="Jumlah hotspot per bulan", ylabel="hotspot/bulan")
ax = sumbu[1]
per_bulan = harian.groupby(harian.index.month)["hotspot"].mean()
ax.plot(range(1, 13), per_bulan, marker="o", markersize=6, color=WARNA["biru"])
ax.set_xticks(range(1, 13), NAMA_BULAN, fontsize=7.5)
ax.set(title="Rerata hotspot per hari menurut bulan", ylabel="hotspot/hari", ylim=(0, None))
fig.tight_layout()
simpan(fig, "06_target_bulanan")

# %% 5.1 Sebaran dan autokorelasi

fig, sumbu = plt.subplots(1, 2, figsize=(11, 3.6))
frekuensi = y.clip(upper=10).value_counts().reindex(range(11), fill_value=0)
ax = sumbu[0]
ax.bar(range(11), frekuensi.where(frekuensi > 0), width=0.7, color=WARNA["biru"])
ax.set_yscale("log")
ax.set_xticks(range(11), [str(i) for i in range(10)] + ["≥10"])
ax.set(title="Sebaran jumlah hotspot harian", xlabel="hotspot per hari", ylabel="jumlah hari (skala log)")
ax.annotate(f"{frekuensi[0] / len(y):.0%} hari\ntanpa hotspot", (0, frekuensi[0]), xytext=(14, -4),
            textcoords="offset points", fontsize=8, color=WARNA["teks"], va="top")
ax = sumbu[1]
jeda_hari = list(range(1, 17))
acf = pd.Series([y.autocorr(k) for k in jeda_hari], index=jeda_hari)
ax.bar(jeda_hari, acf, width=0.6, color=WARNA["biru"])
ax.set_xticks(jeda_hari)
ax.set(title="Autokorelasi jumlah hotspot harian", xlabel="jeda (hari)", ylabel="korelasi")
fig.tight_layout()
simpan(fig, "07_target_sebaran_acf")

per_tahun = harian.groupby(harian.index.year)["hotspot"].agg(
    total="sum", hari_berhotspot=lambda s: int((s > 0).sum()),
    maksimum_harian="max")
per_tahun["versi FIRMS"] = titik.groupby(titik["acq_date"].dt.year)["version"].agg(lambda v: ", ".join(map(str, sorted(v.unique()))))
per_tahun.index.name = "tahun"
display(per_tahun.T)

# %% 5.2 Kuartil hujan

hujan30 = harian["hujan"].shift(1).rolling(30).mean()
kuartil = pd.DataFrame({"hujan30": hujan30, "jumlah": harian["hotspot"]}).dropna()
kuartil["kuartil"] = kuartil.groupby(kuartil.index.month)["hujan30"].transform(
    lambda s: np.ceil(4 * s.rank(method="first") / len(s)).astype(int))
ringkas_kuartil = pd.DataFrame({
    "rerata hotspot/hari": kuartil.groupby("kuartil")["jumlah"].mean(),
    "rerata tanpa 2015": kuartil[kuartil.index.year != 2015].groupby("kuartil")["jumlah"].mean(),
}).rename(index={1: "Q1 (terkering)", 2: "Q2", 3: "Q3", 4: "Q4 (terbasah)"})
fig, ax = plt.subplots(figsize=(7.5, 3.6))
posisi = np.arange(4)
for kolom, geser, warna, label in [
    ("rerata hotspot/hari", -0.19, "biru", "semua tahun"),
    ("rerata tanpa 2015", 0.19, "oranye", "tanpa 2015"),
]:
    nilai = ringkas_kuartil[kolom]
    batang = ax.bar(posisi + geser, nilai, width=0.36, color=WARNA[warna], label=label)
    ax.bar_label(batang, labels=[f"{v:.3f}".replace(".", ",") for v in nilai], padding=3, fontsize=8)
ax.set_xticks(posisi, ringkas_kuartil.index)
ax.set(title="Rerata jumlah hotspot harian menurut hujan 30 hari sebelumnya",
       ylabel="hotspot/hari", xlabel="kuartil hujan dalam bulan kalender yang sama")
ax.margins(y=0.15)
ax.legend()
ax.grid(axis="x", visible=False)
simpan(fig, "08_hotspot_kuartil_hujan")
display(ringkas_kuartil.round(3))

# %% 6. Penentuan fitur

JENDELA_HOTSPOT = [3, 7, 14, 30]
JENDELA_HUJAN = [3, 7, 14, 30, 60, 90]
JENDELA_SST = [7, 30, 90]
JENDELA_INDEKS = [7, 30, 60, 90]
AMBANG_KERING = 1.0  # mm/hari, rerata kotak


def hari_kering_berturut(seri_hujan, ambang=AMBANG_KERING):
    # Jumlah hari berturut-turut dengan hujan < ambang yang berakhir pada hari itu.
    kering = seri_hujan < ambang
    return kering.groupby((~kering).cumsum()).cumsum()


def buat_kandidat(harian):
    # Kandidat fitur untuk setiap hari target t; semuanya hanya memakai data sampai t-1.
    kemarin = harian.shift(1)
    f = pd.DataFrame(index=harian.index)
    f["log1p_hotspot_kemarin"] = np.log1p(kemarin["hotspot"])
    f["log1p_hotspot_2hari"] = np.log1p(harian["hotspot"].shift(2))
    for w in JENDELA_HOTSPOT:
        f[f"log1p_rerata_hotspot_{w}h"] = np.log1p(kemarin["hotspot"].rolling(w).mean())
    f["hari_berhotspot_7h"] = (kemarin["hotspot"] > 0).astype(float).rolling(7).sum()
    f["hujan_kemarin"] = kemarin["hujan"]
    for w in JENDELA_HUJAN:
        f[f"rerata_hujan_{w}h"] = kemarin["hujan"].rolling(w).mean()
    f["hari_kering_berturut"] = hari_kering_berturut(harian["hujan"]).shift(1)
    f["anomali_sst_kemarin"] = kemarin["anomali_sst"]
    for w in JENDELA_SST:
        f[f"rerata_anomali_sst_{w}h"] = kemarin["anomali_sst"].rolling(w).mean()
    f["ONI"], f["DMI"] = harian.ONI, harian.DMI
    hari_ke = harian.index.dayofyear - 1
    panjang_tahun = np.where(harian.index.is_leap_year, 366, 365)
    sudut = 2 * np.pi * hari_ke / panjang_tahun
    f["sin_tahun"], f["cos_tahun"] = np.sin(sudut), np.cos(sudut)
    f["sin_setengah_tahun"], f["cos_setengah_tahun"] = np.sin(2 * sudut), np.cos(2 * sudut)
    return f



dasar = ["log1p_hotspot_kemarin","log1p_hotspot_2hari","log1p_rerata_hotspot_7h",
         "hujan_kemarin","rerata_hujan_30h"]
lokal = dasar + ["hari_kering_berturut","sin_tahun","cos_tahun","sin_setengah_tahun","cos_setengah_tahun"]
SET = {"dasar":dasar,"lokal":lokal,"iklim":lokal+["rerata_anomali_sst_30h","ONI","DMI"]}
def fitur(d):
    return buat_kandidat(d.rename(columns={"y":"hotspot"}))[SET["iklim"]].iloc[30:]

X = fitur(data)
assert np.isfinite(X).all().all() and len(X)==5084
for t in ["2015-10-22","2018-01-01","2023-01-01","2025-12-22"]:
    ubah = data.copy()
    ubah.loc[t:, ["y","sst","anomali_sst","hujan"]] = 999
    pd.testing.assert_frame_equal(fitur(ubah).loc[:t], X.loc[:t])
    m = pd.Timestamp(t).replace(day=1)
    assert X.at[pd.Timestamp(t),"ONI"] == oni.at[m-pd.DateOffset(months=3),"ANOM"]
    assert X.at[pd.Timestamp(t),"DMI"] == dmi.at[m-pd.DateOffset(months=2)]
print("Uji waktu lolos. Jumlah baris dan fitur:", X.shape)

# %% 7. Random Forest dan regresi binomial negatif

RF_AWAL = {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 12,
           "max_features": 0.75, "criterion": "squared_error"}


def latih_rf(X, y, param=None):
    # Random Forest Regressor; `param` menimpa konfigurasi awal.
    model = RandomForestRegressor(random_state=SEED, n_jobs=-1, **{**RF_AWAL, **(param or {})})
    return model.fit(X, y)


def titik_awal_nb(y, desain):
    # Titik awal NB2: koefisien regresi Poisson dan alpha = 1. Bila Poisson-Newton gagal
    # (matriks Hessian singular), dicoba BFGS; bila tetap gagal, semua koefisien 0 kecuali intersep.
    for metode in ["newton", "bfgs"]:
        try:
            koef = Poisson(y, desain).fit(disp=False, maxiter=500, method=metode).params
            if np.isfinite(koef).all():
                return np.append(koef, 1.0)
        except (np.linalg.LinAlgError, ValueError):
            pass
    awal = np.zeros(desain.shape[1] + 1)
    awal[list(desain.columns).index("intersep")] = np.log(y.mean())
    awal[-1] = 1.0
    return awal


class BinomialNegatif:
    # Regresi binomial negatif NB2 (link log); koefisien dan alpha diestimasi dengan MLE.

    def fit(self, X, y):
        desain = X.assign(intersep=1.0)
        model = NegativeBinomial(y, desain, loglike_method="nb2")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            awal = titik_awal_nb(y, desain)
            hasil_fit = None
            for metode in ["newton", "bfgs", "lbfgs"]:
                try:
                    coba = model.fit(start_params=awal, method=metode, maxiter=1000, disp=False)
                except (np.linalg.LinAlgError, ValueError):
                    continue
                if coba.mle_retvals["converged"] and np.isfinite(coba.params).all():
                    hasil_fit = coba
                    break
            if hasil_fit is None:
                raise RuntimeError("Estimasi binomial negatif belum konvergen.")
        self.fitur, self.hasil, self.metode = list(X.columns), hasil_fit, metode
        return self

    def predict(self, X):
        return np.asarray(self.hasil.predict(X[self.fitur].assign(intersep=1.0)))

    @property
    def alpha(self):
        return float(self.hasil.params["alpha"])

    def tabel_koefisien(self):
        h, ci = self.hasil, self.hasil.conf_int()
        tabel_koef = pd.DataFrame({"koefisien": h.params, "galat baku": h.bse, "p-value": h.pvalues,
                                   "IRR = exp(koef)": np.exp(h.params),
                                   "IRR 2,5%": np.exp(ci[0]), "IRR 97,5%": np.exp(ci[1])})
        tabel_koef.loc["alpha", ["IRR = exp(koef)", "IRR 2,5%", "IRR 97,5%"]] = np.nan
        return tabel_koef


def skor(aktual, prediksi):
    a, p = np.asarray(aktual, float), np.asarray(prediksi, float)
    galat = p - a
    return {"MAE": np.abs(galat).mean(), "RMSE": np.sqrt(np.mean(galat ** 2))}

# %% 7.1 XGBoost satu tahap

GRID = {"RF":[12,30], "NB2":[0], "XGBoost":[2,4]}
def prediksi(k, latih, target, nilai, simpan_model=False):
    nama, kelompok, param = k
    a, b = latih[SET[kelompok]], nilai[SET[kelompok]]
    assert a.index.equals(target.index) and a.index.max() < b.index.min()
    if nama == "RF":
        model = latih_rf(a, target, {"min_samples_leaf":param})
    elif nama == "NB2":
        model = BinomialNegatif().fit(a,target)
        assert model.alpha > 0
    elif nama == "XGBoost":
        opsi = dict(n_estimators=100,max_depth=param,learning_rate=0.05,tree_method="hist",
                    min_child_weight=5,reg_lambda=1,random_state=SEED,n_jobs=1)
        model = XGBRegressor(objective="count:poisson", **opsi)
        model.fit(a, target)
    else:
        raise ValueError(f"Model tidak dikenal: {nama}")
    p = model.predict(b).astype(float)
    assert np.isfinite(p).all() and (p>=0).all()
    if simpan_model:
        akhir[nama] = model
    return p

def total7(s):
    return s.rolling(7).sum().shift(-6)

def senin_lengkap(idx):
    return idx[(idx.weekday==0) & (idx + pd.Timedelta(days=6) <= idx.max())]

# %% 8. Tuning dan validasi silang

def validasi(mingguan=False):
    baris = []
    for tahun in range(2018,2023):
        a, b = X[X.index.year<tahun], X[X.index.year==tahun]
        target = y
        if mingguan:
            a,b = a.loc[senin_lengkap(a.index)], b.loc[senin_lengkap(b.index)]
            target = total7(y)
            assert a.index.max()+pd.Timedelta(days=6)<b.index.min()
        assert b.index.max()<UJI
        for nama, daftar in GRID.items():
            for grup,param in product(SET,daftar):
                p = prediksi((nama,grup,param),a,target.loc[a.index],b)
                baris.append([nama,grup,param,tahun,len(a),len(b),*skor(target.loc[b.index],p).values()])
    cv = pd.DataFrame(baris,columns=["model","fitur","param","tahun","n_latih","n_validasi","MAE","RMSE"])
    ringkas = cv.groupby(["model","fitur","param"]).RMSE.mean().sort_values()
    assert len(cv)==75 and len(ringkas)==15
    return cv,{m:next(k for k in ringkas.index if k[0]==m) for m in GRID},ringkas.index[0]
cv,pilih,utama = validasi()
cvm,pilih_m,utama_m = validasi(True)
for nama,tabel in [("harian",cv),("mingguan",cvm)]:
    tabel.to_csv(HASIL/f"validasi_{nama}.csv",index=False)
    display(tabel.groupby(["model","fitur","param"]).RMSE.agg(["mean","std"]).sort_values("mean"))
print("Pilihan murni validasi:",utama,utama_m)

# %% 8.1 Evaluasi akhir

latih, tes = X[X.index < UJI], X[X.index>=UJI]
akhir = {}
def banding(t):
    return pd.DataFrame({n:skor(t.aktual,t[n]) for n in t.columns[1:]}).T
def evaluasi(a,b,z,pilihan,harian=False):
    awal,akhir_uji = pd.DataFrame({"aktual":z.loc[b.index]}),pd.DataFrame({"aktual":z.loc[b.index]})
    for nama,k in pilihan.items():
        awal[nama] = prediksi((nama,"iklim",GRID[nama][0]),a,z.loc[a.index],b)
        akhir_uji[nama] = prediksi(k,a,z.loc[a.index],b,harian)
    return awal, akhir_uji
awal, uji = evaluasi(latih,tes,y,pilih,True)
uji["Nol"],uji["Persistensi"],uji["Rerata 7"] = 0.,y.shift().loc[tes.index],y.shift().rolling(7).mean().loc[tes.index]
uji["Rerata latih"] = y.loc[latih.index].mean()
uji["Klimatologi"] = tes.index.month.map(y.loc[latih.index].groupby(latih.index.month).mean())
hasil = banding(uji)
for label,batas in [("positif",1),("puncak",3)]:
    sub = uji[uji.aktual>=batas]
    hasil["MAE_"+label] = banding(sub).MAE
    print(label,len(sub))
awal.to_csv(HASIL/"awal_harian.csv")
uji.to_csv(HASIL/"prediksi_harian.csv")
hasil.to_csv(HASIL/"skor_harian.csv")
display(banding(awal),hasil)

# %% 9. Evaluasi per tahun

tahun_uji = pd.concat({th:banding(g) for th,g in uji.groupby(uji.index.year)})
tahun_uji.to_csv(HASIL/"skor_per_tahun.csv")
display(tahun_uji)

# %% 10. Interpretasi model

irr = akhir["NB2"].tabel_koefisien()
irr.to_csv(HASIL/"irr.csv")
display(irr)
penting = {}
for m in ["RF","XGBoost"]:
    kol = SET[pilih[m][1]]
    imp = permutation_importance(akhir[m],tes[kol],uji.aktual,n_repeats=5,random_state=42,
                                 scoring="neg_root_mean_squared_error")
    penting[m] = pd.Series(imp.importances_mean,index=kol)
penting = pd.DataFrame(penting)
penting.to_csv(HASIL/"penting.csv")
display(penting)

# %% 11. Prediksi mingguan

senin = senin_lengkap(tes.index)
asal = X.loc[senin]
am,langsung = evaluasi(latih.loc[senin_lengkap(latih.index)],asal,total7(y),pilih_m)
am.to_csv(HASIL/"awal_mingguan.csv")
minggu = langsung.copy()
minggu["Nol"] = 0.
minggu["Persistensi"] = total7(y).shift(7).loc[senin]
minggu["Rerata 4 minggu"] = y.shift().rolling(28).mean().loc[senin]*7
for nama,k in pilih.items():
    horizon = pd.DataFrame(index=senin)
    for h in range(7):
        a = latih[latih.index+pd.Timedelta(days=h)<UJI]
        assert a.index.max()+pd.Timedelta(days=h)<UJI
        horizon[f"H{h+1}"] = prediksi(k,a,y.shift(-h).loc[a.index],asal)
    assert np.allclose(horizon.H1,uji.loc[senin,nama])
    minggu["H7 "+nama] = horizon.sum(axis=1)
    minggu["Update "+nama] = total7(uji[nama]).loc[senin]
    horizon.to_csv(HASIL/f"horizon_{nama}.csv")
assert len(senin)==156 and np.allclose(minggu.aktual,total7(uji.aktual).loc[senin])
minggu.to_csv(HASIL/"prediksi_mingguan.csv")
banding(minggu).to_csv(HASIL/"skor_mingguan.csv")
display(banding(am),banding(minggu))

# %% 11.1 Ketidakpastian

rng = np.random.default_rng(42)
idx = ((rng.integers(156,size=(2000,39,1))+np.arange(4))%156).reshape(2000,156)
def rmse_blok(m):
    return np.sqrt((((minggu[m]-minggu.aktual).to_numpy()[idx])**2).mean(axis=1))
selisih = {m:np.quantile(rmse_blok("H7 "+m)-rmse_blok(m),[.025,.5,.975]) for m in GRID}
interval = pd.DataFrame(selisih,index=["p025","median","p975"])
interval.to_csv(HASIL/"bootstrap.csv")
display(interval)

# %% 12. Menyimpan hasil

def garis(frame, nama, satuan):
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    ax.plot(frame.index, frame["aktual"], label="Aktual", color="#202226", lw=1.3)
    ax.plot(frame.index, frame["RF"], label="RF", color="#1966bd", lw=1.4)
    ax.plot(frame.index, frame["NB2"], label="NB2", color="#d55a13", lw=1.5)
    ax.plot(frame.index, frame["XGBoost"], label="XGBoost", color="#008264",
            lw=1.6, linestyle=(0, (3, 1.5)))
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.01),
              fontsize=11, handlelength=3, borderaxespad=0)
    bulan = pd.date_range(frame.index.min().replace(day=1), frame.index.max(), freq="4MS")
    ax.set_xticks(bulan, [f"{NAMA_BULAN[t.month-1]} {t.year}" for t in bulan])
    ax.tick_params(labelsize=10)
    ax.set_ylabel(satuan, fontsize=11)
    ax.margins(x=0.015, y=0.06)
    ax.set_ylim(bottom=-0.02 * ax.get_ylim()[1])
    simpan(fig, nama)
fig,axes = plt.subplots(1,2,figsize=(10,3.4),layout="constrained")
for ax,n in zip(axes,["MAE","RMSE"]):
    pd.DataFrame({"Awal":banding(awal)[n],"Terpilih":hasil.loc[list(GRID),n]}).plot.bar(
        ax=ax,rot=0,color=["#b8c1ca","#2170cb"],title=n+" harian")
    ax.axhline(hasil.at["Nol",n],ls="--",color="firebrick",lw=1)
    ax.set_ylim(0,hasil[n].loc[list(GRID)].max()*1.5)
simpan(fig,"g8")
garis(uji.rolling(7).mean(), "g9", "Hotspot per hari (rerata 7 hari)")
fig,ax = plt.subplots(figsize=(9,4.4),layout="constrained")
penting.sort_values("XGBoost").plot.barh(ax=ax,color=["#2170cb","#e27825"],xlabel="Perubahan RMSE")
simpan(fig,"g10")
mingguan = total7(y).loc[senin_lengkap(y.index)]
fig,axes = plt.subplots(1,2,figsize=(10,3.2),layout="constrained")
axes[0].plot(mingguan.index,mingguan,color="#2170cb")
axes[0].set_title("Jumlah hotspot per minggu")
axes[1].bar(range(1,13),[mingguan.autocorr(j) for j in range(1,13)],color="#2170cb")
axes[1].set(title="Autokorelasi",xlabel="Jeda (minggu)")
simpan(fig,"g11")
garis(minggu, "g12", "Hotspot per minggu")
fig,axes = plt.subplots(1,2,figsize=(10,3.5),layout="constrained")
for ax,n in zip(axes,["MAE","RMSE"]):
    v = banding(minggu)[n]
    pd.DataFrame({k or "Langsung":[v[k+m] for m in GRID] for k in ["","H7 ","Update "]},
                 index=list(GRID)).plot.bar(ax=ax,title=n+" mingguan",rot=0,color=["#667585","#2272cc","#17946a"])
    ax.axhline(v["Rerata 4 minggu"],ls="--",color="firebrick",lw=1)
    ax.legend(loc="upper right",fontsize=8)
simpan(fig,"g13")
print("Semua pemeriksaan selesai. Berkas hasil:",sorted(p.name for p in HASIL.iterdir()))
