import pandas as pd

# 1. Memuat Dataset
df = pd.read_csv('/content/sample_data/melb_data.csv')

# 2. Eksplorasi Tipe Data dan Missing Values
print("=== KLASIFIKASI TIPE DATA & MISSING VALUES ===")
for col in df.columns:
    tipe_data = df[col].dtype
    missing_vals = df[col].isnull().sum()

    # Menentukan apakah Kategorik (object) atau Numerik (int/float)
    if tipe_data == 'object':
        kategori = "Kualitatif (Kategorik)"
    else:
        kategori = "Kuantitatif (Numerik)"

    print(f"Fitur: {col}")
    print(f" ├─ Kelompok       : {kategori}")
    print(f" ├─ Tipe Data Asli : {tipe_data}")
    print(f" └─ Data Kosong    : {missing_vals} baris")
    print("-" * 40)

# 3. Ringkasan Statistik Numerik
print("\n=== RINGKASAN STATISTIK (NUMERIK) ===")
# Fungsi .T (Transpose) memutar baris menjadi kolom agar tabel turun ke bawah
statistik_numerik = df.describe().T
print(statistik_numerik)

# 4. Ringkasan Statistik Kategorik
print("\n=== RINGKASAN STATISTIK (KATEGORIK) ===")
statistik_kategorik = df.describe(include=['object']).T
print(statistik_kategorik)
