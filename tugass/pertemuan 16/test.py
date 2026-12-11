import pandas as pd
import numpy as np

df = pd.DataFrame({
    'Cabang': ['Jakarta', 'Jakarta', 'Jakarta', 'Surabaya', 'Surabaya', 'Bandung',' '],
    'Kategori': ['Elektronik', 'Elektronik', 'Fashion', 'Elektronik', 'Fashion', 'Fashion','Fashion'],
    'Penjualan': [1200, 800, 300, 1500, 400, 700,1000]
})

print(df)
print('==========================')

df = df.replace(r'^\s*$',np.nan, regex=True)

df['Cabang'] = df['Cabang'].fillna('unknown').astype('string')

ringkasan = df.groupby('Cabang').agg(
    total_omset=('Penjualan', 'sum'),
    rata_rata=('Penjualan', 'mean'),
    transaksi_unik=('Kategori', 'nunique'),
    penjualan_tertinggi=('Penjualan', 'max')
).reset_index()

print(ringkasan)