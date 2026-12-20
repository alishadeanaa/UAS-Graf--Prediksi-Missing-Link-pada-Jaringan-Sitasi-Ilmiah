# Konfigurasi Model M1 dan M4

Sumber: kelas `Directional` dan `Model` di `notebooks/UAS_Graf_Kelompok 1.ipynb` (bagian 8), serta `notebooks/Analisis_Performa_Model_Revisi.ipynb` untuk eksperimen penuh M4 GraphSAGE. Jumlah parameter dihitung langsung dari kelas model tersebut.

M1 dan M4 memakai rangka model yang sama. Perbedaannya hanya pada dimensi input simpul dan satu fitur pasangan (cosine similarity) di decoder M4.

## 1. Input

| | M1 | M4 |
|---|---|---|
| Fitur simpul | 4 fitur struktur | Embedding SciBERT 768-d + 4 fitur struktur = **772-d** |
| Fitur struktur | in-degree, out-degree, PageRank, clustering | sama dengan M1 |
| Prapemrosesan struktur | `log(1+x)` untuk in-degree dan out-degree, lalu `StandardScaler` untuk keempat fitur | sama dengan M1 |
| Prapemrosesan teks | – | SciBERT (`allenai/scibert_scivocab_uncased`) beku, judul + abstrak digabung, maks. 512 token, *masked mean pooling*, normalisasi L2 |
| Fitur pasangan di decoder | – | `cos(s_u, s_v)` dari embedding SciBERT |

Fitur struktur dihitung ulang per fase dari graf yang boleh dilihat model: graf pesan untuk training, graf latih penuh untuk evaluasi.

## 2. Arsitektur

```
Input x  (M1: 4-d, M4: 772-d)
  → Proyeksi : Linear(d_in → 128) → BatchNorm1d(128) → ReLU → Dropout(0,2)
  → Layer 1  : Directional(128 → 128) → ReLU → Dropout(0,2)
  → Layer 2  : Directional(128 → 64)                      = embedding simpul z (64-d)

Decoder untuk pasangan (u, v):
  M1 : [z_u, z_v]                  (128-d)
  M4 : [z_u, z_v, cos(s_u, s_v)]   (129-d)
  → Linear(→ 64) → ReLU → Dropout(0,2) → Linear(64 → 1)  = logit
```

### Layer Directional

Supaya arah sitasi tetap terbaca, satu layer menjumlahkan tiga bagian:

```
h' = W_self · h  +  Conv_masuk(h, E)  +  Conv_keluar(h, Eᵀ)
```

- `W_self`: transformasi linear simpul itu sendiri.
- `Conv_masuk`: agregasi dari paper yang **mengutip** simpul ini.
- `Conv_keluar`: agregasi dari paper yang **dikutip** simpul ini (memakai busur yang dibalik).

| Encoder | Konvolusi (tanpa bias) |
|---|---|
| GraphSAGE | `SAGEConv`, agregasi mean, `root_weight=False` (bagian diri sudah diwakili `W_self`) |
| GCN | `GCNConv`, `add_self_loops=False` |
| GAT | `GATConv`, `add_self_loops=False`; layer 1: 4 head × 32 (digabung = 128), layer 2: 1 head × 64 |

## 3. Jumlah parameter

| Bagian | M1 GraphSAGE / GCN | M1 GAT | M4 GraphSAGE / GCN | M4 GAT |
|---|---:|---:|---:|---:|
| Proyeksi | 896 | 896 | 99.200 | 99.200 |
| Layer 1 | 49.280 | 49.792 | 49.280 | 49.792 |
| Layer 2 | 24.640 | 24.896 | 24.640 | 24.896 |
| Decoder | 8.321 | 8.321 | 8.385 | 8.385 |
| **Total** | **83.137** | **83.905** | **181.505** | **182.273** |

Tambahan sekitar 98 ribu parameter pada M4 hampir seluruhnya berasal dari proyeksi 772 → 128. Decoder M4 hanya bertambah 64 bobot untuk fitur cosine.

## 4. Training

| Parameter | Eksperimen awal (`DEMO = True`) | Eksperimen penuh |
|---|---|---|
| Seed | 42 | 42, 43, 44, 45, 46 |
| Epoch maksimum | 5 | 200 |
| Learning rate | 0,001 | grid {0,001; 0,005} |
| Weight decay | 0 | grid {0; 0,0005} |
| Pemilihan hyperparameter | – | validation AP tertinggi per seed |

Pengaturan yang sama di kedua eksperimen:

| Komponen | Nilai |
|---|---|
| Optimizer | Adam |
| Loss | `BCEWithLogitsLoss` (sigmoid hanya saat inferensi) |
| Early stopping | patience 20, berdasarkan validation AP; bobot terbaik dipakai |
| Sampel negatif | 1:1, diambil ulang setiap epoch; negatif validasi dan uji tetap |
| Split busur | 80/10/10 (latih/validasi/uji); busur latih dibagi 70/30 menjadi pesan/supervisi |
| Message passing | training: busur pesan; evaluasi: seluruh busur latih |
| Batch | full-batch (seluruh graf 1.000 simpul) |

## 5. Hyperparameter terpilih

**M4 GraphSAGE, eksperimen penuh** (`Analisis_Performa_Model_Revisi.ipynb`):

| Seed | 42 | 43 | 44 | 45 | 46 |
|---|---|---|---|---|---|
| Learning rate | 0,005 | 0,005 | 0,005 | 0,005 | 0,001 |
| Weight decay | 0,0005 | 0 | 0 | 0,0005 | 0 |
| Validation AP | 0,9557 | 0,9425 | 0,9490 | 0,9566 | 0,9378 |

Hasil uji: ROC-AUC 0,947 ± 0,008, AP 0,942 ± 0,012.

**M1 dan M4 dengan encoder lain** baru dijalankan pada eksperimen awal (seed 42, 5 epoch, lr 0,001, wd 0). Eksperimen penuhnya belum dijalankan (`DEMO = False` di notebook utama).
