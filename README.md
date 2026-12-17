# Prediksi Missing Link pada Jaringan Sitasi Ilmiah

Proyek UAS mata kuliah Graf Sains Data (S1 Sains Data, FMIPA Universitas Negeri Surabaya, kelas 2023-B), Kelompok 1 "Graph Sada".

| Peran | Nama | NIM |
|---|---|---|
| Ketua | Alisha Deana Tabina | 23031554244 |
| Anggota | Dayinta Agustina Zanuel | 23031554042 |
| Anggota | Nadia Nafista | 23031554095 |

Proyek ini memprediksi hubungan sitasi yang tidak teramati (*missing link prediction*) pada graf berarah homogen. Simpulnya paper, dan busur `u → v` berarti paper `u` mengutip paper `v`. Model menggabungkan fitur struktur graf dengan representasi semantik judul dan abstrak dari SciBERT, lalu membandingkan tiga encoder GNN: GraphSAGE, GCN, dan GAT.

Hasil sementara dan analisisnya ada di **[LAPORAN_PERKEMBANGAN.md](LAPORAN_PERKEMBANGAN.md)**.

## Pertanyaan penelitian

1. Apakah gabungan fitur struktur dan semantik lebih baik daripada fitur struktur saja, atau semantik saja tanpa GNN?
2. Apakah kemiripan kosinus SciBERT sebagai fitur pasangan menambah kinerja?
3. Dengan penanganan arah busur yang sama, bagaimana kinerja GraphSAGE, GCN, dan GAT dibandingkan satu sama lain?

## Struktur repositori

```
.
├── README.md                      # dokumen ini
├── LAPORAN_PERKEMBANGAN.md        # laporan perkembangan + hasil notebook final
├── data/
│   ├── papers.csv                 # 1.000 paper (dataset final)
│   └── edges.csv                  # 7.335 relasi sitasi
├── notebooks/
│   └── UAS_Graf_End_to_End.ipynb  # NOTEBOOK FINAL: data → EDA → split → fitur → model → evaluasi
├── scraping/
│   ├── scrape_citation_data.py    # scraper OpenAlex (bisa di-resume)
│   └── scrapping_ieee.ipynb       # percobaan awal scraping, tidak dipakai untuk dataset final
├── EDA/
│   ├── EDA_datasetGSD.ipynb       # analisis awal dataset
│   ├── EDA_dan_Prapemrosesan_Graf_Sitasi.ipynb
│   ├── processed/                 # keluaran notebook prapemrosesan (embedding, split per seed, dsb.)
│   └── result/                    # rekap EDA awal (CSV)
├── draft_pipeline/                # versi lama pipeline yang dipecah dua notebook (arsip)
│   ├── 01_EDA_Preprocessing.ipynb
│   ├── 02_Modeling_Evaluation.ipynb
│   └── processed/
└── docs/
    └── Proposal_Kel1_UAS_GSD.pdf  # proposal proyek
```

Notebook acuan adalah `notebooks/UAS_Graf_End_to_End.ipynb`. Folder `EDA/` dan `draft_pipeline/` disimpan sebagai jejak pengerjaan. Isinya tidak dipakai oleh notebook final.

## Dataset

Data diambil dari [OpenAlex API](https://openalex.org) dengan query `"natural language processing"`, tahun 2015–2026, filter `has_references:true`, diurutkan dari `cited_by_count` tertinggi. Busur hanya disimpan jika paper pengutip dan paper yang dikutip sama-sama ada di dataset.

- `papers.csv`: `id, doi, title, year, cited_by_count, topic, subfield, abstract`
- `edges.csv`: `source, target`

Untuk mengambil ulang data:

```bash
pip install requests pandas
python scraping/scrape_citation_data.py --query "natural language processing" --n-papers 1000 --outdir data
# opsional: --api-key KEY (atau env OPENALEX_API_KEY), --year-from, --year-to, --reset
```

## Menjalankan notebook final

Dependensi utama: `torch`, `torch-geometric`, `transformers`, `scikit-learn`, `networkx`, `pandas`, `numpy`, `matplotlib`, `seaborn`.

```bash
pip install torch torch-geometric transformers scikit-learn networkx pandas numpy matplotlib seaborn
jupyter notebook notebooks/UAS_Graf_End_to_End.ipynb
```

Notebook mencari `papers.csv` dan `edges.csv` di `data/`, folder kerja, lalu `../data/`. Kalau tidak ketemu, file diunduh dari repositori GitHub kelompok. Model SciBERT (`allenai/scibert_scivocab_uncased`) diunduh otomatis saat pertama dijalankan. Notebook ini juga bisa dijalankan di Google Colab.

Tiga flag di sel pertama mengatur jalannya eksperimen:

| Flag | Nilai saat ini | Arti |
|---|---|---|
| `DEMO` | `True` | 1 seed, 5 epoch, 1 kombinasi hyperparameter. Untuk uji alur, **bukan hasil final** |
| `RUN_PCA` | `True` | jalankan eksperimen tambahan dengan embedding SciBERT yang direduksi PCA |
| `RUN_SENSITIVITY` | `False` | ulang eksperimen tanpa 126 busur yang urutan tahunnya janggal |

Dengan `DEMO = False`, notebook menjalankan 5 seed (42–46), maksimal 200 epoch, dan grid `lr ∈ {0.001, 0.005}` × `weight_decay ∈ {0, 0.0005}`. Semua hasil disimpan di memori dan ditampilkan di notebook, tidak diekspor ke file.

## Ringkasan metode

| Skenario | Input simpul | Encoder | Decoder |
|---|---|---|---|
| M1 | 4 fitur struktur | GraphSAGE / GCN / GAT | MLP atas `[z_u, z_v]` |
| M2 | embedding SciBERT 768-d | MLP (tanpa GNN) | MLP atas `[z_u, z_v]` |
| M3 | struktur + SciBERT (772-d) | GraphSAGE / GCN / GAT | MLP atas `[z_u, z_v]` |
| M4 | struktur + SciBERT (772-d) | GraphSAGE / GCN / GAT | MLP atas `[z_u, z_v, cos(s_u, s_v)]` |

- Fitur struktur: in-degree, out-degree (keduanya `log1p`), PageRank, clustering, lalu distandardisasi. Fitur dihitung ulang per fase dari graf yang boleh dilihat model.
- Split busur 80/10/10 (train/val/test). Busur train dibagi lagi 70/30 menjadi *message edges* (untuk message passing) dan *supervision edges* (untuk loss). Notebook memeriksa bahwa tidak ada busur target yang bocor ke graf pesan.
- Encoder berarah: setiap layer menjumlahkan transformasi diri, agregasi tetangga masuk, dan agregasi tetangga keluar. Proyeksi 128 → layer 128 → embedding 64.
- Training: Adam, `BCEWithLogitsLoss`, sampel negatif 1:1 yang diambil ulang tiap epoch, early stopping berdasarkan validation AP (patience 20).
- Evaluasi: AUC-ROC, Average Precision, serta Precision/Recall/Hits@{10, 20, 50} dari ranking semua kandidat target. Baseline pembanding: popularitas (in-degree target di graf train).
