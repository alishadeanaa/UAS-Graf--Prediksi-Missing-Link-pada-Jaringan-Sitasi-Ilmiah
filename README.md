# Graph Citation Link Prediction

> **Status: progress sementara (per 8 Desember 2026).** Dokumen ini akan diperbarui seiring berjalannya proyek.

Proyek UAS Graf Sains Data: memprediksi hubungan sitasi (*link prediction*) pada jaringan sitasi paper ilmiah bertopik *Natural Language Processing*. Simpul = paper, sisi berarah = `source` mengutip `target`.

## Ringkasan Progress

| Tahap | Status | Keterangan |
|---|---|---|
| 1. Scraping data | ✅ Selesai | 1.000 paper + 7.335 sitasi internal dari OpenAlex |
| 2. EDA & validasi dataset | ✅ Selesai | Notebook + rekap hasil di `EDA/result/` |
| 3. Preprocessing & split data (temporal, negative sampling) | ⏳ Belum | — |
| 4. Pemodelan link prediction | ⏳ Belum | — |
| 5. Evaluasi & laporan | ⏳ Belum | — |

## Struktur Repositori

```
.
├── code scraping/
│   ├── scrape_citation_data.py   # scraper utama OpenAlex (paper + edges), bisa di-resume
│   └── scrapping ieee.ipynb      # eksperimen awal scraping (Colab)
├── data/
│   ├── papers.csv                # 1.000 paper (dataset final)
│   └── edges.csv                 # 7.335 relasi sitasi
└── EDA/
    ├── EDA_datasetGSD.ipynb      # analisis awal dataset
    └── result/                   # output EDA (CSV rekap)
```

## 1. Scraping Data

Script `code scraping/scrape_citation_data.py` mengambil data dari [OpenAlex API](https://openalex.org) dengan pengaturan:

- Query: `"natural language processing"`, target 1.000 paper
- Filter: tahun 2015–2026, `has_references:true`
- Urutan: `cited_by_count` menurun (paper paling banyak dikutip)
- Edge hanya disimpan bila **source dan target sama-sama ada** di dataset
- Progres disimpan di `state.json`, sehingga bisa dilanjutkan saat kuota API habis (HTTP 429/401)

```bash
pip install requests pandas
python "code scraping/scrape_citation_data.py" --query "natural language processing" --n-papers 1000
# opsional: --api-key KEY  (atau env OPENALEX_API_KEY), --year-from, --year-to, --reset
```

**Kolom `papers.csv`:** `id, doi, title, year, cited_by_count, topic, subfield, abstract`
**Kolom `edges.csv`:** `source, target`

Catatan: notebook `scrapping ieee.ipynb` berisi percobaan awal dengan `paper_scraper.py` (multi-sumber: OpenAlex, Crossref, arXiv, S2). File `paper_scraper.py` belum ada di repo ini dan hasilnya tidak dipakai sebagai dataset final.

## 2. Hasil EDA

Notebook: `EDA/EDA_datasetGSD.ipynb` (pandas, numpy, networkx, matplotlib). Notebook membaca `papers.csv` dan `edges.csv` dari folder yang sama dengan notebook, jadi salin dulu file dari `data/` atau sesuaikan path-nya.

### Karakteristik dataset

| Karakteristik | Nilai |
|---|---|
| Jumlah publikasi | 1.000 |
| Jumlah hubungan sitasi | 7.335 |
| Rentang tahun | 2015–2026 |
| Graph density | 0,7342% |
| Graph sparsity | 99,2658% |
| Imbalance ratio (edge : non-edge) | 1 : 135,20 |
| Duplikasi ID / edge / self-loop / edge tidak valid | 0 / 0 / 0 / 0 |
| Isolated nodes | 152 (15,2%) |
| Ketidaksesuaian tahun sitasi (target lebih baru dari source) | 126 (1,72%) |
| Missing value | `doi` 8 baris (0,8%); kolom lain lengkap |

### Distribusi & outlier (metode IQR, outlier tidak dihapus)

| Atribut | Mean | Median | Max | Skewness | Outlier |
|---|---|---|---|---|---|
| `cited_by_count` | 6.602,8 | 4.022 | 165.142 | 8,58 | 103 (10,3%) |
| `in_degree` | 7,34 | 3 | 131 | 4,43 | 79 (7,9%) |
| `out_degree` | 7,34 | 3 | 168 | 5,01 | 41 (4,1%) |

Ketiga atribut **right-skewed**: segelintir paper (mis. *Attention Is All You Need*, BERT) menerima sitasi jauh lebih banyak daripada yang lain.

### Temuan penting untuk tahap berikutnya

- **Graf sangat sparse dan imbalanced (1:135).** Perlu strategi *negative sampling* yang jelas saat membuat data latih/uji.
- **15,2% node terisolasi.** Node ini tidak punya informasi struktural, sehingga fitur teks (judul/abstrak) bisa membantu.
- **126 edge melanggar urutan waktu.** Perlu diputuskan: dibuang, atau dipertahankan (bisa karena preprint/versi paper), sebelum split temporal.
- Distribusi derajat yang berekor panjang perlu diperhitungkan saat memilih fitur heuristik (Common Neighbors, Adamic-Adar, Preferential Attachment).

## Rencana Selanjutnya

- [ ] Tentukan penanganan edge yang tidak konsisten secara temporal
- [ ] Split train/val/test (temporal atau acak) + negative sampling
- [ ] Baseline heuristik: Common Neighbors, Jaccard, Adamic-Adar, Preferential Attachment
- [ ] Model embedding / GNN (mis. Node2Vec, GCN/GraphSAGE), opsional dengan fitur teks abstrak
- [ ] Evaluasi: AUC-ROC, Average Precision, Hits@K
- [ ] Tulis laporan akhir
