# Laporan Penelitian: Prediksi Missing Link pada Jaringan Sitasi Ilmiah

Kelompok 1 Graf Sains Data: Alisha Deana Tabina, Dayinta Agustina Zanuel, Nadia Nafista
Pembaruan: 20 Desember 2026
Sumber angka: output `notebooks/UAS_Graf_Kelompok 1.ipynb` (bagian 2–7) dan `notebooks/Analisis_Performa_Model_Revisi.ipynb` (bagian 8)

> **Catatan penting.** Laporan ini memuat dua tingkat hasil. Bagian 8 adalah **hasil eksperimen penuh** (5 seed, maks. 200 epoch, grid tuning) untuk model M4 GraphSAGE, dan menjadi dasar kesimpulan. Angka model di bagian 5–7 berasal dari **eksperimen awal** (`DEMO = True`): satu seed (42), maksimal 5 epoch, `lr = 0.001`, `weight_decay = 0`. Angka ini cukup untuk memastikan alur berjalan, tetapi belum layak dipakai sebagai kesimpulan akhir. Kolom std pada tabel hasil di notebook masih `NaN` karena baru ada satu seed.

## 1. Status pengerjaan

| Tahap | Status | Keterangan |
|---|---|---|
| Scraping data | Selesai | 1.000 paper, 7.335 sitasi internal dari OpenAlex |
| EDA dan cleaning | Selesai | Node terisolasi, outlier, dan busur janggal secara temporal dipertahankan |
| Konstruksi graf dan split busur | Selesai | 80/10/10, train dipecah 70/30 (message/supervision), uji kebocoran lulus |
| Fitur struktur dan SciBERT | Selesai | 4 fitur struktur + embedding 768-d; PCA sebagai eksperimen tambahan |
| Model M1–M4 × GraphSAGE/GCN/GAT + M2 MLP | Selesai (eksperimen awal) | 10 konfigurasi, ditambah 7 konfigurasi varian PCA |
| Evaluasi, analisis kesalahan, ablasi fitur | Selesai (eksperimen awal) | AUC, AP, P/R/Hits@K; ablasi pada M4 |
| Analisis performa M4 GraphSAGE (5 seed, 200 epoch) | Selesai | isolated nodes, in-degree target, KEEP vs DROP, top 20 false positive, judul saja vs judul + abstrak (bagian 8) |
| Eksperimen penuh semua skenario (5 seed, 200 epoch, grid tuning) | Belum | `DEMO = False` di notebook end-to-end |
| Uji sensitivitas busur temporal | Selesai untuk M4 GraphSAGE | bagian 8.4; di notebook utama `RUN_SENSITIVITY` masih `False` |
| Pemeriksaan manual 20 kandidat false positive | Belum | daftar kandidat sudah ada (bagian 8.5), kolom verifikasi masih kosong |
| Laporan akhir | Belum | |

## 2. Data dan EDA

| Karakteristik | Nilai |
|---|---|
| Simpul (paper) | 1.000 |
| Busur (sitasi) | 7.335 |
| Density | 0,7342% |
| Simpul terisolasi | 152 (15,2%) |
| Busur janggal secara temporal (target lebih baru dari source) | 126 (1,72%) |
| Reciprocity | 0,0188 |
| Duplikat ID / duplikat busur / self-loop / ID busur tidak valid | 0 / 0 / 0 / 0 |
| Missing value | `doi` 8, `abstract` 87 |
| Panjang teks judul + abstrak | rata-rata 202 kata, median 175, maks 4.599 |

Distribusi `cited_by_count`, in-degree, dan out-degree sangat condong ke kanan (skewness 8,58; 4,43; 5,01). Outlier IQR: 103, 79, dan 41 paper. Outlier tidak dihapus karena paper populer seperti *Attention Is All You Need* dan BERT memang bagian penting dari jaringan. `cited_by_count` hanya dipakai untuk EDA, tidak masuk ke model.

## 3. Split busur

Hasilnya sama untuk kelima seed:

| Himpunan | Jumlah busur | Fungsi |
|---|---|---|
| Train message | 4.107 | message passing di encoder |
| Train supervision | 1.761 | busur positif untuk menghitung loss |
| Validation | 733 | pemilihan checkpoint (validation AP) |
| Test | 734 | evaluasi akhir |

Uji kebocoran lulus di semua seed: tidak ada busur target di graf pesan fasenya. Setelah split, ada 14–31 simpul tambahan (tergantung seed) yang ikut terisolasi di graf train selain 152 simpul yang sejak awal terisolasi. Di graf pesan, jumlah simpul terisolasi naik ke 194–215.

## 4. Fitur

**Struktur.** `log1p` menurunkan skewness in-degree dari 4,33 ke 0,50 dan out-degree dari 4,71 ke 0,27. PageRank (5,95) dan clustering (1,76) hanya distandardisasi, jadi keduanya masih condong. Korelasi in-degree dengan PageRank 0,64, sedangkan pasangan fitur lain di bawah 0,21.

**Semantik.** Judul dan abstrak dienkode dengan SciBERT yang dibekukan, *masked mean pooling*, lalu normalisasi L2. Hasilnya 1.000 × 768. Ada 87 paper tanpa abstrak (hanya judul), dan 32 teks terpotong di 512 token.

**PCA (tambahan).** Pada 95% explained variance, dimensi turun dari 768 ke 200 (variance 95,03%). Kosinus pada M4 tetap dihitung dari embedding SciBERT asli.

## 5. Hasil eksperimen awal (seed 42)

Metrik pada himpunan test. Hits@10 dihitung dari ranking semua kandidat target yang belum terhubung di train/val.

| Skenario | Model | AUC | AP | Hits@10 |
|---|---|---|---|---|
| Baseline | Popularitas | 0,8221 | 0,8053 | **0,1512** |
| M1 struktur | GraphSAGE | 0,8608 | 0,8571 | 0,0463 |
| | GCN | 0,8769 | 0,8893 | 0,1471 |
| | GAT | 0,8454 | 0,8125 | 0,0490 |
| M2 semantik | MLP | 0,8214 | 0,8079 | 0,0804 |
| M3 gabungan | GraphSAGE | 0,8386 | 0,8300 | 0,0450 |
| | GCN | 0,8608 | 0,8644 | 0,1117 |
| | GAT | 0,8344 | 0,8054 | 0,0490 |
| M4 gabungan + kosinus | GraphSAGE | 0,8618 | 0,8450 | 0,0463 |
| | GCN | **0,8962** | **0,8977** | 0,1322 |
| | GAT | 0,8061 | 0,7852 | 0,0559 |

Varian PCA (AP test): M2 MLP 0,7756; M3 GraphSAGE 0,8415, GCN 0,8834, GAT 0,8262; M4 GraphSAGE 0,8309, GCN 0,8787, GAT 0,8144. PCA menaikkan AP di M3 untuk ketiga arsitektur dan di M4 GAT, tetapi menurunkannya di M4 GraphSAGE, M4 GCN, dan M2.

### Jawaban sementara pertanyaan penelitian

**RQ1: gabungan vs struktur saja vs semantik saja.** Belum terbukti. M3 lebih rendah daripada M1 di ketiga arsitektur (selisih AP: GraphSAGE −0,0271, GCN −0,0250, GAT −0,0072). Terhadap M2, M3 unggul di GCN (0,8644 vs 0,8079) dan GraphSAGE (0,8300), sedangkan GAT kurang lebih sama (0,8054).

**RQ2: kontribusi kosinus SciBERT.** Bergantung arsitektur. Dari M3 ke M4, AP naik +0,0334 di GCN dan +0,0150 di GraphSAGE, tetapi turun −0,0202 di GAT. Ablasi (bagian 7) memberi gambaran serupa: kosinus sedikit membantu GCN dan GraphSAGE, sedangkan di GAT justru merugikan.

**RQ3: GraphSAGE vs GCN vs GAT.** GCN konsisten terbaik di M1, M3, dan M4. GAT terendah di semua skenario.

Satu temuan yang perlu dibahas di laporan akhir: untuk Hits@10, **baseline popularitas (0,1512) masih mengalahkan semua model**, termasuk GCN M1 (0,1471). AUC dan AP model memang lebih tinggi daripada baseline, tetapi untuk ranking kandidat teratas, popularitas target masih sangat kuat. Ini sejalan dengan distribusi derajat yang berekor panjang.

## 6. Contoh prediksi dan analisis kesalahan

Contoh model: M4 GraphSAGE seed 42, dipilih sejak awal dan bukan berdasarkan skor test.

**Ranking untuk satu paper.** Untuk source *Attention Is All You Need* (indeks 1), lima kandidat teratas adalah *Improving Neural Machine Translation Models with…*, *Google's Neural Machine Translation System* (busur test yang benar, peringkat 2), *SQuAD*, *A Call for Clarity in Reporting BLEU Scores*, dan *Aligning Books and Movies*. Kandidat yang bukan busur test tetap masuk akal secara topik. Ini mengingatkan bahwa label negatif berarti "tidak teramati", bukan bukti bahwa sitasinya tidak ada.

**AP berdasarkan derajat target (in-degree di graf train):**

| In-degree target | n | AP |
|---|---|---|
| 0 | 231 | 0,088 |
| 1–5 | 450 | 0,519 |
| 6–20 | 443 | 0,823 |
| > 20 | 344 | 0,937 |

**AP berdasarkan simpul terisolasi:** pasangan yang salah satu ujungnya terisolasi di graf train (n = 249) hanya mencapai AP 0,037, sedangkan pasangan lainnya (n = 1.219) 0,854.

Model hampir tidak bisa memprediksi sitasi ke paper yang belum punya sitasi masuk. Fitur semantik ternyata belum cukup untuk menutup kekurangan informasi struktur pada simpul seperti ini. False positive dengan skor tertinggi didominasi pasangan yang targetnya berderajat tinggi (in-degree > 5), misalnya dengan source *How to Fine-Tune BERT for Text Classification?* dan *GPT-4 Technical Report*.

Skor prediksi masih berkisar sempit di 0,52–0,54. Ini wajar karena model baru dilatih 5 epoch, dan kemungkinan berubah pada eksperimen penuh.

## 7. Ablasi fitur pada M4 (seed 42)

ΔAP = AP model lengkap − AP setelah fitur dihapus. Nilai positif berarti fitur itu membantu.

| Fitur dihapus | GraphSAGE | GCN | GAT |
|---|---|---|---|
| out_degree | **+0,0347** | **+0,0119** | +0,0260 |
| in_degree | +0,0182 | +0,0077 | +0,0121 |
| clustering | +0,0034 | +0,0101 | +0,0202 |
| Semantik encoder | +0,0059 | +0,0012 | +0,0579 |
| Semantik total (encoder + kosinus) | +0,0087 | +0,0030 | −0,0222 |
| Kosinus | +0,0011 | +0,0027 | −0,0401 |
| pagerank | −0,0199 | −0,0023 | **+0,1639** |

- Di GraphSAGE dan GCN, derajat (terutama out-degree) adalah fitur paling penting. Kontribusi semantik kecil, di bawah 0,01 AP.
- PageRank justru merugikan GraphSAGE dan GCN: AP naik setelah PageRank dihapus. Ini mungkin terkait korelasinya dengan in-degree (0,64) dan skewness-nya yang masih tinggi (5,95) setelah standardisasi.
- GAT paling sensitif dan polanya berbeda. Tanpa PageRank, AP turun 0,16. Kosinus dan semantik total malah merugikan. Dengan 5 epoch dan satu seed, ketidakstabilan GAT bisa jadi berasal dari training yang belum konvergen, jadi pola ini perlu dicek ulang di eksperimen penuh.

## 8. Hasil eksperimen penuh: analisis performa M4 GraphSAGE

Sumber: `notebooks/Analisis_Performa_Model_Revisi.ipynb`. Model M4 (struktur + SciBERT judul dan abstrak + cosine di decoder) dengan encoder GraphSAGE dilatih pada 5 seed (42–46), maksimal 200 epoch, early stopping patience 20, dan grid `lr` {0,001; 0,005} × `weight_decay` {0; 0,0005}. Kombinasi terbaik per seed dipilih berdasarkan validation AP. Evaluasi memakai 734 busur positif dan 734 negatif test per seed. Precision, Recall, dan F1 dihitung pada threshold 0,5. Semua angka ditulis sebagai rata-rata ± std antar-seed.

### 8.1 Performa keseluruhan

| Metrik | Nilai |
|---|---|
| ROC-AUC | 0,947 ± 0,008 |
| Average Precision | 0,942 ± 0,012 |
| Precision | 0,886 ± 0,014 |
| Recall | 0,861 ± 0,016 |
| F1-Score | 0,873 ± 0,010 |

Validation AP per seed: 0,956; 0,943; 0,949; 0,957; 0,938. Dibanding eksperimen awal (seed 42, 5 epoch: AP 0,845), training penuh menaikkan AP sekitar 0,10, dan variasi antar-seed kecil.

### 8.2 Isolated nodes

Pasangan disebut *isolated* jika minimal satu ujungnya tidak punya busur sama sekali di graf training. Jumlah simpul seperti ini 166–183 per seed, dan 15,5–17,9% pasangan test melibatkan simpul tersebut.

| Kelompok | Pasangan / seed | Positif / seed | Prevalensi | ROC-AUC | AP | Recall | F1 |
|---|---|---|---|---|---|---|---|
| Non-isolated | 1.227 | 722,6 | 0,589 | 0,934 ± 0,010 | 0,946 ± 0,012 | 0,873 ± 0,020 | 0,881 ± 0,011 |
| Isolated | 241 | 11,4 | 0,047 | 0,851 ± 0,042 | 0,259 ± 0,042 | 0,115 ± 0,105 | 0,164 ± 0,131 |

Rincian menurut ujung yang terisolasi:

| Yang terisolasi | Pasangan / seed | Positif / seed | ROC-AUC | AP | Recall |
|---|---|---|---|---|---|
| Source saja | 106 | 3,6 | 0,958 ± 0,037 | 0,617 ± 0,245 | 0,200 ± 0,217 |
| Target saja | 110 | 5,8 | 0,836 ± 0,103 | 0,261 ± 0,044 | 0,122 ± 0,138 |
| Keduanya | 25 | 2,0 | 0,679 ± 0,088 | 0,183 ± 0,048 | 0,000 |

- **AP kelompok isolated rendah, tetapi sebagian karena prevalensinya.** Hanya 4,7% pasangan isolated yang positif, sehingga AP acak di kelompok ini sekitar 0,047. AP 0,259 berarti sekitar 5,5 kali lebih baik dari acak, dan ROC-AUC 0,851 menunjukkan model masih bisa mengurutkan pasangan dengan cukup baik.
- **Masalah utamanya ada di threshold.** Recall hanya 0,115: skor pasangan isolated jarang melewati 0,5, jadi hampir semua sitasi yang benar terlewat.
- **Target terisolasi lebih sulit daripada source terisolasi.** Jika hanya source yang terisolasi, ROC-AUC masih 0,958, kemungkinan karena in-degree target tetap memberi sinyal. Jika target tidak punya sitasi masuk, ROC-AUC turun ke 0,836, dan jika kedua ujung terisolasi turun ke 0,679 tanpa satu pun positif yang terdeteksi.
- Pada eksperimen awal AP kelompok ini hanya 0,037 (bagian 6). Training penuh memperbaikinya cukup jauh, tetapi kelompok ini tetap titik terlemah model.

### 8.3 In-degree target

Kategori dibuat dari in-degree target di graf training. Batas Low dan Medium adalah kuantil 1/3 dan 2/3 dari in-degree positif: Zero = 0, Low = 1–2 atau 1–3 (tergantung seed), Medium = sampai 8, High > 8.

| Kategori | Pasangan / seed | Positif / seed | Prevalensi | ROC-AUC | AP | Recall | F1 |
|---|---|---|---|---|---|---|---|
| Zero | 240 | 18,4 | 0,076 | 0,863 ± 0,043 | 0,421 ± 0,082 | 0,198 ± 0,084 | 0,282 ± 0,103 |
| Low | 267 | 71,8 | 0,269 | 0,876 ± 0,021 | 0,730 ± 0,053 | 0,527 ± 0,072 | 0,601 ± 0,061 |
| Medium | 273 | 120,6 | 0,444 | 0,904 ± 0,014 | 0,864 ± 0,032 | 0,782 ± 0,042 | 0,791 ± 0,034 |
| High | 688 | 523,2 | 0,760 | 0,931 ± 0,022 | 0,970 ± 0,012 | 0,949 ± 0,016 | 0,938 ± 0,010 |

- Semua metrik naik searah dengan in-degree target. Recall naik dari 0,20 (Zero) ke 0,95 (High).
- Kenaikan AP sebagian besar mengikuti prevalensi: 71% positif test mengarah ke target berkategori High. Kenaikan ROC-AUC (0,863 → 0,931) lebih kecil, jadi kemampuan mengurutkan pasangan juga membaik, tetapi tidak sebesar yang terlihat dari AP.
- Pola ini konsisten dengan temuan Hits@10 di bagian 5, yaitu baseline popularitas yang kuat: model condong memprediksi sitasi ke paper yang sudah banyak dikutip.

### 8.4 Sensitivity analysis: KEEP vs DROP busur janggal

126 busur yang urutan tahunnya janggal (target lebih baru dari source) tersebar acak ke semua split. Per seed: 71–78 di message, 27–33 di supervision, 9–15 di validation, dan 7–13 di test. Skenario KEEP mempertahankan busur ini di graf training, sedangkan DROP menghapusnya lalu menghitung ulang fitur struktur. Agar adil, busur janggal dikeluarkan dari validation dan test di kedua skenario, sehingga keduanya dinilai pada pasangan yang sama (1.458 pasangan, 723,8 positif per seed).

| Skenario | ROC-AUC | AP | Precision | Recall | F1 |
|---|---|---|---|---|---|
| KEEP | 0,949 ± 0,006 | 0,943 ± 0,011 | 0,881 ± 0,016 | 0,879 ± 0,017 | 0,880 ± 0,005 |
| DROP | 0,948 ± 0,005 | 0,940 ± 0,009 | 0,875 ± 0,012 | 0,889 ± 0,023 | 0,882 ± 0,007 |

| Metrik | Selisih DROP − KEEP | Seed DROP lebih tinggi | Std KEEP antar-seed |
|---|---|---|---|
| ROC-AUC | −0,0009 ± 0,0015 | 1/5 | 0,0059 |
| AP | −0,0022 ± 0,0033 | 1/5 | 0,0111 |
| F1 | +0,0016 ± 0,0055 | 4/5 | 0,0051 |

Semua selisih lebih kecil dari variasi antar-seed. Menghapus 126 busur janggal tidak mengubah performa secara berarti, jadi keputusan mempertahankannya saat cleaning tidak merugikan model. Kalaupun ada arah, KEEP sedikit lebih baik di ROC-AUC dan AP (4 dari 5 seed).

### 8.5 Top 20 false positive (seed 42)

Pada seed 42 ada 90 pasangan negatif dengan skor ≥ 0,5. Dua puluh skor tertinggi berada di rentang 0,83–0,95.

- **18 dari 20 konsisten secara temporal** (source tidak lebih tua dari target), jadi secara waktu sitasinya mungkin terjadi.
- **Kemiripan semantik tinggi.** Median cosine SciBERT 0,90 (rentang 0,80–0,95). Hanya 8 dari 20 yang satu subfield, sehingga model juga menghubungkan paper lintas subfield yang teksnya mirip.
- **Banyak yang masuk akal secara topik**, misalnya *Large Language Models: A Survey* → *SuperGLUE* (skor 0,943), *Chain-of-Thought Prompting* → *SpanBERT* (0,863), dan *Diffusion Models in Vision: A Survey* → *DreamBooth* (0,836). Paper survei dan model besar biasanya mengutip benchmark dan model populer, jadi sebagian dari ini kemungkinan sitasi yang tidak tercatat di data OpenAlex.
- **Ada juga yang tidak masuk akal**, misalnya *Standards of Care for the Health of Transgender and Gender Diverse People* → *Global burden of Parkinson's disease* (skor tertinggi, 0,953, beda subfield) dan *YOLOv12* → *Ethical and social risks of harm from Language Models* (0,884). Pola ini menunjukkan model bisa terdorong oleh kemiripan gaya teks (misalnya sama-sama teks medis) dan popularitas target, bukan hubungan isi.

Kolom `hasil_verifikasi`, `bukti_referensi`, dan `catatan_manual` di notebook masih kosong. Pemeriksaan daftar referensi lewat DOI perlu dilakukan sebelum menyimpulkan berapa yang sebenarnya sitasi nyata.

### 8.6 Judul saja vs judul + abstrak

M4 GraphSAGE dilatih ulang dengan embedding SciBERT dari judul saja (`EDA/processed/emb_scibert_judul_l2.npy`). Split, pasangan evaluasi, seed, grid, dan seleksi model sama dengan model utama. Δ = (judul + abstrak) − (judul saja).

| Kelompok | Metrik | Judul + abstrak | Judul saja | Δ | Seed Δ > 0 |
|---|---|---|---|---|---|
| Keseluruhan | ROC-AUC | 0,947 ± 0,008 | 0,943 ± 0,004 | +0,0045 ± 0,0071 | 3/5 |
| | AP | 0,942 ± 0,012 | 0,937 ± 0,006 | +0,0048 ± 0,0065 | 3/5 |
| | F1 | 0,873 ± 0,010 | 0,870 ± 0,013 | +0,0039 ± 0,0123 | 3/5 |
| Non-isolated | ROC-AUC | 0,934 ± 0,010 | 0,927 ± 0,004 | +0,0065 ± 0,0078 | 4/5 |
| | AP | 0,946 ± 0,012 | 0,941 ± 0,007 | +0,0050 ± 0,0057 | 5/5 |
| Isolated | ROC-AUC | 0,851 ± 0,042 | 0,832 ± 0,100 | +0,0189 ± 0,1005 | 2/5 |
| | AP | 0,259 ± 0,042 | 0,278 ± 0,144 | −0,0194 ± 0,1091 | 2/5 |
| | Recall | 0,115 ± 0,105 | 0,068 ± 0,124 | +0,0465 ± 0,0453 | 3/5 |

- **Secara keseluruhan, abstrak hanya menambah sedikit.** Selisih AP +0,005 lebih kecil dari std antar-seed, dan hanya 3 dari 5 seed yang searah.
- **Di kelompok non-isolated, arahnya konsisten** (AP lebih tinggi di 5 dari 5 seed), tetapi besarnya tetap kecil.
- **Di kelompok isolated, hasilnya tidak stabil.** ROC-AUC dan recall sedikit lebih baik dengan abstrak, AP justru sedikit lebih rendah, dan std-nya sangat besar karena positifnya hanya sekitar 11 per seed. Belum ada bukti bahwa abstrak membantu simpul tanpa informasi struktur.
- Kesimpulan: setelah struktur graf dipakai, judul saja hampir setara dengan judul + abstrak. Ini sejalan dengan ablasi di bagian 7 yang menunjukkan kontribusi semantik pada GraphSAGE kecil. Selisih sekecil ini belum cukup untuk menyatakan abstrak wajib dipakai.

### 8.7 Ringkasan temuan

1. M4 GraphSAGE pada eksperimen penuh mencapai ROC-AUC 0,947 dan AP 0,942 dengan variasi antar-seed kecil.
2. Kelemahan utama model ada pada simpul tanpa busur di graf training, terutama target tanpa sitasi masuk. Model masih bisa mengurutkan pasangan ini (ROC-AUC 0,85), tetapi hampir tidak pernah melewati threshold 0,5.
3. Performa naik seiring popularitas target, sehingga model punya bias ke paper yang sudah banyak dikutip.
4. Mempertahankan 126 busur janggal secara temporal tidak memengaruhi performa.
5. Sebagian false positive teratas masuk akal secara topik dan bisa jadi sitasi yang tidak tercatat, tetapi ada juga yang jelas salah karena kemiripan teks lintas bidang. Verifikasi manual masih perlu dilakukan.
6. Menambahkan abstrak ke judul hanya memberi kenaikan kecil yang tidak konsisten pada model yang sudah memakai struktur graf.

## 9. Catatan teknis notebook

- **Urutan eksekusi sel tidak berurutan.** Sel bagian 13 (`execution_count` 24) dijalankan sebelum sel eksperimen terakhir (27), sehingga tabel pivot di sana sedikit berbeda dari tabel hasil utama (misalnya M2 MLP 0,8076 vs 0,8079, M4 GAT 0,7838 vs 0,7852). Angka di laporan ini memakai tabel hasil utama (bagian 10 dan sel perbandingan M1–M4). Sebelum hasil final diambil, jalankan **Restart Kernel & Run All**.
- Sel terakhir notebook masih kosong.
- Ada peringatan deprecation dari pandas (`DataFrameGroupBy.apply`) di analisis kesalahan. Tidak memengaruhi hasil.
- `notebooks/Analisis_Performa_Model_Revisi.ipynb` disimpan tanpa output. Angka di bagian 8 diambil dari hasil Run All notebook tersebut (memakai cache checkpoint di `notebooks/checkpoints/`).
- **Sel ablasi fitur error saat Restart & Run All.** Sel yang menghitung `delta_AP` per seed (setelah heatmap bagian "pengaruh masing-masing fitur") memakai `baseline` yang hanya diindeks dengan `seed`, padahal tiap seed punya 3 arsitektur. Hasilnya `InvalidIndexError`. Baseline perlu dicocokkan per `seed` dan `model`, seperti di sel `df_ablation` sebelumnya.

## 10. Rencana selanjutnya

- [ ] Ubah `DEMO = False`, lalu Restart & Run All: 5 seed, maks 200 epoch, grid `lr` × `weight_decay`.
- [ ] Laporkan rata-rata ± std per konfigurasi, dan uji apakah selisih antarskenario signifikan (misalnya uji berpasangan per seed).
- [x] Uji pengaruh 126 busur janggal secara temporal (selesai untuk M4 GraphSAGE, bagian 8.4).
- [ ] Ulangi ablasi di eksperimen penuh, terutama untuk memastikan pola PageRank dan GAT.
- [ ] Periksa manual 20 kandidat false positive teratas (bagian 8.5): apakah sitasinya memang ada di luar data OpenAlex?
- [ ] Bahas di laporan akhir mengapa baseline popularitas unggul di Hits@10, bias model ke target populer (bagian 8.3), dan lemahnya model pada simpul tanpa sitasi masuk (bagian 8.2).
- [ ] Tulis laporan akhir.
