# Prediksi Missing Link pada Jaringan Sitasi Ilmiah dengan Graph Neural Network dan SciBERT

Kelompok 1 Graf Sains Data: Alisha Deana Tabina, Dayinta Agustina Zanuel, Nadia Nafista
S1 Sains Data, FMIPA Universitas Negeri Surabaya, 20 Desember 2026

## Abstrak

Penelitian ini memprediksi sitasi yang hilang (*missing link*) pada graf sitasi berarah berisi 1.000 paper dan 7.335 sitasi dari OpenAlex. Kami membandingkan empat skenario fitur: struktur graf saja, semantik SciBERT saja, gabungan keduanya, dan gabungan ditambah kemiripan kosinus SciBERT di decoder. Ketiga skenario berbasis graf diuji dengan encoder GraphSAGE, GCN, dan GAT yang memperhitungkan arah sitasi. Model terbaik yang dievaluasi penuh, M4 GraphSAGE (5 seed), mencapai ROC-AUC 0,947 ± 0,008 dan AP 0,942 ± 0,012. Analisis lanjutan menunjukkan model lemah pada paper yang belum punya sitasi di graf training dan cenderung memprediksi sitasi ke paper populer. Kontribusi teks relatif kecil setelah struktur graf dipakai: memakai judul saja hampir setara dengan judul + abstrak.

## 1. Pendahuluan

Dataset sitasi hampir selalu tidak lengkap: sebagian sitasi tidak tercatat oleh basis data bibliografi. Prediksi *missing link* berusaha menemukan pasangan paper yang seharusnya terhubung, dengan memanfaatkan pola struktur graf dan isi teks paper.

Pertanyaan penelitian:

1. **RQ1.** Apakah gabungan fitur struktur dan semantik lebih baik daripada fitur struktur saja, atau semantik saja tanpa GNN?
2. **RQ2.** Apakah kemiripan kosinus SciBERT sebagai fitur pasangan menambah kinerja?
3. **RQ3.** Dengan penanganan arah busur yang sama, bagaimana kinerja GraphSAGE, GCN, dan GAT dibandingkan satu sama lain?

## 2. Data

Data dikumpulkan dari OpenAlex dan hanya memuat sitasi antar-paper di dalam himpunan 1.000 paper.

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

Distribusi `cited_by_count`, in-degree, dan out-degree sangat condong ke kanan (skewness 8,58; 4,43; 5,01), dengan outlier IQR sebanyak 103, 79, dan 41 paper. Outlier, simpul terisolasi, dan busur janggal secara temporal tidak dihapus, karena paper populer seperti *Attention Is All You Need* dan BERT memang bagian penting dari jaringan. Pengaruh busur janggal diuji terpisah (bagian 4.3.4). `cited_by_count` hanya dipakai untuk EDA dan tidak masuk ke model.

## 3. Metodologi

### 3.1 Pembagian data

Pembagian dilakukan pada busur, dengan seluruh 1.000 paper tetap ada di graf (transduktif). Busur diacak per seed lalu dibagi 80/10/10. Busur train dibagi lagi 70/30 menjadi busur pesan (untuk *message passing*) dan busur supervisi (untuk menghitung loss), agar model tidak melihat busur yang sedang diprediksinya.

| Himpunan | Jumlah busur | Fungsi |
|---|---|---|
| Train message | 4.107 | message passing di encoder |
| Train supervision | 1.761 | busur positif untuk loss |
| Validation | 733 | early stopping dan pemilihan hyperparameter |
| Test | 734 | evaluasi akhir |

Sampel negatif diambil 1:1. Negatif training diambil ulang setiap epoch, sedangkan negatif validation dan test tetap sehingga semua model pada seed yang sama dinilai dengan pasangan yang sama. Uji kebocoran lulus di semua seed. Setelah split, jumlah simpul terisolasi di graf train naik dari 152 menjadi 166–183, tergantung seed.

### 3.2 Fitur

**Struktur.** In-degree, out-degree, PageRank, dan clustering coefficient, dihitung ulang per fase hanya dari graf yang boleh dilihat model. Transformasi `log(1+x)` menurunkan skewness in-degree dari 4,33 ke 0,50 dan out-degree dari 4,71 ke 0,27, lalu keempat fitur distandardisasi. Korelasi in-degree dengan PageRank 0,64, sedangkan pasangan fitur lain di bawah 0,21.

**Semantik.** Judul dan abstrak dienkode dengan SciBERT (`allenai/scibert_scivocab_uncased`) yang dibekukan, *masked mean pooling*, lalu normalisasi L2, menghasilkan vektor 768-d per paper. Ada 87 paper tanpa abstrak (hanya judul) dan 32 teks terpotong di 512 token. Sebagai eksperimen tambahan, PCA 95% explained variance menurunkan dimensi ke 200.

### 3.3 Skenario model

| Skenario | Input simpul | Encoder | Decoder |
|---|---|---|---|
| Baseline | – | – | popularitas (in-degree target di graf train) |
| M1 | 4 fitur struktur | GraphSAGE / GCN / GAT | MLP atas `[z_u, z_v]` |
| M2 | SciBERT 768-d | MLP (tanpa GNN) | MLP atas `[z_u, z_v]` |
| M3 | struktur + SciBERT (772-d) | GraphSAGE / GCN / GAT | MLP atas `[z_u, z_v]` |
| M4 | struktur + SciBERT (772-d) | GraphSAGE / GCN / GAT | MLP atas `[z_u, z_v, cos(s_u, s_v)]` |

Encoder memperhitungkan arah sitasi: setiap layer menjumlahkan transformasi diri, agregasi dari paper yang mengutip, dan agregasi dari paper yang dikutip. Susunannya proyeksi 128 → layer 128 → embedding 64. Rincian arsitektur dan jumlah parameter ada di `KONFIGURASI_MODEL.md`.

### 3.4 Training dan evaluasi

Model dilatih dengan Adam dan `BCEWithLogitsLoss`, dengan early stopping berdasarkan validation AP (patience 20). Evaluasi memakai ROC-AUC dan Average Precision (AP) pada pasangan test 1:1, Precision/Recall/F1 pada threshold 0,5, serta Hits@K dari ranking semua kandidat target.

Eksperimen dilakukan dalam dua tingkat:

| | Eksperimen awal | Eksperimen penuh |
|---|---|---|
| Model | semua skenario | M4 GraphSAGE |
| Seed | 42 | 42–46 |
| Epoch maksimum | 5 | 200 |
| Hyperparameter | lr 0,001, weight decay 0 | grid lr {0,001; 0,005} × weight decay {0; 0,0005} |

Eksperimen awal dipakai untuk melihat arah perbandingan antar-skenario. Kesimpulan kuantitatif utama diambil dari eksperimen penuh.

## 4. Hasil

### 4.1 Perbandingan skenario (eksperimen awal, seed 42)

| Skenario | Model | ROC-AUC | AP | Hits@10 |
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

### 4.2 Ablasi fitur pada M4 (eksperimen awal, seed 42)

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

Di GraphSAGE dan GCN, derajat (terutama out-degree) adalah fitur paling penting, sedangkan kontribusi semantik di bawah 0,01 AP. PageRank justru merugikan GraphSAGE dan GCN, kemungkinan karena korelasinya dengan in-degree (0,64) dan skewness-nya yang masih tinggi (5,95). GAT menunjukkan pola berbeda dan paling sensitif: tanpa PageRank, AP turun 0,16.

### 4.3 Analisis performa M4 GraphSAGE (eksperimen penuh, 5 seed)

#### 4.3.1 Performa keseluruhan

| Metrik | Nilai |
|---|---|
| ROC-AUC | 0,947 ± 0,008 |
| Average Precision | 0,942 ± 0,012 |
| Precision | 0,886 ± 0,014 |
| Recall | 0,861 ± 0,016 |
| F1-Score | 0,873 ± 0,010 |

Validation AP per seed: 0,956; 0,943; 0,949; 0,957; 0,938. Dibanding eksperimen awal (AP 0,845), training penuh menaikkan AP sekitar 0,10 dengan variasi antar-seed yang kecil.

#### 4.3.2 Simpul terisolasi

Pasangan disebut *isolated* jika minimal satu ujungnya tidak punya busur di graf training. Kelompok ini mencakup 15,5–17,9% pasangan test.

| Kelompok | Pasangan / seed | Positif / seed | Prevalensi | ROC-AUC | AP | Recall | F1 |
|---|---|---|---|---|---|---|---|
| Non-isolated | 1.227 | 722,6 | 0,589 | 0,934 ± 0,010 | 0,946 ± 0,012 | 0,873 ± 0,020 | 0,881 ± 0,011 |
| Isolated | 241 | 11,4 | 0,047 | 0,851 ± 0,042 | 0,259 ± 0,042 | 0,115 ± 0,105 | 0,164 ± 0,131 |

| Yang terisolasi | Pasangan / seed | Positif / seed | ROC-AUC | AP | Recall |
|---|---|---|---|---|---|
| Source saja | 106 | 3,6 | 0,958 ± 0,037 | 0,617 ± 0,245 | 0,200 ± 0,217 |
| Target saja | 110 | 5,8 | 0,836 ± 0,103 | 0,261 ± 0,044 | 0,122 ± 0,138 |
| Keduanya | 25 | 2,0 | 0,679 ± 0,088 | 0,183 ± 0,048 | 0,000 |

AP kelompok isolated rendah, tetapi sebagian karena hanya 4,7% pasangannya yang positif. AP acak di kelompok ini sekitar 0,047, sehingga AP 0,259 tetap sekitar 5,5 kali lebih baik dari acak, dan ROC-AUC 0,851 menunjukkan model masih bisa mengurutkan pasangan. Masalah utamanya ada di recall (0,115): skor pasangan ini jarang melewati 0,5. Target terisolasi lebih sulit daripada source terisolasi, dan jika kedua ujung terisolasi tidak ada satu pun positif yang terdeteksi.

#### 4.3.3 In-degree target

Kategori dibuat dari in-degree target di graf training: Zero = 0, Low = 1–2 atau 1–3 (tergantung seed), Medium = sampai 8, High > 8.

| Kategori | Pasangan / seed | Positif / seed | Prevalensi | ROC-AUC | AP | Recall | F1 |
|---|---|---|---|---|---|---|---|
| Zero | 240 | 18,4 | 0,076 | 0,863 ± 0,043 | 0,421 ± 0,082 | 0,198 ± 0,084 | 0,282 ± 0,103 |
| Low | 267 | 71,8 | 0,269 | 0,876 ± 0,021 | 0,730 ± 0,053 | 0,527 ± 0,072 | 0,601 ± 0,061 |
| Medium | 273 | 120,6 | 0,444 | 0,904 ± 0,014 | 0,864 ± 0,032 | 0,782 ± 0,042 | 0,791 ± 0,034 |
| High | 688 | 523,2 | 0,760 | 0,931 ± 0,022 | 0,970 ± 0,012 | 0,949 ± 0,016 | 0,938 ± 0,010 |

Semua metrik naik seiring in-degree target. Kenaikan AP sebagian besar mengikuti prevalensi, karena 71% positif test mengarah ke target berkategori High. Kenaikan ROC-AUC (0,863 → 0,931) lebih kecil, tetapi tetap menunjukkan model lebih mudah mengenali sitasi ke paper yang sudah banyak dikutip.

#### 4.3.4 Sensitivitas terhadap busur janggal temporal

Skenario KEEP mempertahankan 126 busur janggal di graf training, sedangkan DROP menghapusnya lalu menghitung ulang fitur struktur. Busur janggal dikeluarkan dari validation dan test di kedua skenario, sehingga keduanya dinilai pada pasangan yang sama (1.458 pasangan, 723,8 positif per seed).

| Skenario | ROC-AUC | AP | Precision | Recall | F1 |
|---|---|---|---|---|---|
| KEEP | 0,949 ± 0,006 | 0,943 ± 0,011 | 0,881 ± 0,016 | 0,879 ± 0,017 | 0,880 ± 0,005 |
| DROP | 0,948 ± 0,005 | 0,940 ± 0,009 | 0,875 ± 0,012 | 0,889 ± 0,023 | 0,882 ± 0,007 |

| Metrik | Selisih DROP − KEEP | Seed DROP lebih tinggi | Std KEEP antar-seed |
|---|---|---|---|
| ROC-AUC | −0,0009 ± 0,0015 | 1/5 | 0,0059 |
| AP | −0,0022 ± 0,0033 | 1/5 | 0,0111 |
| F1 | +0,0016 ± 0,0055 | 4/5 | 0,0051 |

Semua selisih lebih kecil dari variasi antar-seed. Mempertahankan busur janggal tidak merugikan model.

#### 4.3.5 False positive dengan skor tertinggi (seed 42)

Pada seed 42 ada 90 pasangan negatif dengan skor ≥ 0,5. Dua puluh skor tertinggi berada di rentang 0,83–0,95. Sebanyak 18 dari 20 konsisten secara temporal, dan median kosinus SciBERT-nya 0,90 (rentang 0,80–0,95), tetapi hanya 8 dari 20 yang berada di subfield yang sama.

Sebagian pasangan masuk akal secara topik, misalnya *Large Language Models: A Survey* → *SuperGLUE* (0,943), *Chain-of-Thought Prompting* → *SpanBERT* (0,863), dan *Diffusion Models in Vision: A Survey* → *DreamBooth* (0,836). Pasangan seperti ini bisa jadi sitasi nyata yang tidak tercatat di OpenAlex. Sebagian lain jelas keliru, misalnya *Standards of Care for the Health of Transgender and Gender Diverse People* → *Global burden of Parkinson's disease* (0,953) dan *YOLOv12* → *Ethical and social risks of harm from Language Models* (0,884). Kesalahan ini menunjukkan model bisa terdorong oleh kemiripan gaya teks dan popularitas target, bukan hubungan isi.

#### 4.3.6 Judul saja vs judul + abstrak

M4 GraphSAGE dilatih ulang dengan embedding SciBERT dari judul saja, dengan split, seed, grid, dan seleksi model yang sama. Δ = (judul + abstrak) − (judul saja).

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

Secara keseluruhan abstrak hanya menambah AP sekitar 0,005, lebih kecil dari variasi antar-seed. Di kelompok non-isolated arahnya konsisten (5 dari 5 seed), tetapi besarnya tetap kecil. Di kelompok isolated hasilnya tidak stabil karena positifnya hanya sekitar 11 per seed.

### 4.4 Contoh ranking

Untuk source *Attention Is All You Need*, lima kandidat teratas M4 GraphSAGE (eksperimen awal) adalah *Improving Neural Machine Translation Models with…*, *Google's Neural Machine Translation System* (busur test yang benar, peringkat 2), *SQuAD*, *A Call for Clarity in Reporting BLEU Scores*, dan *Aligning Books and Movies*. Kandidat yang bukan busur test tetap masuk akal secara topik, yang menegaskan bahwa label negatif berarti "tidak teramati", bukan bukti bahwa sitasinya tidak ada.

## 5. Pembahasan

**RQ1: gabungan vs struktur saja vs semantik saja.** Pada eksperimen awal, gabungan fitur (M3) belum mengungguli struktur saja (M1) di ketiga arsitektur (selisih AP: GraphSAGE −0,0271, GCN −0,0250, GAT −0,0072). Terhadap semantik saja (M2), M3 unggul di GCN (0,8644 vs 0,8079) dan GraphSAGE (0,8300), sedangkan di GAT hampir sama. Hasil ini sejalan dengan analisis eksperimen penuh: setelah struktur graf dipakai, teks hanya menambah sedikit. Bahkan judul saja hampir setara dengan judul + abstrak (selisih AP 0,005).

**RQ2: kontribusi kosinus SciBERT.** Dari M3 ke M4, AP naik +0,0334 di GCN dan +0,0150 di GraphSAGE, tetapi turun −0,0202 di GAT. Ablasi memberi gambaran serupa: kosinus sedikit membantu GCN dan GraphSAGE, dan merugikan GAT. Kontribusi kosinus bergantung pada arsitektur.

**RQ3: GraphSAGE vs GCN vs GAT.** Pada eksperimen awal, GCN konsisten terbaik di M1, M3, dan M4, sedangkan GAT terendah di semua skenario. GAT juga paling tidak stabil pada ablasi, yang bisa jadi disebabkan training 5 epoch yang belum konvergen.

**Bias popularitas.** Baseline popularitas mengungguli semua model pada Hits@10 (0,1512), meskipun AUC dan AP-nya lebih rendah. Pada eksperimen penuh, performa M4 GraphSAGE naik tajam seiring in-degree target, dan sebagian false positive teratas mengarah ke paper populer di bidang lain. Ini sejalan dengan distribusi derajat yang berekor panjang: model belajar bahwa paper yang sering dikutip cenderung dikutip lagi.

**Simpul tanpa informasi struktur.** Kelemahan terbesar model ada pada paper yang tidak punya busur di graf training, terutama sebagai target. Fitur semantik belum cukup menutup kekurangan ini: model masih bisa mengurutkan pasangan tersebut (ROC-AUC 0,85), tetapi skornya jarang melewati threshold, sehingga recall hanya 0,115.

## 6. Kesimpulan

1. M4 GraphSAGE pada eksperimen penuh mencapai ROC-AUC 0,947 dan AP 0,942 dengan variasi antar-seed kecil.
2. Informasi struktur graf, terutama derajat, adalah sumber sinyal utama. Fitur semantik dan kosinus SciBERT hanya menambah sedikit, dan judul saja hampir setara dengan judul + abstrak.
3. Model lemah pada paper tanpa busur di graf training dan bias ke paper yang sudah banyak dikutip.
4. Mempertahankan 126 busur janggal secara temporal tidak memengaruhi performa.
5. Sebagian false positive teratas masuk akal secara topik dan berpotensi menjadi sitasi yang tidak tercatat, tetapi ada juga kesalahan akibat kemiripan teks lintas bidang.

## 7. Keterbatasan dan penelitian lanjutan

- Perbandingan antar-skenario (M1–M4) dan antar-arsitektur baru berasal dari eksperimen awal (1 seed, 5 epoch), sehingga belum bisa diuji signifikansinya. Eksperimen penuh baru dilakukan untuk M4 GraphSAGE. Langkah berikutnya adalah menjalankan semua skenario dengan 5 seed dan grid tuning, lalu menguji selisihnya dengan uji berpasangan per seed.
- Ablasi fitur dan uji sensitivitas busur janggal perlu diulang pada eksperimen penuh untuk arsitektur lain, terutama untuk memastikan pola PageRank dan GAT.
- Label negatif hanya berarti sitasi tidak tercatat di OpenAlex. Dua puluh false positive teratas perlu diverifikasi lewat daftar referensi paper source (DOI, Crossref, atau Semantic Scholar) untuk mengetahui berapa yang sebenarnya sitasi nyata.
- PageRank (skewness 5,95) dan clustering (1,76) hanya distandardisasi tanpa transformasi, padahal distribusinya masih condong.
- Negatif training hanya dicegah agar bukan busur train, sehingga ada peluang kecil (sekitar 0,15%) negatif training ternyata busur validation atau test.
- Threshold 0,5 tidak cocok untuk kelompok isolated dan in-degree rendah. Kalibrasi skor atau threshold per kelompok perlu dicoba.

## Lampiran: sumber hasil

- Bagian 2, 3, 4.1, 4.2, dan 4.4: `notebooks/UAS_Graf_Kelompok 1.ipynb` dan notebook EDA di `EDA/`.
- Bagian 4.3: `notebooks/Analisis_Performa_Model_Revisi.ipynb`.
- Arsitektur, jumlah parameter, dan hyperparameter: `KONFIGURASI_MODEL.md`.
