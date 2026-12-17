# Laporan Perkembangan: Prediksi Missing Link pada Jaringan Sitasi Ilmiah

Kelompok 1 Graf Sains Data: Alisha Deana Tabina, Dayinta Agustina Zanuel, Nadia Nafista
Pembaruan: 17 Desember 2026
Sumber angka: output tersimpan di `notebooks/UAS_Graf_End_to_End.ipynb`

> **Catatan penting.** Semua angka model di bawah berasal dari **mode demo** (`DEMO = True`): satu seed (42), maksimal 5 epoch, `lr = 0.001`, `weight_decay = 0`. Angka ini cukup untuk memastikan alur berjalan, tetapi belum layak dipakai sebagai kesimpulan akhir. Kolom std pada tabel hasil di notebook masih `NaN` karena baru ada satu seed.

## 1. Status pengerjaan

| Tahap | Status | Keterangan |
|---|---|---|
| Scraping data | Selesai | 1.000 paper, 7.335 sitasi internal dari OpenAlex |
| EDA dan cleaning | Selesai | Node terisolasi, outlier, dan busur janggal secara temporal dipertahankan |
| Konstruksi graf dan split busur | Selesai | 80/10/10, train dipecah 70/30 (message/supervision), uji kebocoran lulus |
| Fitur struktur dan SciBERT | Selesai | 4 fitur struktur + embedding 768-d; PCA sebagai eksperimen tambahan |
| Model M1–M4 × GraphSAGE/GCN/GAT + M2 MLP | Selesai (demo) | 10 konfigurasi, ditambah 7 konfigurasi varian PCA |
| Evaluasi, analisis kesalahan, ablasi fitur | Selesai (demo) | AUC, AP, P/R/Hits@K; ablasi pada M4 |
| Eksperimen penuh (5 seed, 200 epoch, grid tuning) | Belum | `DEMO = False` |
| Uji sensitivitas busur temporal | Belum | `RUN_SENSITIVITY = False` |
| Pemeriksaan manual 20 kandidat prediksi | Belum | disebut di bagian 14 notebook |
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

## 5. Hasil eksperimen (demo, seed 42)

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

Skor prediksi masih berkisar sempit di 0,52–0,54. Ini wajar karena model baru dilatih 5 epoch, dan kemungkinan berubah pada mode penuh.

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
- GAT paling sensitif dan polanya berbeda. Tanpa PageRank, AP turun 0,16. Kosinus dan semantik total malah merugikan. Dengan 5 epoch dan satu seed, ketidakstabilan GAT bisa jadi berasal dari training yang belum konvergen, jadi pola ini perlu dicek ulang di mode penuh.

## 8. Catatan teknis notebook

- **Urutan eksekusi sel tidak berurutan.** Sel bagian 13 (`execution_count` 24) dijalankan sebelum sel eksperimen terakhir (27), sehingga tabel pivot di sana sedikit berbeda dari tabel hasil utama (misalnya M2 MLP 0,8076 vs 0,8079, M4 GAT 0,7838 vs 0,7852). Angka di laporan ini memakai tabel hasil utama (bagian 10 dan sel perbandingan M1–M4). Sebelum hasil final diambil, jalankan **Restart Kernel & Run All**.
- Sel terakhir notebook masih kosong.
- Ada peringatan deprecation dari pandas (`DataFrameGroupBy.apply`) di analisis kesalahan. Tidak memengaruhi hasil.

## 9. Rencana selanjutnya

- [ ] Ubah `DEMO = False`, lalu Restart & Run All: 5 seed, maks 200 epoch, grid `lr` × `weight_decay`.
- [ ] Laporkan rata-rata ± std per konfigurasi, dan uji apakah selisih antarskenario signifikan (misalnya uji berpasangan per seed).
- [ ] Jalankan `RUN_SENSITIVITY = True` untuk melihat pengaruh 126 busur yang janggal secara temporal.
- [ ] Ulangi ablasi di mode penuh, terutama untuk memastikan pola PageRank dan GAT.
- [ ] Periksa manual 20 kandidat false positive teratas: apakah sitasinya memang ada di luar data OpenAlex?
- [ ] Bahas di laporan akhir mengapa baseline popularitas unggul di Hits@10 dan lemahnya model pada simpul tanpa sitasi masuk.
- [ ] Tulis laporan akhir.
