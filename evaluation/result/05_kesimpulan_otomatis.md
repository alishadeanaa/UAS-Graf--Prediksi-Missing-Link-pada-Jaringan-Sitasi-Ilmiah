**Model utama.** M4 GraphSAGE (SciBERT 768 + 4 fitur struktural, 5 seed, maks. 200 epoch) mencapai ROC-AUC 0,947 ± 0,008 dan AP 0,942 ± 0,012 pada pasangan uji, dengan Precision 0,886, Recall 0,861, dan F1 0,873 pada threshold 0,5.



**1. Isolated nodes.**

Pada pasangan non-isolated, ROC-AUC rata-rata 0,934 dan AP 0,946; pada pasangan yang melibatkan node isolated, ROC-AUC 0,851 dan AP 0,259 (F1 0,881 vs 0,164; Recall 0,873 vs 0,115). Kelompok isolated lebih rendah pada ROC-AUC dan lebih rendah pada AP, dibandingkan kelompok non-isolated. Kelompok isolated kecil (≈241 pasangan dengan ≈11,4 positif per seed), sehingga estimasinya kurang stabil dan AP dipengaruhi prevalensi positif yang rendah (0,047).



**2. In-degree target.**

Performa menurut kategori in-degree node target (rata-rata antar-seed) adalah: Zero: ROC-AUC 0,863, AP 0,421, F1 0,282; Low: ROC-AUC 0,876, AP 0,730, F1 0,601; Medium: ROC-AUC 0,904, AP 0,864, F1 0,791; High: ROC-AUC 0,931, AP 0,970, F1 0,938. Kategori dengan satu kelas atau positif sangat sedikit ditandai pada tabel (jumlah seed satu kelas: Zero = 0, Low = 0, Medium = 0, High = 0). Karena prevalensi positif berbeda antar-kategori, perbandingan AP antar-kategori sebaiknya dibaca bersama ROC-AUC.



**3. Sensitivity KEEP vs DROP.**

Pada pasangan evaluasi yang identik, KEEP memperoleh ROC-AUC 0,949, AP 0,943, F1 0,880, sedangkan DROP memperoleh ROC-AUC 0,948, AP 0,940, F1 0,882. Selisih rata-rata DROP − KEEP: ROC-AUC -0,0009, AP -0,0022, F1 0,0016. Besar selisih pada ROC-AUC, AP, dan F1 lebih kecil daripada simpangan baku KEEP antar-seed, sehingga pada 5 seed ini dampak 126 busur janggal tidak dapat dibedakan dari variasi antar-seed. Perubahan ini hanya mengacu pada 126 busur (1,72% data) dan 5 seed.



**4. Top 20 false positive.**

Pada seed 42, 90 pasangan negatif uji memiliki skor ≥ 0,5. Dari 20 teratas, 18 konsisten secara temporal dan 2 janggal; 8 berada pada subfield yang sama; median cosine 0,900 (positif uji 0,910, negatif uji 0,848). Apakah pasangan-pasangan ini sebenarnya sitasi nyata yang hilang dari data belum dapat disimpulkan sampai kolom analisis manual diisi.



**Batasan.**

(a) Skor sigmoid bukan probabilitas terkalibrasi, sehingga Precision/Recall/F1 sensitif terhadap threshold 0,5 yang dipilih; (b) negatif evaluasi adalah pasangan acak yang tidak teramati, bukan bukti tidak ada sitasi; (c) analisis per kelompok memakai sampel kecil pada beberapa kategori dan 5 seed, sehingga selisih kecil tidak boleh dibaca sebagai perbedaan nyata; (d) repository tidak menyimpan hasil eksperimen penuh, sehingga klaim bahwa GraphSAGE adalah model terbaik belum dapat diverifikasi dari repository (pada demo seed 42 yang tercatat, M4 GCN memperoleh AP lebih tinggi). Ubah `ARSITEKTUR` pada sel konfigurasi untuk menjalankan analisis yang sama pada GCN atau GAT.