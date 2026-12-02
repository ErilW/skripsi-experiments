# Uji Teknik Temporal Wu 2026 — Penggabungan 4 Foto per Lubang

**Sumber data:** `~/workspace/exp_30nov/results/fase4_measure/measurements_sr_tuned.csv`
(53.460 baris; dipakai subset mode EDSR_x4 + BICUBIC_x4_TUNED, metode MIC_PY + ZERNIKE_LS = 32 kombinasi kamera×mode×metode).
**Rujukan metode:** Wu 2026, Section 6.3 — Kalman filter model konstan orde-1 (A = 1, H = 1), Q = 0,0001, R = 0,00025.
**GT:** penggaris. **Toleransi:** GT < 5 mm ±0,05; 5–10 mm ±0,1; > 10 mm ±0,2.
**Konvensi lolos:** |bias| < tol (ketat, mengikuti kolom `pass` di file sumber — lihat catatan batas di bawah).
**Kerja:** CPU saja, tanpa GPU, tanpa load file .pth. Tidak ada file di `skripsi-clean/` atau `exp_30nov/` yang diubah.

## Verdict

**Penggabungan 4 foto (rata-rata maupun Kalman) TIDAK memperbaiki bias sistematis — dan karena itu tidak menyelamatkan kamera webcam.**
Yang mengecil hanya fluktuasi acak antar foto, sehingga yang berbalik lolos hanyalah lubang-lubang yang bias rata-ratanya memang sudah tipis di dalam toleransi. Total dari 352 kombinasi (kamera, mode, metode, lubang): **47 lubang berbalik gagal→lolos dengan rata-rata, 48 dengan Kalman** — hampir semuanya di kamera HP (IP17/X7/X3) dan sedikit di webcam. **Webcam 2K dan 4K_44cm tetap 0/11 di semua mode/metode; webcam 4K tetap 1–2/11; webcam 1080 tetap 2–3/11.** Satu-satunya hasil penuh: **IP17 + ZERNIKE_LS = 11/11 lubang lolos** setelah digabung (dari 40/44 per foto).

**Kalman ≈ rata-rata sederhana di sini.** Dari 352 lubang, Kalman dan rata-rata hanya tidak sepakat pada **1 lubang** (webcam_1080, BICUBIC, ZERNIKE_LS, L09: bias rata-rata +0,100125 gagal tipis vs tol 0,10; bias Kalman +0,098116 lolos). Dengan hanya 4 foto per lubang dan Q kecil, Kalman praktis menjadi rata-rata berbobot — tidak ada keunggulan temporal yang terukur atas rata-rata biasa. Uji sensitivitas dengan R persis Wu (0,00025) mengubah hasil maks 1 lubang per kombinasi (lihat §5).

## Metode dan parameter Kalman

- Per (kamera, lubang): foto diurutkan menaik berdasarkan `photo_id`; X3 hanya 2 foto, lainnya 4 foto.
- Model: random walk / konstan orde-1, A = 1, H = 1 (sama seperti Wu §6.3). Inisialisasi x₀ = pengukuran pertama, P₀ = R.
- **Q = 0,0001 mm²** (nilai Wu §6.3, dipertahankan).
- **R = diestimasi dari data**: median varians antar foto per lubang, per (kamera, mode, metode). Nilai R ada di `wu_temporal_results.csv` kolom `R_mm2`; rentang **0,0005–0,0115 mm²** (SD antar foto median per lubang 0,021–0,107 mm). R Wu (0,00025 mm², σ ≈ 0,016 mm) lebih kecil dari hampir semua SD antar foto yang teramati di data ini — hanya X3 yang mendekati — jadi memakai R Wu mentah-mentah akan membuat filter terlalu percaya pada model. R berbasis data adalah pilihan yang jujur; sensitivitas di §5 menunjukkan kesimpulan tidak berubah.
- (a) Rata-rata sederhana: mean diameter 4 foto per (kamera, lubang). (b) Kalman: estimasi akhir setelah foto terakhir.

## Hasil per kamera — EDSR_x4

Pass per foto (penyebut 44 pasang foto×lubang; X3: 22) vs pass per lubang gabungan (penyebut 11 lubang). **Dua penyebut ini berbeda dan tidak pernah dicampur.**

### MIC_PY, EDSR_x4

| Kamera | Baseline per foto: MAE / SD / lolos | Gabung rata-rata: MAE / SD / lubang lolos | Gabung Kalman: MAE / SD / lubang lolos |
|---|---|---|---|
| IP17 | 0,101 / 0,144 / 35/44 | 0,091 / 0,086 / **8/11** | 0,087 / 0,080 / **8/11** |
| X3 | 0,097 / 0,055 / 18/22* | 0,097 / 0,049 / **9/11** | 0,097 / 0,049 / **9/11** |
| X7 | 0,084 / 0,108 / 35/44 | 0,081 / 0,106 / **9/11** | 0,082 / 0,106 / **9/11** |
| webcam_1080 | 0,206 / 0,103 / 9/44 | 0,206 / 0,079 / **2/11** | 0,207 / 0,080 / **2/11** |
| webcam_2K | 0,459 / 0,126 / 0/44 | 0,459 / 0,094 / **0/11** | 0,459 / 0,094 / **0/11** |
| webcam_4K | 0,209 / 0,100 / 11/44 | 0,209 / 0,084 / **2/11** | 0,209 / 0,083 / **2/11** |
| webcam_4K_44cm | 0,635 / 0,167 / 0/44 | 0,635 / 0,094 / **0/11** | 0,635 / 0,093 / **0/11** |
| webcam_720 | 0,196 / 0,105 / 14/44 | 0,196 / 0,083 / **3/11** | 0,195 / 0,081 / **3/11** |

### ZERNIKE_LS, EDSR_x4

| Kamera | Baseline per foto: MAE / SD / lolos | Gabung rata-rata: MAE / SD / lubang lolos | Gabung Kalman: MAE / SD / lubang lolos |
|---|---|---|---|
| IP17 | 0,060 / 0,079 / 40/44 | 0,053 / 0,058 / **11/11** | 0,053 / 0,057 / **11/11** |
| X3 | 0,155 / 0,059 / 11/22 | 0,155 / 0,053 / **5/11** | 0,156 / 0,053 / **5/11** |
| X7 | 0,079 / 0,087 / 37/44 | 0,079 / 0,085 / **10/11** | 0,079 / 0,085 / **10/11** |
| webcam_1080 | 0,193 / 0,107 / 14/44 | 0,193 / 0,079 / **3/11** | 0,194 / 0,080 / **3/11** |
| webcam_2K | 0,501 / 0,137 / 0/44 | 0,501 / 0,100 / **0/11** | 0,502 / 0,100 / **0/11** |
| webcam_4K | 0,251 / 0,105 / 4/44 | 0,251 / 0,085 / **1/11** | 0,250 / 0,084 / **1/11** |
| webcam_4K_44cm | 0,708 / 0,155 / 0/44 | 0,708 / 0,096 / **0/11** | 0,708 / 0,095 / **0/11** |
| webcam_720 | 0,155 / 0,105 / 24/44 | 0,150 / 0,090 / **6/11** | 0,150 / 0,088 / **6/11** |

\* X3 EDSR_x4 MIC_PY: kolom `pass` file sumber menjumlah 18/22, sedangkan `baseline.csv` (dan brief tugas) menulis 19/22. Selisihnya tepat 1 baris batas: foto 1795253041343, L01, bias tepat +0,2000 = toleransi 0,20 — file menandainya gagal (ketat `<`), `baseline.csv` menghitungnya lolos (`<=`, atau dari bias tak-terbulatkan). Analisis ini mengikuti kolom `pass` file sumber secara konsisten, termasuk untuk keputusan lolos gabungan. Tidak ada kombinasi lain yang terpengaruh (5 baris batas di seluruh 53.460 baris, hanya 1 di subset ini).

## Hasil per kamera — BICUBIC_x4_TUNED (ringkas; angka lengkap di CSV)

Praktis identik dengan EDSR_x4 (selisih ≤ 1 lubang per kombinasi):

| Kamera | MIC_PY: per foto → rata-rata → Kalman | ZERNIKE_LS: per foto → rata-rata → Kalman |
|---|---|---|
| IP17 | 35/44 → 8/11 → 8/11 | 40/44 → 11/11 → 11/11 |
| X3 | 18/22 → 9/11 → 9/11 | 11/22 → 5/11 → 5/11 |
| X7 | 35/44 → 9/11 → 9/11 | 37/44 → 10/11 → 10/11 |
| webcam_1080 | 9/44 → 2/11 → 2/11 | 14/44 → 2/11 → 3/11 (Kalman) |
| webcam_2K | 0/44 → 0/11 → 0/11 | 0/44 → 0/11 → 0/11 |
| webcam_4K | 11/44 → 2/11 → 2/11 | 4/44 → 1/11 → 1/11 |
| webcam_4K_44cm | 0/44 → 0/11 → 0/11 | 0/44 → 0/11 → 0/11 |
| webcam_720 | 12/44 → 2/11 → 2/11 | 19/44 → 5/11 → 5/11 |

MAE/SD lengkap per kombinasi ada di `wu_temporal_results.csv` (32 baris).

## Fakta dasar: mean bias tetap, yang mengecil hanya SD

Untuk rata-rata sederhana, mean bias gabungan **identik persis** dengan mean bias per foto (mean dari mean = mean) di semua 32 kombinasi. Untuk Kalman, selisihnya ≤ 0,003 mm. Contoh EDSR_x4:

| Kamera / metode | Mean bias per foto | Mean bias gabung rata-rata | Mean bias gabung Kalman |
|---|---|---|---|
| IP17 MIC_PY | −0,0779 | −0,0779 | −0,0749 |
| X7 MIC_PY | −0,0174 | −0,0174 | −0,0181 |
| webcam_4K MIC_PY | +0,2091 | +0,2091 | +0,2087 |
| webcam_4K_44cm MIC_PY | +0,6350 | +0,6350 | +0,6348 |
| webcam_2K ZERNIKE_LS | +0,5013 | +0,5013 | +0,5017 |
| IP17 ZERNIKE_LS | +0,0270 | +0,0270 | +0,0276 |

SD mengecil karena fluktuasi antar foto dirata-rata (mis. IP17 EDSR_x4 MIC_PY: SD 0,144 → 0,086; webcam_4K_44cm: 0,167 → 0,094). **Catatan jujur:** SD "gabungan" di tabel dihitung antar 11 lubang, jadi ia mencampur perbedaan sistematis antar lubang dengan sisa noise — bukan SD estimasi per lubang yang murni. Bukti pengecilan noise yang bersih: SD antar foto per lubang (median 0,021–0,107 mm per kombinasi) dirata-rata atas 4 foto, sehingga galat acak per lubang menyusut kira-kira 2×. Yang tidak berubah: bias sistematis per lubang (mis. webcam 4K +0,21 mm, 2K +0,46 mm, 44cm +0,64 mm) — dan karena itulah lubang-lubang itu tetap gagal.

Konsekuensi yang mudah salah baca: pass rate per lubang gabungan **bisa lebih rendah** dari pass rate per foto. Contoh IP17 EDSR_x4 MIC_PY: 35/44 = 79,5% per foto, tapi hanya 8/11 = 72,7% per lubang — karena L01, L03, L09 masing-masing lolos di 2/4 foto tapi bias rata-ratanya di luar toleransi. Penggabungan bukan jalan pintas menaikkan pass rate; ia hanya menstabilkan keputusan per lubang.

## Lubang yang berbalik gagal → lolos (EDSR_x4)

Definisi "berbalik": lubang yang tidak lolos di semua fotonya (lolos di sebagian foto saja) tapi lolos setelah digabung. **Tidak ada satu pun lubang yang berbalik lolos → gagal** (0 dari 352; semua lubang yang lolos di semua foto tetap lolos setelah digabung).

### MIC_PY, EDSR_x4

| Kamera | Berbalik lolos (bias gabung vs tol) | Tetap gagal |
|---|---|---|
| IP17 | **L02** (lolos 2/4 foto; −0,161 vs 0,20), **L04** (3/4; −0,068 vs 0,10) | L01 (−0,247 vs 0,20), L03 (−0,058 vs 0,05), L09 (−0,177 vs 0,10) |
| X3 | **L01** (1/2 foto; +0,175 vs 0,20) | L03 (+0,060 vs 0,05), L10 (+0,117 vs 0,10) |
| X7 | **L01** (3/4; +0,153 vs 0,20), **L04** (3/4; −0,061 vs 0,10) | L03 (−0,121 vs 0,05), L09 (−0,220 vs 0,10) |
| webcam_1080 | **L02** (2/4; +0,152 vs 0,20), **L08** (3/4; +0,174 vs 0,20) | L01, L03, L04, L05, L06, L07, L09, L10, L11 (9 lubang) |
| webcam_2K | — (tidak ada) | Semua 11 lubang |
| webcam_4K | **L02** (3/4; +0,169 vs 0,20), **L08** (3/4; +0,185 vs 0,20) | L01, L03, L04, L05, L06, L07, L09, L10, L11 (9 lubang) |
| webcam_4K_44cm | — (tidak ada) | Semua 11 lubang |
| webcam_720 | **L07** (3/4; +0,177 vs 0,20), **L08** (2/4; +0,192 vs 0,20) | L01, L03, L04, L05, L06, L09, L10, L11 (8 lubang) |

### ZERNIKE_LS, EDSR_x4

| Kamera | Berbalik lolos (bias gabung vs tol) | Tetap gagal |
|---|---|---|
| IP17 | **L01** (3/4; +0,099 vs 0,20), **L06** (3/4; +0,080 vs 0,10), **L10** (2/4; +0,076 vs 0,10) | — (11/11 lolos) |
| X3 | **L09** (1/2; +0,094 vs 0,10) | L01 (+0,232), L03 (+0,085 vs 0,05), L05 (+0,210), L06 (+0,175), L07 (+0,210), L10 (+0,185) |
| X7 | **L01** (2/4; +0,186 vs 0,20), **L06** (3/4; +0,078 vs 0,10), **L10** (2/4; +0,084 vs 0,10) | L03 (−0,058 vs 0,05) |
| webcam_1080 | **L02** (2/4; +0,164 vs 0,20), **L09** (2/4; +0,099 vs 0,10) | L01, L03, L04, L05, L06, L07, L10, L11 (8 lubang) |
| webcam_2K | — (tidak ada) | Semua 11 lubang |
| webcam_4K | **L08** (3/4; +0,197 vs 0,20 — tipis, selisih 0,003 mm dari batas) | L01, L02, L03, L04, L05, L06, L07, L09, L10, L11 (10 lubang) |
| webcam_4K_44cm | — (tidak ada) | Semua 11 lubang |
| webcam_720 | **L04** (3/4; +0,088 vs 0,10), **L05** (3/4; +0,196 vs 0,20), **L07** (3/4; +0,149 vs 0,20), **L09** (3/4; +0,041 vs 0,10) | L01, L03, L06, L10, L11 (5 lubang) |

### BICUBIC_x4_TUNED — perbedaan vs EDSR_x4

Hampir identik. Perbedaan flip (rata-rata): webcam_720 MIC_PY hanya L07 (EDSR: L07 + L08); webcam_1080 ZERNIKE_LS hanya L02 (EDSR: L02 + L09); webcam_720 ZERNIKE_LS L04, L07, L09 (EDSR: + L05). Sisanya sama persis dengan tabel EDSR_x4 di atas. Detail per lubang untuk keempat kombinasi mode×metode ada di `wu_temporal_per_hole.csv` (352 baris).

## Sensitivitas: Kalman dengan R persis Wu (Q = 0,0001, R = 0,00025)

Mengulang Kalman dengan R Wu (bukan R berbasis data) mengubah lubang lolos maks 1 per kombinasi: IP17 MIC_PY 8/11 → 9/11 (kedua mode), webcam_1080 MIC_PY 2/11 → 3/11, webcam_4K MIC_PY 2/11 → 1/11; semua kombinasi lain identik. Kesimpulan tidak berubah: Kalman ≈ rata-rata, dan webcam tetap gagal.

## Batasan

- Hanya 4 foto per lubang (X3: 2 foto) — deret temporal yang sangat pendek; ini pengujian penggabungan, bukan deret waktu panjang seperti Wu (200 frame). Dengan n kecil, Kalman tidak punya ruang untuk menunjukkan keunggulan atas rata-rata.
- Foto-foto ini adalah 4 pemotretan ulang plat yang sama, bukan frame berurutan dari satu video — "temporal" di sini longgar: urutan photo_id menaik dipakai sebagai urutan waktu pengganti.
- L03 (GT 3,40 mm, tol ±0,05) adalah lubang yang paling sering tetap gagal di kamera HP (IP17, X7, X3 — ketiga metode/mode): bias rata-ratanya −0,058 s.d. −0,121 mm (MIC_PY) hanya sedikit di luar toleransi ketatnya, tapi penggabungan tidak bisa menggesernya ke dalam.
- Semua angka MAE/SD/pass di atas dihitung per kamera, tidak pernah di-pool antar kamera.

## File output

- `wu_temporal_results.csv` — 32 baris (8 kamera × 2 mode × 2 metode): baseline per foto (mean bias, MAE, SD, pass, pass rate), gabungan rata-rata (MAE, SD, lubang lolos dari 11), gabungan Kalman (MAE, SD, lubang lolos dari 11), plus R dan Q yang dipakai.
- `wu_temporal_per_hole.csv` — 352 baris: per (kamera, mode, metode, lubang): jumlah foto, jumlah foto lolos, bias rata-rata foto, bias gabung rata-rata + lolos/tidak, bias Kalman + lolos/tidak.
- `wu_temporal_analysis.py` — skrip reproduksi (pandas; baca CSV saja).
