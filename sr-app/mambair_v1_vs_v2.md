# MambaIR v1 vs v2 — Riset untuk SR ×4 Lightweight

Tanggal riset: 2026-10-07
Konteks: checkpoint lokal `models/MambaIR_lightSR4.pth` (v1) tidak bisa jalan di CPU karena `mamba_ssm` selective-scan hanya support CUDA.

---

## 1. Ringkasan Eksekutif

| | MambaIR v1 | MambaIRv2 |
|---|---|---|
| Paper | ECCV 2024 ([2402.15648](https://arxiv.org/abs/2402.15648)) | CVPR 2025 ([2411.15269](https://arxiv.org/abs/2411.15269)) |
| Repo | `csguoh/MambaIR` (branch `mambair`) | `csguoh/MambaIR` (branch utama) |
| Ide inti | Baseline Mamba pertama untuk image restoration | "Attentive State Space": Mamba rasa attention (non-causal) |
| Scan | 4 arah di pixel space | **1× scan** di semantic space |
| Butuh `mamba_ssm` (CUDA)? | **Ya** | **Ya — blocker SAMA, tidak ada jalan CPU resmi** |
| Light ×4 Urban100 (PSNR/SSIM) | 26.75 / 0.8051 | **26.82 / 0.8079** (+0.07 dB) |
| Ukuran ckpt light ×4 (HF) | 3.96 MB | 4.10 MB |

**Kesimpulan 1 baris:** v2 lebih bagus dan lebih efisien, **tetapi tetap butuh CUDA** — tidak menyelesaikan masalah CPU-only.

---

## 2. Apa itu MambaIRv2

- Paper: *MambaIRv2: Attentive State Space Restoration*, arXiv 2411.15269 (Nov 2024), diterima **CVPR 2025**.
- Author: Hang Guo, Yong Guo, dkk. (Tsinghua, ETH Zürich, dll.) — tim yang sama dengan v1.
- Repo resmi: https://github.com/csguoh/MambaIR — v2 sekarang jadi branch utama; kode v1 disimpan di branch `mambair`.
- Checkpoint resmi: https://huggingface.co/cguoh/MambaIR (ada folder `MambaIRv1_ckpt/` dan `MambaIRv2_ckpt/`).
- Ada juga demo Colab GPU di README repo.

Masalah yang coba diselesaikan v2: Mamba itu **causal** (tiap token cuma bisa lihat token sebelumnya dalam urutan scan). Untuk image restoration (non-causal task), ini bikin piksel tidak bisa memanfaatkan seluruh gambar. v1 mengakalinya dengan **4-directional scan** (mahal). v2 mengakalinya dengan desain baru sehingga **cukup 1× scan**.

---

## 3. Perbedaan Arsitektur v1 vs v2

### v1 (MambaIR)
- Tumpukan **Residual State Space Block (RSSB)**: LayerNorm → multi-direction selective scan (4 arah) → channel attention → MLP.
- Scan dilakukan 4× (horizontal, vertikal, dan kebalikannya) di pixel space.
- Redundansi tinggi: paper v2 mengukur kemiripan fitur antar-arah scan > 0.7.

### v2 (MambaIRv2) — 3 perubahan utama
1. **Attentive State-Space Equation (ASE).** Matriks output `C` pada persamaan state-space ditambah *prompt* hasil prompt-learning (representasi piksel-piksel mirip di seluruh gambar). Efeknya: query pixel bisa "attend" ke luar urutan scan — perilaku mirip attention di ViT, non-causal.
2. **Semantic-Guided Neighboring (SGN).** Token diurutkan berdasarkan kemiripan semantik (bukan posisi spasial) sebelum di-scan, lalu dikembalikan. Ini mengurangi *long-range decay* bawaan Mamba (interaksi melemah untuk token yang jauh).
3. **Hybrid block (ASSB).** Tiap layer kini berisi: Window-MHSA (shifted-window attention ala Swin) + ASSM (modul state-space v2) + ConvFFN/GatedMLP. Jadi bukan Mamba murni lagi, melainkan gabungan attention + SSM.

Hasilnya (klaim paper, 2× lightweight SR): v2 mengalahkan MambaIR-4 dengan **43% lebih sedikit parameter dan 50% komputasi lebih ringan**, sambil naik +0.34 dB PSNR di Urban100.

### Yang TIDAK berubah: dependensi CUDA
Hasil audit kode `basicsr/archs/mambairv2light_arch.py` (repo resmi, branch utama):
- Baris import: `from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref`
- Yang dipakai di forward pass: `self.selective_scan = selective_scan_fn` — **kernel CUDA**.
- `selective_scan_ref` (implementasi PyTorch murni, bisa CPU tapi lambat) di-import tapi **tidak pernah dipanggil** — tidak ada fallback otomatis.
- Demo di file tersebut memakai `.cuda()` eksplisit.

**Artinya: v2 tetap 100% butuh `mamba_ssm` + CUDA, sama seperti v1.** Instalasi resmi masih mensyaratkan `causal_conv1d` dan `mamba_ssm` (CUDA 11.7/12.x).

---

## 4. Varian Lightweight ×4

| | v1 | v2 |
|---|---|---|
| Nama file (HF) | `MambaIRv1_ckpt/MambaIR_lightSR4.pth` | `MambaIRv2_ckpt/mambairv2_lightSR_x4.pth` |
| Ukuran | **3,959,081 bytes** (identik dengan file lokal user — berarti ckpt lokal = resmi v1) | 4,097,527 bytes (~4.1 MB) |
| Estimasi parameter | ~990K (fp32) | ~1.02M (fp32) |
| Kelas arsitektur | `MambaIRLight` (v1) | `MambaIRv2Light` |
| Download | `https://huggingface.co/cguoh/MambaIR/resolve/main/MambaIRv1_ckpt/MambaIR_lightSR4.pth` | `https://huggingface.co/cguoh/MambaIR/resolve/main/MambaIRv2_ckpt/mambairv2_lightSR_x4.pth` |

Catatan: klaim paper "774K params" untuk v2-light merujuk ke konfigurasi 2×; checkpoint ×4 yang dirilis ~1M params untuk kedua versi — praktis seukuran.

**Jangan download >500MB**: tidak perlu — kedua checkpoint cuma ~4MB.

---

## 5. Apakah v2 Bisa Jalan di CPU?

**Tidak, dengan cara resmi.** Blocker-nya identik dengan v1:

1. `mamba_ssm`'s `selective_scan_fn` adalah kernel CUDA — tanpa GPU, import/eksekusi gagal.
2. Kode v2 tidak menyediakan cabang CPU (`selective_scan_ref` tidak dipakai).
3. README dan Colab demo semuanya mengasumsikan GPU.

**Alternatif yang (tidak) ada:**
- *Monkey-patch* `selective_scan_ref` sebagai pengganti: secara teori bisa (PyTorch murni, jalan di CPU), tapi **sangat lambat** (kehilangan seluruh tujuan hardware-aware kernel), numeriknya belum tentu identik, dan tidak didukung author. **Tidak direkomendasikan.**
- Tidak ditemukan port CPU komunitas yang terpercaya untuk MambaIRv2.
- Repo terkait (llama.cpp/Vulkan dkk.) mengerjakan Mamba untuk LLM, bukan arsitektur MambaIRv2 untuk SR — tidak reusable.

---

## 6. Perbandingan Performa ×4

### Classic SR ×4 (paper v2, Tabel 4 — 5 dataset benchmark)

| Model | #param | Set5 | Set14 | BSD100 | Urban100 | Manga109 |
|---|---|---|---|---|---|---|
| MambaIR v1 | 20.4M | 33.03 / 0.9046 | 29.20 / 0.7961 | 27.98 / 0.7503 | 27.68 / 0.8287 | 32.32 / 0.9272 |
| MambaIRv2-S | 9.6M | 32.99 / 0.9037 | 29.23 / 0.7965 | 27.97 / 0.7502 | 27.73 / 0.8307 | 32.33 / 0.9276 |
| MambaIRv2-B | 23.1M | 33.14 / 0.9057 | 29.23 / 0.7975 | 28.00 / 0.7511 | 27.89 / 0.8344 | 32.57 / 0.9295 |
| MambaIRv2-L | 34.2M | 33.19 / 0.9062 | 29.29 / 0.7982 | 28.01 / 0.7521 | 28.07 / 0.8383 | 32.66 / 0.9304 |

Angka = PSNR / SSIM. v2-B (setara ukuran v1) unggul di semua dataset; v2-S yang separuh ukuran pun sudah menyaingi v1.

### Lightweight SR ×4 (varian yang relevan untuk user)

| Model | Urban100 PSNR | Urban100 SSIM | Δ vs v1 |
|---|---|---|---|
| MambaIR v1 light ×4 | 26.75 | 0.8051 | — |
| MambaIRv2 light ×4 | **26.82** | **0.8079** | **+0.07 dB / +0.0028** |

(Sumber: tabel Model Summary di README repo resmi.)

### Efisiensi (2× light, paper Tabel 8)

| Model | #param | MACs | Urban100 PSNR |
|---|---|---|---|
| MambaIR-4 (v1, 4 scan) | 1.36M | 568G | 32.92 |
| MambaIRv2 (1 scan) | 774K | 286G | **33.26** (+0.34 dB) |

---

## 7. Rekomendasi

1. **Untuk environment CPU-only user: TIDAK worth dicoba.** v2 tidak menyelesaikan blocker CUDA. Hasilnya akan sama: gagal di `mamba_ssm`.
2. **Kalau user mau MambaIR masuk ke eksperimen SR utama** (Raw vs Bicubic vs EDSR vs Real-ESRGAN vs SwinIR vs SPSR + MambaIR), jalankan di **GPU**:
   - Kaggle free GPU (30 jam/minggu — sudah tersedia) adalah opsi paling realistis,
   - atau Colab GPU (repo resmi menyediakan demo notebook).
3. **Kalau lewat GPU, pilih v2, bukan v1.** Lebih akurat (+0.07 dB pada light ×4), jauh lebih efisien, dan arsitekturnya lebih modern (hybrid attention+SSM). Checkpoint v2 light ×4 cuma 4.1 MB: `MambaIRv2_ckpt/mambairv2_lightSR_x4.pth`.
4. **Jangan** menghabiskan waktu membuat shim CPU (`selective_scan_ref`) — lambat, tidak terverifikasi, dan di luar dukungan author.
5. Status MambaIR di eksperimen utama tetap **opsional/treatment**: pipeline measurement v2 sudah frozen dan lolos kontrol Bilinear/Bicubic; MambaIR (v1/v2) baru relevan setelah calibration fisik tervalidasi, dan hanya sebagai model tambahan — bukan penentu kebenaran pipeline.

---

## Sumber
- Paper v2: https://arxiv.org/abs/2411.15269 (CVPR 2025)
- Paper v1: https://arxiv.org/abs/2402.15648 (ECCV 2024)
- Repo: https://github.com/csguoh/MambaIR
- Checkpoint: https://huggingface.co/cguoh/MambaIR
- Audit kode: `basicsr/archs/mambairv2light_arch.py` (import & pemakaian `selective_scan_fn`, diverifikasi langsung dari repo)
