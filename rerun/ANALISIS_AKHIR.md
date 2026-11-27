# ANALISIS AKHIR — Misi Re-run SR (25–26 Nov 2026)

Worker-6 (analisis angka). Semua angka dihitung ulang dari `scores_rerun_new.csv`
(86.574 baris) dan `scores_rerun_old.csv` (73.070 baris); pooled = gabungan semua
pengukuran mentah (bukan rata-rata MAE per resolusi). Skala SIMPLE; satuan mm;
metrik Bias/MAE/SD (ddof=1)/MaxAE; hijau = |error| ≤ 0,05 mm. GT 11 lubang
(jangka sorong) hanya penilai. Webcam pooled = 4 resolusi (4K/2K/1080/720);
HP pooled = X7 + X3 + IP17 (native). n maksimum per model per varian:
webcam 176 (16 foto × 11 lubang), HP 110 (X7 44 + X3 22 + IP17 44).

## 1. Verifikasi preview Worker-5 (hitung ulang, toleransi 0,0001)

Varian terbaik dicari ulang atas 30 varian grid per model (pooled).
**Semua 16 angka preview COCOK** (selisih 0,0000).

| Kamera | Model | Varian terbaik (hitungan ulang) | MAE preview | MAE hitung ulang | Cocok? |
|---|---|---|---|---|---|
| Webcam | BICUBIC | grid_mask3_nopara_off10 | 0,2719 | 0,2719 (n=176) | Ya |
| Webcam | LDL | grid_mask5_nopara_off10 | 0,2784 | 0,2784 (n=174) | Ya |
| Webcam | EDSR | grid_mask5_nopara_off10 | 0,2785 | 0,2785 (n=175) | Ya |
| Webcam | RCAN | grid_mask5_nopara_off10 | 0,2808 | 0,2808 (n=175) | Ya |
| Webcam | SwinIR | grid_mask5_nopara_off10 | 0,2817 | 0,2817 (n=173) | Ya |
| Webcam | HAT | grid_mask5_nopara_off10 | 0,2820 | 0,2820 (n=174) | Ya |
| Webcam | Real-ESRGAN | grid_mask3_nopara_off0 | 0,3045 | 0,3045 (n=176) | Ya |
| Webcam | RAW | grid_mask3_nopara_off10 | 0,3151 | 0,3151 (n=176) | Ya |
| HP | BICUBIC | grid_PRECISE_nopara_off-5 | 0,1891 | 0,1891 (n=110) | Ya |
| HP | HAT | grid_PRECISE_para_off-10 | 0,1913 | 0,1913 (n=110) | Ya |
| HP | SwinIR | grid_PRECISE_para_off-10 | 0,1914 | 0,1914 (n=110) | Ya |
| HP | RCAN | grid_PRECISE_para_off-10 | 0,1944 | 0,1944 (n=110) | Ya |
| HP | EDSR | grid_PRECISE_para_off-10 | 0,1945 | 0,1945 (n=110) | Ya |
| HP | RAW | grid_PRECISE_nopara_off10 | 0,1947 | 0,1947 (n=110) | Ya |
| HP | LDL | grid_PRECISE_para_off-10 | 0,2022 | 0,2022 (n=110) | Ya |
| HP | Real-ESRGAN | **app_MIC** | 0,2074 | 0,2074 (n=107) | Ya |

Catatan: untuk Real-ESRGAN HP, varian grid terbaik saja adalah
grid_PRECISE_para_off-10 (MAE 0,2641, n=107); angka preview 0,2074 adalah
varian **app_MIC** — yaitu yang terbaik di antara ke-38 varian (30 grid +
6 pick + app_MIC + LS_KONTUR) untuk model itu. Preview sudah benar menyebut
`app_MIC`. Untuk ke-15 model/kamera lain, yang terbaik adalah varian grid;
app_MIC dan LS_KONTUR tidak pernah menjadi yang terbaik kecuali kasus ini.

## 2. Tabel utama — MAE pooled webcam + HP (Bias dan SD tiap sel)

(a) varian terbaik per model (dari §1); (b) varian grid lama
grid_mask5_nopara_off0; (c) app_MIC; (d) LS_KONTUR.

### 2a. Webcam pooled (n maks 176)

| Model | (a) Terbaik — varian | MAE | Bias | SD | n | (b) grid_mask5_nopara_off0: MAE / Bias / SD / n | (c) app_MIC: MAE / Bias / SD / n | (d) LS_KONTUR: MAE / Bias / SD / n |
|---|---|---|---|---|---|---|---|---|
| BICUBIC | grid_mask3_nopara_off10 | 0,2719 | +0,1442 | 0,3123 | 176 | 0,3342 / +0,3028 / 0,2540 / 176 | 0,4443 / +0,4284 / 0,2405 / 176 | 0,5217 / +0,5217 / 0,2087 / 176 |
| LDL | grid_mask5_nopara_off10 | 0,2784 | +0,1831 | 0,2904 | 174 | 0,2905 / +0,2100 / 0,2866 / 175 | 0,4176 / +0,3995 / 0,2390 / 175 | 0,5054 / +0,5054 / 0,2016 / 175 |
| EDSR | grid_mask5_nopara_off10 | 0,2785 | +0,1883 | 0,2878 | 175 | 0,2927 / +0,2208 / 0,2817 / 175 | 0,4189 / +0,4005 / 0,2388 / 175 | 0,5069 / +0,5069 / 0,2025 / 175 |
| RCAN | grid_mask5_nopara_off10 | 0,2808 | +0,1940 | 0,2876 | 175 | 0,2906 / +0,2201 / 0,2812 / 175 | 0,4201 / +0,4016 / 0,2370 / 175 | 0,5069 / +0,5069 / 0,2021 / 175 |
| SwinIR | grid_mask5_nopara_off10 | 0,2817 | +0,1941 | 0,2866 | 173 | 0,2919 / +0,2230 / 0,2776 / 173 | 0,4186 / +0,4009 / 0,2367 / 173 | 0,5055 / +0,5055 / 0,2020 / 173 |
| HAT | grid_mask5_nopara_off10 | 0,2820 | +0,1970 | 0,2857 | 174 | 0,2986 / +0,2292 / 0,2792 / 175 | 0,4221 / +0,4037 / 0,2353 / 175 | 0,5090 / +0,5090 / 0,2024 / 175 |
| Real-ESRGAN | grid_mask3_nopara_off0 | 0,3045 | +0,0781 | 0,3705 | 176 | 0,3103 / +0,2167 / 0,3047 / 176 | 0,4430 / +0,4169 / 0,2579 / 176 | 0,5113 / +0,5113 / 0,2045 / 176 |
| RAW | grid_mask3_nopara_off10 | 0,3151 | +0,2237 | 0,3152 | 176 | 0,3572 / +0,3442 / 0,2521 / 176 | 0,4476 / +0,4471 / 0,2265 / 176 | 0,4132 / +0,4107 / 0,2351 / 176 |

### 2b. HP pooled (n maks 110; Real-ESRGAN 107)

| Model | (a) Terbaik — varian | MAE | Bias | SD | n | (b) grid_mask5_nopara_off0: MAE / Bias / SD / n | (c) app_MIC: MAE / Bias / SD / n | (d) LS_KONTUR: MAE / Bias / SD / n |
|---|---|---|---|---|---|---|---|---|
| BICUBIC | grid_PRECISE_nopara_off-5 | 0,1891 | −0,0528 | 0,2438 | 110 | 0,2129 / −0,1165 / 0,2471 / 110 | 0,2023 / −0,0395 / 0,2564 / 110 | 0,3068 / +0,3051 / 0,1747 / 110 |
| HAT | grid_PRECISE_para_off-10 | 0,1913 | −0,0801 | 0,2390 | 110 | 0,2323 / −0,1622 / 0,2402 / 110 | 0,1997 / −0,0602 / 0,2518 / 110 | 0,3043 / +0,3023 / 0,1761 / 110 |
| SwinIR | grid_PRECISE_para_off-10 | 0,1914 | −0,0748 | 0,2408 | 110 | 0,2268 / −0,1617 / 0,2358 / 110 | 0,2047 / −0,0672 / 0,2558 / 110 | 0,3030 / +0,3010 / 0,1762 / 110 |
| RCAN | grid_PRECISE_para_off-10 | 0,1944 | −0,0843 | 0,2391 | 110 | 0,2336 / −0,1676 / 0,2389 / 110 | 0,2014 / −0,0646 / 0,2524 / 110 | 0,3036 / +0,3016 / 0,1760 / 110 |
| EDSR | grid_PRECISE_para_off-10 | 0,1945 | −0,0800 | 0,2405 | 110 | 0,2309 / −0,1689 / 0,2351 / 110 | 0,2042 / −0,0608 / 0,2571 / 110 | 0,3037 / +0,3018 / 0,1760 / 110 |
| RAW | grid_PRECISE_nopara_off10 | 0,1947 | −0,0182 | 0,2510 | 110 | 0,2144 / +0,0017 / 0,2609 / 110 | 0,2110 / +0,1650 / 0,2016 / 110 | 0,2486 / +0,2444 / 0,1740 / 110 |
| LDL | grid_PRECISE_para_off-10 | 0,2022 | −0,1063 | 0,2411 | 110 | 0,2400 / −0,1825 / 0,2344 / 110 | 0,2036 / −0,0623 / 0,2560 / 110 | 0,3040 / +0,3020 / 0,1764 / 110 |
| Real-ESRGAN | app_MIC (grid terbaik: grid_PRECISE_para_off-10, 0,2641) | 0,2074 | −0,0836 | 0,2561 | 107 | 0,3374 / −0,3049 / 0,5128 / 107 | 0,2074 / −0,0836 / 0,2561 / 107 | 0,3065 / +0,3043 / 0,1768 / 107 |

Bacaan inti tabel 2:

- **Webcam: SR mengalahkan RAW, tapi tipis.** Pada varian terbaik, BICUBIC
  0,2719 → LDL/EDSR/RCAN/SwinIR/HAT 0,278–0,282 → RAW 0,3151. Selisih
  antar-model SR hanya 0,010 mm (LDL vs HAT); BICUBIC (tanpa DL) adalah
  yang terbaik di webcam. Real-ESRGAN paling buruk di antara SR (0,3045).
- **HP: semua model rapat 0,189–0,202** kecuali Real-ESRGAN (grid 0,2641;
  app_MIC 0,2074). RAW 0,1947 praktis setara SR terbaik (HAT 0,1913).
- **Bias bertanda berlawanan antar kamera.** Webcam: semua model Bias
  positif pada varian terbaik (+0,08 s.d. +0,22) — sistematis oversize.
  HP: semua model Bias negatif (−0,02 s.d. −0,11) — sistematis undersize.
  Ini yang membuat app_MIC (§8) tampak buruk di webcam tapi lumayan di HP.
- **LS_KONTUR selalu oversize besar**: Bias +0,41 (RAW webcam) s.d. +0,52
  (webcam SR), +0,24 (RAW HP) s.d. +0,31 (HP SR); MAE-nya = Bias-nya
  (hampir semua error positif). LS_KONTUR bukan pembanding yang kompetitif
  di set ini; ia hanya menunjukkan bahwa diameter berbasis kontur penuh
  (Kasa) mengukur lingkaran luar, bukan MIC.
- **Real-ESRGAN HP adalah pencilan**: SD grid 0,39–0,51 (model lain
  0,23–0,26) dan Bias grid −0,22 s.d. −0,30; app_MIC (SD 0,2561)
  justru menstabilkannya. Lihat §3 (IP17) dan §8.

## 3. Per resolusi / per HP — varian terbaik + MAE per model

Varian terbaik dicari per sel (grid 30 varian). Kolom app_MIC sebagai
pembanding. n per sel: webcam 44 (4 foto × 11 lubang, minus NaN);
X7 44, X3 22, IP17 44.

### 3a. Webcam 4K (n=41–44)

| Model | Varian terbaik | MAE | Bias | SD | n | app_MIC MAE / Bias |
|---|---|---|---|---|---|---|
| LDL | grid_mask5_nopara_off0 | 0,1983 | +0,0475 | 0,2528 | 43 | 0,3545 / +0,2889 |
| EDSR | grid_mask5_nopara_off10 | 0,1984 | +0,0344 | 0,2559 | 43 | 0,3564 / +0,2856 |
| HAT | grid_mask5_nopara_off10 | 0,1996 | +0,0432 | 0,2547 | 42 | 0,3550 / +0,2874 |
| RCAN | grid_mask5_nopara_off10 | 0,2014 | +0,0416 | 0,2564 | 43 | 0,3512 / +0,2835 |
| SwinIR | grid_mask5_nopara_off5 | 0,2025 | +0,0509 | 0,2573 | 41 | 0,3499 / +0,2798 |
| Real-ESRGAN | grid_mask5_para_off-5 | 0,2034 | +0,0384 | 0,2561 | 43 | 0,3642 / +0,2835 |
| BICUBIC | grid_mask3_nopara_off10 | 0,2562 | +0,0106 | 0,3563 | 44 | 0,3750 / +0,3114 |
| RAW | grid_mask3_nopara_off10 | 0,2795 | +0,1165 | 0,3162 | 44 | 0,4054 / +0,4054 |

### 3b. Webcam 2K (n=44) — resolusi terburuk, Bias sangat positif

| Model | Varian terbaik | MAE | Bias | SD | n | app_MIC MAE / Bias |
|---|---|---|---|---|---|---|
| RCAN | grid_mask3_nopara_off10 | 0,3534 | +0,3221 | 0,2609 | 44 | 0,5895 / +0,5895 |
| LDL | grid_mask3_nopara_off10 | 0,3539 | +0,3096 | 0,2754 | 44 | 0,5846 / +0,5846 |
| EDSR | grid_mask3_nopara_off10 | 0,3540 | +0,3239 | 0,2633 | 44 | 0,5882 / +0,5882 |
| SwinIR | grid_mask3_nopara_off10 | 0,3541 | +0,3222 | 0,2588 | 44 | 0,5856 / +0,5856 |
| HAT | grid_mask3_nopara_off10 | 0,3556 | +0,3231 | 0,2611 | 44 | 0,5851 / +0,5851 |
| Real-ESRGAN | grid_mask3_nopara_off10 | 0,3582 | +0,3371 | 0,2521 | 44 | 0,6179 / +0,6179 |
| BICUBIC | grid_mask3_nopara_off10 | 0,3696 | +0,3529 | 0,2433 | 44 | 0,6243 / +0,6243 |
| RAW | grid_mask3_nopara_off10 | 0,4240 | +0,4199 | 0,2591 | 44 | 0,6550 / +0,6550 |

### 3c. Webcam 1080 (n=44)

| Model | Varian terbaik | MAE | Bias | SD | n | app_MIC MAE / Bias |
|---|---|---|---|---|---|---|
| LDL | grid_mask5_nopara_off10 | 0,2162 | +0,0972 | 0,2468 | 44 | 0,3755 / +0,3680 |
| HAT | grid_mask5_nopara_off10 | 0,2165 | +0,1161 | 0,2419 | 44 | 0,3820 / +0,3751 |
| RCAN | grid_mask5_nopara_off10 | 0,2134 | +0,1096 | 0,2462 | 44 | 0,3817 / +0,3744 |
| SwinIR | grid_mask5_nopara_off10 | 0,2187 | +0,1151 | 0,2440 | 44 | 0,3779 / +0,3736 |
| EDSR | grid_mask5_nopara_off10 | 0,2208 | +0,1109 | 0,2494 | 44 | 0,3783 / +0,3741 |
| BICUBIC | grid_mask3_nopara_off10 | 0,2309 | +0,0909 | 0,2731 | 44 | 0,4064 / +0,4064 |
| Real-ESRGAN | grid_mask5_nopara_off0 | 0,2394 | +0,1179 | 0,2680 | 44 | 0,3928 / +0,3689 |
| RAW | grid_mask5_nopara_off10 | 0,2513 | +0,2419 | 0,2134 | 44 | 0,3765 / +0,3765 |

### 3d. Webcam 720 (n=44)

| Model | Varian terbaik | MAE | Bias | SD | n | app_MIC MAE / Bias |
|---|---|---|---|---|---|---|
| BICUBIC | grid_mask3_nopara_off10 | 0,2309 | +0,1225 | 0,2647 | 44 | 0,3714 / +0,3714 |
| EDSR | grid_mask5_nopara_off10 | 0,2462 | +0,1588 | 0,2534 | 44 | 0,3513 / +0,3513 |
| SwinIR | grid_mask5_nopara_off10 | 0,2508 | +0,1649 | 0,2540 | 44 | 0,3562 / +0,3562 |
| LDL | grid_mask5_nopara_off10 | 0,2530 | +0,1673 | 0,2581 | 44 | 0,3542 / +0,3542 |
| RCAN | grid_mask5_nopara_off10 | 0,2575 | +0,1737 | 0,2585 | 44 | 0,3564 / +0,3564 |
| HAT | grid_mask5_nopara_off10 | 0,2595 | +0,1744 | 0,2597 | 44 | 0,3646 / +0,3646 |
| RAW | grid_mask5_nopara_off10 | 0,2682 | +0,2389 | 0,2263 | 44 | 0,3533 / +0,3515 |
| Real-ESRGAN | grid_mask5_nopara_off10 | 0,2905 | +0,2134 | 0,2723 | 44 | 0,3972 / +0,3972 |

### 3e. HP X7 native (n=41–44)

| Model | Varian terbaik | MAE | Bias | SD | n | app_MIC MAE / Bias |
|---|---|---|---|---|---|---|
| HAT | grid_PRECISE_para_off-10 | 0,1574 | −0,0902 | 0,1894 | 44 | 0,1702 / −0,0146 |
| SwinIR | grid_PRECISE_para_off-10 | 0,1580 | −0,0753 | 0,1960 | 44 | 0,1743 / −0,0298 |
| BICUBIC | grid_PRECISE_para_off0 | 0,1603 | −0,0312 | 0,2063 | 44 | 0,1814 / +0,0103 |
| EDSR | grid_PRECISE_para_off-10 | 0,1655 | −0,0884 | 0,1950 | 44 | 0,1752 / −0,0101 |
| RCAN | grid_PRECISE_para_off-10 | 0,1655 | −0,0943 | 0,1922 | 44 | 0,1703 / −0,0204 |
| RAW | grid_PRECISE_nopara_off10 | 0,1660 | +0,0171 | 0,2112 | 44 | 0,1832 / +0,1756 |
| LDL | grid_PRECISE_para_off-10 | 0,1734 | −0,1135 | 0,1891 | 44 | 0,1783 / −0,0107 |
| Real-ESRGAN | grid_PRECISE_para_off-10 | 0,1860 | −0,1189 | 0,2005 | 41 | 0,1857 / +0,0116 |

### 3f. HP X3 native (n=22)

| Model | Varian terbaik | MAE | Bias | SD | n | app_MIC MAE / Bias |
|---|---|---|---|---|---|---|
| LDL | grid_PRECISE_nopara_off10 | 0,1806 | −0,0694 | 0,2256 | 22 | 0,1911 / +0,0256 |
| HAT | grid_PRECISE_nopara_off-5 | 0,1830 | +0,0270 | 0,2361 | 22 | 0,1909 / +0,0271 |
| SwinIR | grid_PRECISE_nopara_off-5 | 0,1831 | +0,0269 | 0,2366 | 22 | 0,1958 / +0,0349 |
| EDSR | grid_PRECISE_nopara_off-5 | 0,1834 | +0,0269 | 0,2365 | 22 | 0,1911 / +0,0269 |
| RCAN | grid_PRECISE_nopara_off-5 | 0,1834 | +0,0265 | 0,2364 | 22 | 0,1911 / +0,0266 |
| BICUBIC | grid_PRECISE_nopara_off-5 | 0,1841 | +0,0323 | 0,2369 | 22 | 0,2050 / +0,0475 |
| RAW | grid_mask5_nopara_off10 | 0,2077 | +0,0362 | 0,2583 | 22 | 0,2902 / +0,2522 |
| Real-ESRGAN | grid_PRECISE_para_off-5 | 0,2160 | −0,1683 | 0,2293 | 22 | 0,1888 / −0,0626 |

### 3g. HP IP17 native (n=44)

| Model | Varian terbaik | MAE | Bias | SD | n | app_MIC MAE / Bias |
|---|---|---|---|---|---|---|
| RAW | grid_PRECISE_para_off10 | 0,2102 | −0,0982 | 0,2642 | 44 | 0,1993 / +0,1107 |
| BICUBIC | grid_PRECISE_para_off-10 | 0,2180 | −0,1178 | 0,2617 | 44 | 0,2218 / −0,1327 |
| HAT | grid_PRECISE_para_off-10 | 0,2199 | −0,1374 | 0,2588 | 44 | 0,2336 / −0,1495 |
| EDSR | grid_PRECISE_para_off-10 | 0,2201 | −0,1389 | 0,2579 | 44 | 0,2396 / −0,1554 |
| SwinIR | grid_PRECISE_para_off-10 | 0,2203 | −0,1383 | 0,2587 | 44 | 0,2396 / −0,1556 |
| RCAN | grid_PRECISE_para_off-10 | 0,2197 | −0,1433 | 0,2556 | 44 | 0,2377 / −0,1543 |
| LDL | grid_PRECISE_para_off-10 | 0,2362 | −0,1744 | 0,2576 | 44 | 0,2351 / −0,1579 |
| Real-ESRGAN | grid_PRECISE_para_off-10 | 0,3581 | −0,3395 | 0,5404 | 44 | 0,2370 / −0,1829 |

Bacaan §3:

- **4K adalah resolusi webcam terbaik** (SR 0,198–0,203; RAW 0,2795),
  lalu 1080 (0,213–0,239), 720 (0,231–0,291), dan **2K paling buruk
  (0,353–0,424)** — tidak monoton terhadap resolusi. 2K menonjol sebagai
  anomali: Bias grid terbaiknya +0,31 s.d. +0,42 (semua model), jauh di atas
  4K (+0,01 s.d. +0,12), 1080 (+0,09 s.d. +0,24), 720 (+0,12 s.d. +0,24).
  Skala 2K (0,15189 mm/px) atau optik pada setelan itu patut dicurigai;
  bukan efek model (semua model sama-sama kena, termasuk RAW).
- **SR vs RAW per resolusi webcam**: SR menang jelas di 4K (0,198 vs
  0,2795) dan 2K (0,353 vs 0,4240), tipis di 1080 (0,213 vs 0,2513) dan
  720 (0,246 vs 0,2682). Di 720, BICUBIC (0,2309) mengalahkan semua model DL.
- **HP**: X7 terbaik (SR 0,157–0,173), X3 tengah (0,181–0,184, kecuali
  Real-ESRGAN 0,2160 dan RAW 0,2077), IP17 terburuk (0,218–0,236).
  Di X3 dan IP17, model-model SR hampir identik satu sama lain
  (X3: EDSR/HAT/RCAN/SwinIR 0,1830–0,1834; IP17: 0,2197–0,2203) —
  perbedaan antar-model < 0,001 mm, artinya di HP kecil itu yang
  membedakan adalah kamera, bukan model SR.
- **Real-ESRGAN IP17** adalah sel terburuk di HP (grid MAE 0,3581,
  Bias −0,3395, SD 0,5404) sementara app_MIC-nya 0,2370 — satu-satunya
  sel HP di mana app_MIC jauh lebih baik daripada grid terbaik.
  Di X3, app_MIC Real-ESRGAN (0,1888) juga mengalahkan grid terbaiknya
  (0,2160).

## 4. Efek marginal tiap dimensi parameter

Dua model wakil + RAW. Definisi: mask = jenis distance transform
(PRECISE / 5 / 3) pada parabola off, offset 0; parabola = on vs off
pada mask 5, offset 0; offset = −10/−5/0/+5/+10 pada mask 5, parabola off.
Baris PRECISE-offset disertakan sebagai cek konsistensi arah offset.

### 4a. EDSR, webcam pooled (n=174–175)

| Dimensi | Nilai | MAE | Bias | n |
|---|---|---|---|---|
| mask | PRECISE | 0,3584 | +0,2905 | 175 |
| mask | 5 | 0,2927 | +0,2208 | 175 |
| mask | 3 | 0,2934 | +0,0881 | 175 |
| parabola (mask 5, off 0) | off | 0,2927 | +0,2208 | 175 |
| parabola (mask 5, off 0) | on | 0,2944 | +0,2232 | 175 |
| offset (mask 5, nopara) | −10 | 0,3140 | +0,2564 | 174 |
| offset (mask 5, nopara) | −5 | 0,3045 | +0,2413 | 174 |
| offset (mask 5, nopara) | 0 | 0,2927 | +0,2208 | 175 |
| offset (mask 5, nopara) | +5 | 0,2896 | +0,2070 | 175 |
| offset (mask 5, nopara) | +10 | 0,2785 | +0,1883 | 175 |
| offset (PRECISE, nopara) | −10 | 0,3845 | +0,3345 | 174 |
| offset (PRECISE, nopara) | −5 | 0,3705 | +0,3153 | 174 |
| offset (PRECISE, nopara) | 0 | 0,3584 | +0,2905 | 175 |
| offset (PRECISE, nopara) | +5 | 0,3521 | +0,2731 | 175 |
| offset (PRECISE, nopara) | +10 | 0,3370 | +0,2523 | 175 |

### 4b. HAT, HP pooled (n=109–110)

| Dimensi | Nilai | MAE | Bias | n |
|---|---|---|---|---|
| mask | PRECISE | 0,2118 | −0,1381 | 110 |
| mask | 5 | 0,2323 | −0,1622 | 110 |
| mask | 3 | 0,3848 | −0,3498 | 110 |
| parabola (mask 5, off 0) | off | 0,2323 | −0,1622 | 110 |
| parabola (mask 5, off 0) | on | 0,2319 | −0,1614 | 110 |
| offset (mask 5, nopara) | −10 | 0,2086 | −0,1126 | 110 |
| offset (mask 5, nopara) | −5 | 0,2187 | −0,1372 | 110 |
| offset (mask 5, nopara) | 0 | 0,2323 | −0,1622 | 110 |
| offset (mask 5, nopara) | +5 | 0,2401 | −0,1840 | 109 |
| offset (mask 5, nopara) | +10 | 0,2533 | −0,2025 | 109 |
| offset (PRECISE, nopara) | −10 | 0,1914 | −0,0808 | 110 |
| offset (PRECISE, nopara) | −5 | 0,1994 | −0,1085 | 110 |
| offset (PRECISE, nopara) | 0 | 0,2118 | −0,1381 | 110 |
| offset (PRECISE, nopara) | +5 | 0,2208 | −0,1588 | 109 |
| offset (PRECISE, nopara) | +10 | 0,2343 | −0,1801 | 109 |

### 4c. RAW, webcam pooled (n=176)

| Dimensi | Nilai | MAE | Bias | n |
|---|---|---|---|---|
| mask | PRECISE | 0,4334 | +0,4294 | 176 |
| mask | 5 | 0,3572 | +0,3442 | 176 |
| mask | 3 | 0,3366 | +0,2694 | 176 |
| parabola (mask 5, off 0) | off | 0,3572 | +0,3442 | 176 |
| parabola (mask 5, off 0) | on | 0,3678 | +0,3569 | 176 |
| offset (mask 5, nopara) | −10 | 0,4013 | +0,3963 | 176 |
| offset (mask 5, nopara) | −5 | 0,3792 | +0,3717 | 176 |
| offset (mask 5, nopara) | 0 | 0,3572 | +0,3442 | 176 |
| offset (mask 5, nopara) | +5 | 0,3442 | +0,3278 | 176 |
| offset (mask 5, nopara) | +10 | 0,3304 | +0,3071 | 176 |
| offset (PRECISE, nopara) | −10 | 0,4827 | +0,4802 | 176 |
| offset (PRECISE, nopara) | −5 | 0,4571 | +0,4545 | 176 |
| offset (PRECISE, nopara) | 0 | 0,4334 | +0,4294 | 176 |
| offset (PRECISE, nopara) | +5 | 0,4114 | +0,4027 | 176 |
| offset (PRECISE, nopara) | +10 | 0,3889 | +0,3772 | 176 |

Kesimpulan §4 — **dimensi paling berpengaruh adalah mask (jenis distance
transform), lalu offset; parabola praktis tidak berpengaruh**:

- Rentang MAE antar-mask: EDSR webcam 0,0657 (PRECISE 0,3584 vs mask 5
  0,2927); HAT HP 0,1730 (mask 3 0,3848 vs PRECISE 0,2118); RAW webcam
  0,0968 (PRECISE 0,4334 vs mask 3 0,3366). Arahnya berbalik antar kamera:
  di webcam PRECISE paling buruk (Bias paling positif, +0,29 s.d. +0,43),
  di HP PRECISE paling baik; mask 3 di HP katastrofal (Bias −0,3498).
- Rentang MAE antar-offset: EDSR webcam (mask 5) 0,0355; HAT HP
  (PRECISE) 0,0429; RAW webcam (mask 5) 0,0709. Arah juga berbalik:
  webcam membaik ke offset + (threshold naik → diameter mengecil →
  mengompensasi Bias positif), HP membaik ke offset − (threshold turun →
  diameter membesar → mengompensasi Bias negatif). Konsisten di kedua
  mask (cek PRECISE-offset).
- Parabola: perubahan MAE ≤ 0,0017 (EDSR webcam +0,0017; HAT HP −0,0004)
  dan Bias ≤ 0,0024 — kecuali RAW webcam (+0,0106 MAE, +0,0127 Bias).
  Parabola bukan sumber perbedaan apa pun yang penting di laporan ini.
- Implikasi: tidak ada satu varian yang benar untuk semua kamera.
  Webcam minta mask kasar (5/3) + offset +10; HP minta PRECISE +
  offset −10. Varian grid lama (mask 5, off 0) berada di tengah-tengah
  dan bukan yang terbaik di kamera mana pun.

## 5. Perbandingan lama vs baru — varian grid lama (grid_mask5_nopara_off0)

| Kamera | Model | MAE lama | Bias lama | n lama | MAE baru | Bias baru | n baru | ΔMAE | Δn |
|---|---|---|---|---|---|---|---|---|---|
| Webcam | BICUBIC | 0,3342 | +0,3028 | 176 | 0,3342 | +0,3028 | 176 | 0,0000 | 0 |
| Webcam | EDSR | 0,2927 | +0,2208 | 175 | 0,2927 | +0,2208 | 175 | 0,0000 | 0 |
| Webcam | HAT | 0,2986 | +0,2292 | 175 | 0,2986 | +0,2292 | 175 | 0,0000 | 0 |
| Webcam | LDL | 0,2905 | +0,2100 | 175 | 0,2905 | +0,2100 | 175 | 0,0000 | 0 |
| Webcam | RAW | 0,3572 | +0,3442 | 176 | 0,3572 | +0,3442 | 176 | 0,0000 | 0 |
| Webcam | RCAN | 0,2906 | +0,2201 | 175 | 0,2906 | +0,2201 | 175 | 0,0000 | 0 |
| Webcam | Real-ESRGAN | 0,3103 | +0,2167 | 176 | 0,3103 | +0,2167 | 176 | 0,0000 | 0 |
| Webcam | SwinIR | 0,2919 | +0,2230 | 173 | 0,2919 | +0,2230 | 173 | 0,0000 | 0 |
| HP | BICUBIC | — (MISSING) | — | 0 | 0,2129 | −0,1165 | 110 | baru | +110 |
| HP | EDSR | — (MISSING) | — | 0 | 0,2309 | −0,1689 | 110 | baru | +110 |
| HP | HAT | 0,1920 | −0,1237 | 78 | 0,2323 | −0,1622 | 110 | +0,0403 | +32 |
| HP | LDL | — (tidak ada di skor lama) | — | 0 | 0,2400 | −0,1825 | 110 | baru | +110 |
| HP | RAW | 0,2144 | +0,0017 | 110 | 0,2144 | +0,0017 | 110 | 0,0000 | 0 |
| HP | RCAN | 0,2336 | −0,1676 | 110 | 0,2336 | −0,1676 | 110 | 0,0000 | 0 |
| HP | Real-ESRGAN | 0,3374 | −0,3049 | 107 | 0,3374 | −0,3049 | 107 | 0,0000 | 0 |
| HP | SwinIR | 0,2268 | −0,1617 | 110 | 0,2268 | −0,1617 | 110 | 0,0000 | 0 |

Penjelasan tiap selisih:

- **Webcam: identik persis (ΔMAE 0,0000, 8/8 model).** Bukan hanya MAE:
  dari 72.712 baris OK yang berpasangan lama–baru (semua model/varian/
  crop), hanya 4 nilai d_mm yang berbeda — semuanya HAT X3_L07 (§9).
- **HP RAW/RCAN/Real-ESRGAN/SwinIR: identik persis** pada crop yang
  sama (ΔMAE 0,0000).
- **HP BICUBIC/EDSR: cakupan baru.** Di skor lama ke-110 entri HP-nya
  berstatus MISSING (Bicubic HP tidak pernah dibuat; EDSR HP tidak
  pernah dijalankan karena host bobot resmi mati). Baru: 110/110 OK.
- **HP LDL: cakupan baru penuh.** LDL HP tidak ada sama sekali di skor
  lama (bukan MISSING — tidak ada barisnya). Baru: 110/110 OK.
- **HP HAT: ΔMAE +0,0403 murni efek komposisi cakupan baru, bukan
  perubahan skor.** Crop yang sama nilainya identik (kecuali 4 mismatch
  X3_L07 sebesar 0,0001–0,0005 mm, §9). Yang berubah hanya n: 78 → 110.
  Per HP: X3 lama n=11 (MAE 0,1469) → baru n=22 (MAE 0,2069); 11 crop
  tambahan (foto 1795253041343 + 5 lubang foto 1795253041471 yang dulu
  MISSING) MAE-nya 0,2668, Bias −0,1481. IP17 lama n=23 (MAE 0,1769) →
  baru n=44 (MAE 0,2661); 21 crop tambahan MAE-nya 0,3639, Bias −0,3125
  — jauh lebih buruk daripada 23 crop lama. Jadi HAT HP "memburuk"
  +0,0403 semata-mata karena 32 crop tambahan itu memang lebih sulit
  (foto-foto yang dulu MISSING), bukan karena adapter/skorer berubah.
- **Koreksi terhadap premis tugas:** "Real-ESRGAN X7 3 crop" sebagai
  cakupan baru TIDAK terbukti sebagai OK baru — ketiga entri
  X7_1795252271654_L03, X7_1795252271731_L03, X7_1795252271784_L03 ×
  Real-ESRGAN sudah berstatus ERROR (ALL) di skor lama dan tetap ERROR
  di skor baru (§7). Yang benar-benar baru di X7_L03 adalah 3 pasangan
  crop×model lain: BICUBIC, EDSR, LDL (NaN parsial off+5/+10, §7).

## 6. Hijau (|error| ≤ 0,05 mm)

### 6a. Webcam — per lubang (rata-rata error per lubang ≤ 0,05) dan per pengukuran

| Model | Varian terbaik | Hijau/lubang (n/11) | Hijau/pengukuran | Varian grid lama | Hijau/lubang (n/11) | Hijau/pengukuran |
|---|---|---|---|---|---|---|
| BICUBIC | grid_mask3_nopara_off10 | 3/11 | 30/176 | grid_mask5_nopara_off0 | 1/11 | 9/176 |
| Real-ESRGAN | grid_mask3_nopara_off0 | 3/11 | 24/176 | grid_mask5_nopara_off0 | 0/11 | 16/176 |
| EDSR | grid_mask5_nopara_off10 | 1/11 | 24/175 | grid_mask5_nopara_off0 | 1/11 | 21/175 |
| RAW | grid_mask3_nopara_off10 | 1/11 | 24/176 | grid_mask5_nopara_off0 | 0/11 | 10/176 |
| HAT | grid_mask5_nopara_off10 | 1/11 | 23/174 | grid_mask5_nopara_off0 | 1/11 | 20/175 |
| RCAN | grid_mask5_nopara_off10 | 0/11 | 22/175 | grid_mask5_nopara_off0 | 1/11 | 21/175 |
| SwinIR | grid_mask5_nopara_off10 | 1/11 | 20/173 | grid_mask5_nopara_off0 | 1/11 | 18/173 |
| LDL | grid_mask5_nopara_off10 | 0/11 | 19/174 | grid_mask5_nopara_off0 | 1/11 | 18/175 |

### 6b. HP — hijau per pengukuran, per HP (X7 n/44, X3 n/22, IP17 n/44)

| Model | Varian terbaik | Pooled | X7 | X3 | IP17 | Varian grid lama | Pooled | X7 | X3 | IP17 |
|---|---|---|---|---|---|---|---|---|---|---|
| BICUBIC | grid_PRECISE_nopara_off-5 | 26/110 | 12/44 | 6/22 | 8/44 | grid_mask5_nopara_off0 | 21/110 | 10/44 | 6/22 | 5/44 |
| SwinIR | grid_PRECISE_para_off-10 | 26/110 | 15/44 | 4/22 | 7/44 | grid_mask5_nopara_off0 | 16/110 | 7/44 | 5/22 | 4/44 |
| HAT | grid_PRECISE_para_off-10 | 25/110 | 14/44 | 4/22 | 7/44 | grid_mask5_nopara_off0 | 16/110 | 7/44 | 5/22 | 4/44 |
| LDL | grid_PRECISE_para_off-10 | 24/110 | 12/44 | 5/22 | 7/44 | grid_mask5_nopara_off0 | 17/110 | 7/44 | 5/22 | 5/44 |
| EDSR | grid_PRECISE_para_off-10 | 23/110 | 13/44 | 4/22 | 6/44 | grid_mask5_nopara_off0 | 17/110 | 7/44 | 5/22 | 5/44 |
| RCAN | grid_PRECISE_para_off-10 | 23/110 | 13/44 | 4/22 | 6/44 | grid_mask5_nopara_off0 | 17/110 | 7/44 | 5/22 | 5/44 |
| RAW | grid_PRECISE_nopara_off10 | 17/110 | 8/44 | 3/22 | 6/44 | grid_mask5_nopara_off0 | 15/110 | 10/44 | 4/22 | 1/44 |
| Real-ESRGAN | app_MIC | —* | —* | —* | —* | grid_mask5_nopara_off0 | 13/107 | 7/41 | 3/22 | 3/44 |
| Real-ESRGAN | grid_PRECISE_para_off-10 | 16/107 | 9/41 | 3/22 | 4/44 | (sama) | 13/107 | 7/41 | 3/22 | 3/44 |

\* app_MIC Real-ESRGAN HP (varian terbaiknya): hijau/pengukuran pooled
**19/107** (X7 11/41, X3 1/22, IP17 7/44) — lebih tinggi daripada grid
terbaiknya (16/107).

Bacaan §6: hijau tetap langka di mana-mana (toleransi ±0,05 mm jauh
lebih ketat daripada MAE ~0,2–0,3 mm). Webcam: per lubang hanya 0–3
dari 11 lubang yang hijau pada model mana pun; per pengukuran 19–30
dari ~175 (11–17%). HP: 16–26 dari 110 (15–24%) pada varian terbaik,
naik dari 13–21 pada varian grid lama. X7 menyumbang hijau terbanyak
(12–15 dari 44); IP17 paling sedikit (6–8 dari 44).

## 7. ERROR dan pola NaN

### 7a. 10 entri ERROR (varian ALL) — identik lama dan baru

Semua bernote `ValueError: segment_crop(offset=0): tidak ada komponen
lolos filter` (rute grid gagal total di offset 0, sehingga semua 38
varian gagal untuk entri itu).

| # | Crop | Model | Kamera |
|---|---|---|---|
| 1 | 4K_001057_L09 | EDSR | WEBCAM 4K |
| 2 | 4K_001057_L09 | LDL | WEBCAM 4K |
| 3 | 4K_001057_L09 | RCAN | WEBCAM 4K |
| 4 | 4K_001057_L09 | SwinIR | WEBCAM 4K |
| 5 | 4K_001057_L11 | HAT | WEBCAM 4K |
| 6 | 4K_001057_L11 | SwinIR | WEBCAM 4K |
| 7 | 4K_001104_L10 | SwinIR | WEBCAM 4K |
| 8 | X7_1795252271654_L03 | Real-ESRGAN | X7 |
| 9 | X7_1795252271731_L03 | Real-ESRGAN | X7 |
| 10 | X7_1795252271784_L03 | Real-ESRGAN | X7 |

Set ALL-ERROR ini **persis sama** di skor lama dan baru (10/10, crop ×
model × note sama). Semua 10 adalah foto/crop yang sama: L09/L11 foto
4K_001057, L10 foto 4K_001104, dan L03 (lubang GT 3,18 mm, yang
terkecil) di tiga foto X7 — pola: lubang kecil + foto bermasalah.

### 7b. 120 baris NaN per-varian (ERROR, note "nilai NaN (komponen offset tidak ditemukan)")

Di luar 10 entri ALL di atas, ada 120 baris ERROR: segmentasi offset 0
berhasil, tetapi pada offset tertentu `comp_for_crop` tidak menemukan
komponen (tidak ada komponen lolos filter pada threshold itu). Total
baris ERROR baru = 10 + 120 = 130, pada 21 pasangan crop×model dan
6 crop. app_MIC dan LS_KONTUR **tidak pernah** NaN (0 baris) — keduanya
hanya memakai offset 0 / komponen terbesar.

Pola NaN per offset (varian grid; tiap offset muncul di 6 kombinasi
mask×parabola):

| Offset | Baris NaN baru | Baris NaN lama | Keterangan |
|---|---|---|---|
| off+10 | 48 | 30 | paling sering |
| off+5 | 36 | 30 | |
| off−5 | 24 | 24 | |
| off−10 | 12 | 12 | |
| off 0 | 0 | 0 | (kegagalan off 0 = entri ALL, §7a) |
| **Total** | **120** | **96** | selisih 24 = cakupan baru X7_L03 (BICUBIC 6 + EDSR 6 + LDL 12) |

Pola NaN per crop (baris ERROR baru; lama dalam kurung):

| Crop | Baris ERROR baru (lama) | Model yang kena |
|---|---|---|
| 4K_001057_L09 | 16 (16) | EDSR ALL 1 + LDL ALL 1 + RCAN ALL 1 + SwinIR ALL 1 + HAT 12 (off ±5/±10) |
| 4K_001057_L11 | 32 (32) | HAT ALL 1 + SwinIR ALL 1 + EDSR 12 (off ±5/±10) + LDL 18 (off ±5/±10/+5) |
| 4K_001104_L10 | 19 (19) | SwinIR ALL 1 + LDL 12 (off ±5/+5/+10) + Real-ESRGAN 6 (off −5) |
| X7_1795252271654_L03 | 1 (1) | Real-ESRGAN ALL |
| X7_1795252271731_L03 | 1 (1) | Real-ESRGAN ALL |
| X7_1795252271784_L03 | 61 (37) | Real-ESRGAN ALL 1 + HAT/RCAN/SwinIR 12 tiap-tiap (off +5/+10) + BICUBIC/EDSR/LDL baru 6/6/12 (off +5/+10) |

Pola yang konsisten: **NaN hanya terjadi pada offset jauh dari 0, dan
hampir selalu di sisi yang "salah" untuk kamera itu** — webcam 4K:
off −5/−10 dan +5/+10 (ambang terlalu rendah/tinggi membuat komponen
lubang hilang atau pecah); X7_L03: hanya off +5/+10 (ambang naik →
komponen L03 yang kecil menghilang). Tidak ada NaN pada varian pick_*,
karena `pick_stagnan` melewati nilai NaN dan jatuh ke default off 0.

Perbandingan set ERROR lama vs baru: **old-only = kosong** (tidak ada
pasangan crop×model yang ERROR di lama tapi tidak di baru); **new-only
= 3 pasangan** (X7_1795252271784_L03 × BICUBIC, EDSR, LDL) — ketiganya
adalah cakupan baru HP yang tidak ada di skor lama, bukan regresi.

## 8. DIAGNOSIS ANOMALI app_MIC (eksperimen, bukan tebakan)

### 8a. Angkanya dulu — app_MIC vs varian grid terbaik, per kamera/resolusi

| Kamera / resolusi | Model | Grid terbaik: MAE / Bias | app_MIC: MAE / Bias | Selisih MAE (app − grid) |
|---|---|---|---|---|
| Webcam pooled | EDSR | 0,2785 / +0,1883 | 0,4189 / +0,4005 | +0,1404 |
| Webcam pooled | RAW | 0,3151 / +0,2237 | 0,4476 / +0,4471 | +0,1325 |
| Webcam 4K | EDSR | 0,1984 / +0,0344 | 0,3564 / +0,2856 | +0,1580 |
| Webcam 4K | RAW | 0,2795 / +0,1165 | 0,4054 / +0,4054 | +0,1259 |
| Webcam 2K | EDSR | 0,3540 / +0,3239 | 0,5882 / +0,5882 | +0,2342 |
| Webcam 2K | RAW | 0,4240 / +0,4199 | 0,6550 / +0,6550 | +0,2310 |
| Webcam 1080 | EDSR | 0,2208 / +0,1109 | 0,3783 / +0,3741 | +0,1575 |
| Webcam 720 | EDSR | 0,2462 / +0,1588 | 0,3513 / +0,3513 | +0,1051 |
| X7 | EDSR | 0,1655 / −0,0884 | 0,1752 / −0,0101 | +0,0097 |
| X7 | RAW | 0,1660 / +0,0171 | 0,1832 / +0,1756 | +0,0172 |
| X3 | EDSR | 0,1834 / +0,0269 | 0,1911 / +0,0269 | +0,0077 |
| X3 | RAW | 0,2077 / +0,0362 | 0,2902 / +0,2522 | +0,0825 |
| IP17 | EDSR | 0,2201 / −0,1389 | 0,2396 / −0,1554 | +0,0195 |
| IP17 | RAW | 0,2102 / −0,0982 | 0,1993 / +0,1107 | −0,0109 |

Anomali itu nyata dan sistematis di webcam (app selalu lebih buruk
+0,11 s.d. +0,23 MAE, Bias +0,29 s.d. +0,66), tetapi di HP app hanya
selisih +0,01 s.d. +0,02 MAE dari grid terbaik — kecuali RAW X3/IP17
yang justru memburuk (+0,08 MAE; Bias +0,25/+0,11 vs grid +0,04/−0,10).

### 8b. Selisih berpasangan app_MIC − grid (seluruh CSV, bukan hanya sampel)

Δ = error(app_MIC) − error(grid_PRECISE_nopara_off0), per pasangan
crop×model (n=2.278 pasangan):

| Kelompok | Δ rata-rata (mm) | mean\|Δ\| | % pasangan \|Δ\|>0,05 |
|---|---|---|---|
| Webcam, semua model | +0,0893 | 0,0905 | 27,2% |
| Webcam EDSR / HAT / RCAN / LDL / SwinIR | +0,099 s.d. +0,125 | ~0,11 | 31–39% |
| Webcam Real-ESRGAN | +0,1225 | 0,1228 | 34,1% |
| Webcam BICUBIC | +0,0237 | 0,0255 | 8,5% |
| Webcam RAW | +0,0177 | 0,0242 | 5,7% |
| X7, semua model | +0,1211 | 0,1212 | 48,7% |
| X3, semua model | +0,0627 | 0,0634 | 23,9% |
| IP17, semua model | +0,0850 | 0,0850 | 27,6% |
| HP Real-ESRGAN | +0,22 s.d. +0,23 | ~0,23 | 55–64% |

Δ **hampir selalu positif**: 2.236/2.278 pasangan (98,2%) Δ ≥ 0;
hanya 42 pasangan negatif (terkecil −0,20 mm). Rentang Δ −0,20 s.d.
+3,76 mm (ujung +3,76 mm adalah crop Real-ESRGAN HP tempat grid
PRECISE runtuh sangat negatif sementara app tidak). Per resolusi,
Δ EDSR: 4K +0,1828; 1080 +0,1268; 720 +0,1151; **2K hanya +0,0167**.
Jadi Δ itu sendiri bukan "efek webcam" — Δ di X7 SR (+0,12 s.d. +0,15)
sama besarnya dengan di webcam SR. Yang membuat pooled webcam tampak
jauh lebih buruk adalah §8d (Bias dasar berlawanan tanda).

### 8c. Eksperimen segmentasi (16 crop × 2 model = 28 run)

Sampel: per resolusi webcam 2 crop (RAW app error median + maksimum),
per HP 2 crop per kamera (X7/X3/IP17). Model: RAW (factor 1) dan EDSR
(factor 4). Metode: jalankan kedua rute dengan instrumentasi —
rute grid `segment_crop` + `comp_for_crop` (offset 0) dari
`core/stage4_battery.py`, rute app `measure_hole_mic` /
`maximum_inscribed_circle` dari `core/mic.py` — lalu bandingkan
komponen terpilih (luas, circularity, jarak centroid ke pusat ROI,
IoU kedua mask) dan diameter px. Python: `sr-app/.venv` (OpenCV 5.0.0;
satu-satunya penyesuaian eksperimen: kontur float64 di-cast ke float32
untuk `arcLength` di OpenCV 5 — kode repo tidak diubah).

Hasil ringkas (d_grid = MIC PRECISE nopara off 0; d_app = app_MIC;
diameter dalam mm; IoU = iris kedua mask):

| Crop | Model | d_grid (mm) | d_app (mm) | Δ (mm) | IoU mask | Luas grid / app (px) | Circ grid / app |
|---|---|---|---|---|---|---|---|
| 4K_001110_L06 | RAW | 7,3994 | 7,4045 | +0,0051 | 1,000 | 4379 / 4379 | 0,912 / 0,912 |
| 4K_001110_L06 | EDSR | 7,0451 | 7,3810 | **+0,3359** | 0,999 | 70145 / 70199 | 0,843 / 0,850 |
| 4K_001057_L08 | RAW | 11,1133 | 11,1153 | +0,0020 | 1,000 | 9647 / 9647 | 0,913 / 0,913 |
| 4K_001057_L08 | EDSR | 10,7559 | 11,0736 | **+0,3177** | 0,999 | 153963 / 154073 | 0,793 / 0,828 |
| 2K_000538_L05 | RAW | 13,6838 | 13,6823 | −0,0015 | 1,000 | 6493 / 6493 | 0,917 / 0,917 |
| 2K_000538_L05 | EDSR | 13,6317 | 13,6477 | +0,0160 | 1,000 | 103157 / 103184 | 0,882 / 0,886 |
| 2K_000548_L08 | RAW | 11,3006 | 11,3112 | +0,0106 | 1,000 | 4459 / 4459 | 0,918 / 0,918 |
| 2K_000548_L08 | EDSR | 11,2524 | 11,2535 | +0,0011 | 1,000 | 70176 / 70192 | 0,886 / 0,889 |
| 1080_235520_L02 | RAW | 15,6699 | 15,6719 | +0,0020 | 1,000 | 4787 / 4787 | 0,925 / 0,925 |
| 1080_235520_L02 | EDSR | 15,2483 | 15,5993 | **+0,3510** | 0,999 | 76354 / 76367 | 0,893 / 0,894 |
| 1080_235527_L09 | RAW | 5,6046 | 5,6087 | +0,0041 | 1,000 | 621 / 621 | 0,937 / 0,937 |
| 1080_235527_L09 | EDSR | 5,3918 | 5,5189 | **+0,1271** | 0,999 | 9782 / 9789 | 0,870 / 0,900 |
| 720_235320_L05 | RAW | 13,3334 | 13,3851 | +0,0517 | 1,000 | 1569 / 1569 | 0,942 / 0,942 |
| 720_235320_L05 | EDSR | 13,4733 | 13,4999 | +0,0266 | 1,000 | 25107 / 25115 | 0,892 / 0,895 |
| 720_235338_L09 | RAW | 5,6058 | 5,6210 | +0,0152 | 1,000 | 278 / 278 | 0,980 / 0,980 |
| 720_235338_L09 | EDSR | 5,4804 | 5,4948 | +0,0144 | 1,000 | 4367 / 4371 | 0,870 / 0,881 |
| X7_1795252271471_L06 | RAW | 7,2123 | 7,2171 | +0,0048 | 1,000 | 2959 / 2959 | 0,926 / 0,926 |
| X7_1795252271471_L06 | EDSR | 6,9763 | 7,0830 | **+0,1067** | 0,997 | 47303 / 47458 | 0,873 / 0,878 |
| X7_1795252271731_L08 | RAW | 10,7816 | 10,7937 | +0,0121 | 1,000 | 6389 / 6389 | 0,913 / 0,913 |
| X7_1795252271731_L08 | EDSR | 10,5184 | 10,5220 | +0,0036 | 1,000 | 102261 / 102293 | 0,881 / 0,893 |
| X3_1795253041471_L04 | RAW | 6,4203 | 6,4247 | +0,0044 | 1,000 | 10609 / 10609 | 0,916 / 0,916 |
| X3_1795253041471_L04 | EDSR | 6,1113 | 6,1145 | +0,0032 | 1,000 | 169550 / 169605 | 0,884 / 0,886 |
| X3_1795253041471_L09 | RAW | 5,1955 | 5,4736 | **+0,2781** | 0,998 | 7681 / 7697 | 0,913 / 0,914 |
| X3_1795253041471_L09 | EDSR | 5,1649 | 5,1650 | +0,0001 | 1,000 | 122680 / 122684 | 0,888 / 0,888 |
| IP17_1795257144933_L05 | RAW | 12,9224 | 13,2252 | **+0,3028** | 0,999 | 30691 / 30707 | 0,904 / 0,904 |
| IP17_1795257144933_L05 | EDSR | 12,8213 | 12,8613 | +0,0400 | 1,000 | 490077 / 490151 | 0,889 / 0,889 |
| IP17_1795257144834_L08 | RAW | 10,4676 | 10,8323 | **+0,3647** | 0,999 | 20601 / 20610 | 0,907 / 0,908 |
| IP17_1795257144834_L08 | EDSR | 10,4320 | 10,4424 | +0,0104 | 1,000 | 328951 / 329087 | 0,888 / 0,890 |

Temuan eksperimen (28/28 run):

1. **Kedua rute memilih komponen yang SAMA.** IoU mask 0,997–1,000 di
   semua 28 run; luas app hanya 0–155 px lebih besar dari luas grid
   (≤0,33%); circularity praktis sama. Hipotesis "app salah pilih
   komponen (tetangga / background)" **GUGUR** — dibuktikan data, bukan
   ditebak. Rute grid memang punya lebih banyak komponen kandidat yang
   lolos filter di beberapa crop (mis. 2K_000538: grid 2 vs app 4
   komponen ≥30 px), tetapi komponen terpilihnya sama.
2. **Logika invert di app tidak pernah terpicu.** Piksel pusat ROI
   = 255 (terang) di semua 28 run; `inverted=False` di semua run.
   Otsu kedua rute sama (mis. 4K EDSR 122 vs RAW 120).
3. **Jarak centroid komponen terpilih ke pusat ROI kecil di kedua rute**
   (RAW 0,3–1,1 px; EDSR 3,4–6,7 px dalam domain crop — setara
   0,9–1,7 px native), jadi kriteria "terdekat pusat" vs "terbesar"
   tidak membedakan apa pun di sampel ini.

### 8d. Dekomposisi: parabola vs morph close (bukti penyebabnya)

Pada mask grid yang sama, hitung diameter untuk 4 kombinasi:
G = PRECISE nopara; G+para; close(G) = mask setelah morph close 5×5
(elips) lalu PRECISE nopara; close+para (= app, karena komponennya sama).

| Crop | Model | G → G+para (mm) | G → close (mm) | G → close+para = app (mm) | Piksel ditambah close |
|---|---|---|---|---|---|
| 4K_001110_L06 | RAW | +0,0054 | 0,0000 | +0,0054 | 0 |
| 4K_001110_L06 | EDSR | +0,0016 | **+0,3354** | +0,3359 | 54 |
| 4K_001057_L08 | RAW | +0,0023 | 0,0000 | +0,0023 | 0 |
| 4K_001057_L08 | EDSR | +0,0001 | **+0,3161** | +0,3177 | 110 |
| 2K_000538_L05 | RAW | +0,0096 | 0,0000 | +0,0096 | 0 |
| 2K_000538_L05 | EDSR | +0,0043 | +0,0102 | +0,0159 | 27 |
| 2K_000548_L08 | RAW | +0,0102 | 0,0000 | +0,0102 | 0 |
| 2K_000548_L08 | EDSR | +0,0001 | 0,0000 | +0,0009 | 16 |
| 1080_235520_L02 | RAW | +0,0030 | 0,0000 | +0,0030 | 0 |
| 1080_235520_L02 | EDSR | +0,0015 | **+0,3503** | +0,3510 | 13 |
| 1080_235527_L09 | RAW | +0,0024 | 0,0000 | +0,0024 | 0 |
| 1080_235527_L09 | EDSR | +0,0004 | **+0,1204** | +0,1269 | 7 |
| 720_235320_L05 | RAW | +0,0507 | 0,0000 | +0,0507 | 0 |
| 720_235320_L05 | EDSR | +0,0001 | +0,0266 | +0,0267 | 8 |
| 720_235338_L09 | RAW | +0,0169 | 0,0000 | +0,0169 | 0 |
| 720_235338_L09 | EDSR | +0,0050 | +0,0105 | +0,0146 | 4 |
| X7_1795252271471_L06 | RAW | +0,0059 | 0,0000 | +0,0059 | 0 |
| X7_1795252271471_L06 | EDSR | +0,0009 | **+0,1039** | +0,1068 | 155 |
| X7_1795252271731_L08 | RAW | +0,0123 | 0,0000 | +0,0123 | 0 |
| X7_1795252271731_L08 | EDSR | +0,0035 | 0,0000 | +0,0035 | 32 |
| X3_1795253041471_L04 | RAW | +0,0047 | 0,0000 | +0,0047 | 0 |
| X3_1795253041471_L04 | EDSR | +0,0001 | +0,0032 | +0,0032 | 55 |
| X3_1795253041471_L09 | RAW | +0,0006 | **+0,2723** | +0,2785 | 16 |
| X3_1795253041471_L09 | EDSR | +0,0001 | 0,0000 | +0,0001 | 4 |
| IP17_1795257144933_L05 | RAW | +0,0050 | **+0,2979** | +0,3026 | 16 |
| IP17_1795257144933_L05 | EDSR | +0,0002 | +0,0397 | +0,0399 | 74 |
| IP17_1795257144834_L08 | RAW | +0,0016 | **+0,3598** | +0,3644 | 9 |
| IP17_1795257144834_L08 | EDSR | +0,0001 | +0,0103 | +0,0104 | 136 |

Angka app yang dipakai laporan adalah dari §8c / CSV (terverifikasi
sama dengan `measure_hole_mic` langsung: d_px direct = d_px app di
28/28 run).

Kesimpulan dekomposisi — **penyebabnya adalah morph close 5×5, bukan
parabola dan bukan pemilihan komponen**:

- Parabola menambah ≤ +0,017 mm (kebanyakan +0,000–0,006 mm; satu
  perkecualian RAW kecil 720_235320_L05: +0,0507 mm). Dapat diabaikan.
- Close menambah 0,0000 mm pada 11 dari 14 crop RAW (close tidak
  menambah satu piksel pun — siluet RAW mulus pada skala 5 px), tetapi
  menambah +0,10 s.d. +0,35 mm pada crop SR yang kena — dengan hanya
  4–155 piksel tambahan (≤0,33% luas). Piksel tambahan itu tersebar di
  sepanjang busur rim dan jarak terdekatnya ke pusat MIC ≈ jari-jari
  MIC lama (mis. 139,5 px pada radius 139,46 px) — artinya mereka
  mengisi **takik/celah gelap sempit di tepi siluet, tepat pada radius
  yang membatasi lingkaran dalam**.
- Profil gray sepanjang jari-jari dari pusat MIC (4K_001110_L06 EDSR):
  r=131–137 gray 242–251 (terang), r=138: 138, **r=139: 69, r=140–141:
  82** (lembah gelap 1–4 px), r≥142: 124–217 (terang kembali, lalu
  pelat gelap). Lembah gelap itu persis di radius MIC lama 139,46 px —
  dialah pembatasnya. Pola sama di 1080_235520_L02 (lembah 65–116 di
  r=150–152 vs radius 151,16 px) dan X7_1795252271471_L06 (lembah 47–72
  di r=114–117 vs radius 115,43 px). Ini adalah **undershoot tepi
  (edge ringing) hasil upscaling SR**: di lokasi piksel tambahan itu,
  gray SR rata-rata 85–94 (di bawah Otsu 122–129), sementara di crop
  RAW yang sama lokasinya gray rata-rata 134–156 dan 83–97% pikselnya
  terang dalam biner RAW — jadi lembah gelap itu **diciptakan SR**,
  bukan fitur tepi yang sudah ada di RAW. Close 5×5 menjembatani lembah
  selebar ≤2 px itu, menghilangkan pembatas, dan MIC melonjak ke
  pembatas berikutnya (tepi pelat yang sebenarnya).
- Kenapa RAW HP kadang kena juga (+0,27–0,36 mm pada 3 dari 14 crop
  RAW: X3 L09, IP17 L05, IP17 L08)? Pada crop RAW besar (300–600 px)
  itu pun ada takik gelap sempit di rim (16, 16, 9 px tambahan) —
  kemungkinan goresan/ketidakteraturan tepi asli yang terekam tajam
  oleh kamera HP. Pada RAW webcam (58–344 px) takik seperti itu tidak
  ada (close +0 px di 11/14 crop RAW) — resolusi native-nya terlalu
  kasar untuk menampilkan takik 1–2 px native.

### 8e. Kenapa webcam tampak jauh lebih buruk, HP tidak — jawabannya dua lapis

1. **Δ close satu arah positif, besarnya mirip di kedua kamera.**
   Δ(app − grid PRECISE off0) rata-rata +0,089 mm (webcam) vs
   +0,063 s.d. +0,121 mm (HP per kamera); pada model SR +0,10–0,13
   (webcam) vs +0,12–0,15 (X7 SR) dan +0,04–0,06 (X3/IP17 SR).
   Jadi close bukan "bug webcam".
2. **Bias dasar grid berlawanan tanda.** Grid terbaik webcam sudah
   oversize (Bias +0,08 s.d. +0,22; pada PRECISE off0 +0,29 s.d.
   +0,43) sehingga +Δ menumpuk: app Bias +0,40, MAE 0,42. Grid
   terbaik HP undersize (Bias −0,02 s.d. −0,17) sehingga +Δ yang sama
   justru **mengompensasi** sebagian Bias negatif: app Bias −0,06,
   MAE 0,20 — bahkan mengalahkan grid_mask5_off0 (MAE HP 0,21–0,34).
   Anomali ini diperparah 2K: Bias dasar grid 2K +0,32 s.d. +0,42
   adalah yang terbesar di semua sel, sehingga app 2K mencapai Bias
   +0,59 s.d. +0,66 — penyumbang terbesar MAE pooled webcam app_MIC.

**Jawaban diagnosis (ringkas):** app_MIC dan rute grid memilih komponen
yang sama di semua 28 crop sampel (IoU 0,997–1,000), dan parabola hanya
menyumbang ≤0,017 mm — penyebab anomali adalah **morph close 5×5 di
`segment_hole_mask`**, yang menutup lembah gelap sempit (undershoot
ringing SR, 1–4 px) tepat di tepi lubang yang membatasi MIC grid,
sehingga diameter app melonjak +0,10 s.d. +0,35 mm per crop SR yang kena
(Δ pooled +0,089 mm webcam, +0,063–0,121 mm HP; 98,2% pasangan Δ ≥ 0).
Di webcam Δ ini menumpuk di atas Bias grid yang sudah positif (+0,19
s.d. +0,30) menjadi app Bias +0,40 / MAE 0,42, sementara di HP Δ yang
sama mengompensasi Bias grid yang negatif (−0,08 s.d. −0,16) menjadi app
Bias −0,06 / MAE 0,20. Implikasi: app_MIC apa adanya (close 5×5)
mengukur sistematis terlalu besar pada citra SR; menghilangkan atau
melemahkan close akan mendekatkan app ke grid PRECISE — tetapi grid
PRECISE sendiri bukan varian terbaik di webcam (mask 5/off+10 lebih
baik), jadi perbaikan app yang benar adalah menyamakan rute segmentasi
app dengan varian grid terbaik per kamera, bukan sekadar mematikan close.

## 9. Catatan HAT X3_L07 — konfirmasi 4 mismatch

Crop `X3_1795253041471_L07` (GT 10,24 mm), model HAT: 4 nilai d_mm
berbeda antara skor lama dan baru; 34 nilai lainnya identik.

| Varian | d_mm lama | d_mm baru | Δ (mm) |
|---|---|---|---|
| grid_PRECISE_nopara_off-5 | 10,1419 | 10,1424 | +0,0005 |
| grid_PRECISE_para_off-10 | 10,1555 | 10,1556 | +0,0001 |
| grid_PRECISE_para_off-5 | 10,1421 | 10,1426 | +0,0005 |
| grid_mask5_para_off10 | 10,1095 | 10,1096 | +0,0001 |

Bukti ini efek re-run (nondeterminisme GPU), bukan bug adapter:

- Perbandingan piksel file output HAT baru
  (`sr_out_new/hat/output/X3_1795253041471_L07.png`, 2344×2344 px)
  vs lama (`hr_test_20261121_hp/sr_out/HAT/X3_1795253041471_L07.png`):
  **max abs diff 6, mean 0,0026, 26.557 piksel berbeda dari 5.494.336**
  (0,48%) — piksel input nyaris identik, hanya berbeda tipis akibat
  re-run inference yang sama di GPU.
- Perbandingan global: dari 72.712 baris OK yang berpasangan
  lama–baru, **hanya ke-4 nilai di atas yang berbeda** (2× 0,0005 mm,
  2× 0,0001 mm); 72.708 lainnya identik sampai 4 desimal. Bila adapter
  mengubah logika ukur, perbedaannya akan sistematis di banyak crop —
  yang terjadi justru sebaliknya: satu crop, empat varian, ≤0,0005 mm.
- Keempat varian yang berubah semuanya memakai komponen offset yang
  sama (L07) — konsisten dengan pergeseran ambang 1–2 level gray pada
  segelintir piksel tepi akibat perbedaan piksel input max 6.

---

*Sumber: `scores_rerun_new.csv`, `scores_rerun_old.csv`,
`scores_summary_new.csv` (dipakai hanya sebagai cek silang; semua angka
tabel dihitung ulang dari CSV mentah). Eksperimen §8 memakai
`~/workspace/skripsi_audit/repo/core/stage4_battery.py` dan `core/mic.py`
(dibaca saja, tidak diubah) serta citra di `sr_out_new/edsr/output/`,
`mission_fullgrid/crops/`, `hr_test_20261121_hp/crops/`. Skrip hitung:
`/tmp/w6/analyze.py`, `/tmp/w6/analyze2.py`, `/tmp/w6/analyze3.py`,
`/tmp/w6/delta.py`; skrip eksperimen: `/tmp/w6/experiment.py`,
`/tmp/w6/decomp.py`, `/tmp/w6/notch.py`.*
