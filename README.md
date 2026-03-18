<div align="center">

# 🎨 Pixortify

### *Pixel Rearrangement Image Reconstruction*

**Susun ulang pixel dari satu gambar — membentuk tampilan gambar lain.**  
Tanpa mengubah warna. Tanpa membuat pixel baru. Murni permutasi.

<br>

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey?style=for-the-badge)](https://github.com/Mikhayl-05/pixortify)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org)
[![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)](https://scipy.org)

<br>

> **"Setiap pixel dari Input 1 digunakan tepat satu kali — tidak ada yang dibuat, diubah, atau diduplikasi. Output adalah permutasi murni."**

<br>

---

</div>

## 🧠 Apa itu Pixortify?

**Pixortify** adalah implementasi sistem **Pixel Rearrangement Image Reconstruction (PRIR)** — sebuah teknik yang menyusun ulang pixel dari gambar sumber (*source*) agar secara visual menyerupai gambar target, **tanpa mengubah nilai warna satu pixel pun**.

```
Input 1 (Source)  →  [Semua pixel diambil dari sini]
Input 2 (Target)  →  [Bentuk visual yang ingin dicapai]
                             ↓
                     Matching Engine
                   (KD-Tree / Sort / Patch)
                             ↓
Output  →  Permutasi murni pixel source yang menyerupai target
```

### 🔒 Jaminan Bijeksi

Setiap pixel source digunakan **tepat satu kali** — sistem memverifikasi hal ini secara internal setelah setiap proses matching. Tidak ada pixel yang hilang, tidak ada yang dipakai dua kali.

---

## ✨ Fitur Utama

| Fitur | Deskripsi |
|-------|-----------|
| 🎯 **4 Mode Matching** | Fast, Balanced, Insane, Patch |
| 🔒 **Bijective Guarantee** | Setiap pixel source dipakai tepat 1× |
| 🖼 **Real-Time Preview** | Lihat proses pixel tersusun secara live |
| ↔ **Before/After Slider** | Bandingkan target vs output dengan drag |
| 📊 **Quality Metrics** | MSE, PSNR, SSIM + bar chart visual |
| 🚀 **GPU Support** | PyTorch CUDA & CuPy (opsional) |
| 🧵 **Multi-threading** | Parallel query hingga 16 thread CPU |
| 📐 **Aspect Ratio Aware** | Output mengikuti aspek rasio target |
| 🖥 **Dark Mode GUI** | CustomTkinter modern dark UI |
| 🛠 **CLI + Batch Mode** | Proses banyak gambar sekaligus via terminal |
| 💾 **Auto-Save** | Hasil langsung tersimpan ke folder pilihan |
| ⏹ **Cancel & Reset** | Batalkan atau mulai ulang kapan saja |

---

## 🗂 Struktur Project

```
pixortify/
│
├── main.py                  ← Entry point (GUI + CLI router)
├── cli.py                   ← CLI tool (single & batch processing)
├── requirements.txt
│
├── core/
│   ├── preprocessor.py      ← Load, resize, konversi LAB/RGB/HSV
│   ├── matcher.py           ← Matching engine (4 mode + GPU detection)
│   ├── reconstructor.py     ← Rekonstruksi gambar + MSE/PSNR/SSIM
│   └── pipeline.py          ← Orchestrator + CancelToken + frame callback
│
└── gui/
    └── app.py               ← CustomTkinter GUI lengkap
```

---

## 🚀 Instalasi

### Prasyarat
- Python **3.10** atau lebih baru
- pip

### 1. Clone repository

```bash
git clone https://github.com/Mikhayl-05/pixortify.git
cd pixortify
```

### 2. Install dependencies

**Windows / macOS:**
```bash
pip install -r requirements.txt
```

**Linux (Ubuntu/Debian):**
```bash
sudo apt install python3-tk
pip install -r requirements.txt
```

> ⚠️ `tkinter` tidak bisa diinstall via pip di Linux — harus lewat `apt` terlebih dahulu.

### 3. Jalankan

```bash
python main.py
```

---

## 🖥 Cara Pakai — GUI

```bash
python main.py
```

**Langkah-langkah:**

1. 📥 **Klik slot "Input 1"** → pilih gambar source (donor pixel)
2. 🎯 **Klik slot "Input 2"** → pilih gambar target (tujuan visual)
3. ⚙️ **Pilih mode** matching, resolusi, dan color space
4. ▶️ **Klik RUN** → proses dimulai
5. 🎬 Pantau **Real-Time Preview** sambil menunggu
6. ↔️ Drag **Before/After Slider** untuk membandingkan hasil
7. 💾 Hasil otomatis tersimpan ke folder output yang dipilih

---

## ⚙️ Mode Matching

<details>
<summary><b>⚡ Fast — Luminance Sort</b></summary>

<br>

Mengurutkan seluruh pixel source dan target berdasarkan kecerahan (luminance), lalu memetakan rank ke rank.

- **Kompleksitas:** `O(N log N)` — murni sorting
- **Kecepatan:** ⚡⚡⚡ Tercepat
- **Akurasi:** ⭐⭐ Moderate
- **Cocok untuk:** Preview cepat, resolusi sangat besar

```
src pixels sorted: [ ░░░▒▒▒▓▓▓███ ]  (gelap → terang)
tgt pixels sorted: [ ░░░▒▒▒▓▓▓███ ]  (gelap → terang)
mapping:              rank  →  rank   (bijektif by construction)
```

</details>

<details>
<summary><b>⚖️ Balanced — KD-Tree Nearest Neighbour</b></summary>

<br>

Membangun KD-Tree dari seluruh pixel source di ruang warna LAB, lalu untuk setiap pixel target mencari **k=64 kandidat terdekat**. De-duplikasi vectorised memastikan setiap pixel hanya dipakai sekali.

- **Kompleksitas:** `O(N log N)` build + `O(N log N)` query
- **Kecepatan:** ⚡⚡ Sedang
- **Akurasi:** ⭐⭐⭐⭐ Tinggi
- **Cocok untuk:** Kualitas terbaik untuk ukuran normal

</details>

<details>
<summary><b>🔥 Insane — Parallel KD-Tree</b></summary>

<br>

Identik dengan Balanced, tapi fase query dibagi ke beberapa thread CPU secara paralel. `cKDTree.query` melepas GIL Python sehingga *true parallelism* tercapai.

- **Kompleksitas:** Sama dengan Balanced
- **Kecepatan:** ⚡⚡⚡ Lebih cepat dari Balanced
- **Akurasi:** ⭐⭐⭐⭐ Sama dengan Balanced
- **Cocok untuk:** CPU multi-core, resolusi tinggi

</details>

<details>
<summary><b>🧩 Patch — Block Matching 8×8 / 16×16</b></summary>

<br>

Mencocokkan blok pixel (patch) secara keseluruhan, bukan per pixel individual. KD-Tree dibangun dari rata-rata warna tiap patch, lalu dalam setiap pasangan patch yang terpilih, pixel diurutkan berdasarkan luminance untuk bijeksi.

- **Kompleksitas:** `O(P log P)` dimana P = jumlah patch
- **Kecepatan:** ⚡⚡ Sedang
- **Akurasi:** ⭐⭐⭐ Baik secara struktural
- **Cocok untuk:** Gambar dengan tekstur kaya, efek artistik

</details>

---

## 🛠 CLI — Command Line Interface

### Single image

```bash
python main.py --src foto.jpg --tgt target.jpg
```

### Dengan opsi lengkap

```bash
python main.py --src foto.jpg --tgt target.jpg \
               --mode insane \
               --side 512 \
               --cs LAB \
               --threads 8 \
               --out hasil.png
```

### Batch processing — seluruh folder sekaligus

```bash
python main.py --batch \
               --src-dir ./input_photos/ \
               --tgt target.jpg \
               --out ./output/ \
               --mode balanced \
               --side 256
```

### Referensi semua opsi CLI

| Flag | Default | Deskripsi |
|------|---------|-----------|
| `--src` | — | Path gambar source |
| `--tgt` | — | Path gambar target *(wajib)* |
| `--out` | auto | Path output atau folder (batch) |
| `--batch` | off | Aktifkan batch mode |
| `--src-dir` | — | Folder source untuk batch mode |
| `--mode` | `balanced` | `fast` / `balanced` / `insane` / `patch` |
| `--side` | `256` | Sisi terpanjang output dalam pixel |
| `--cs` | `LAB` | Color space: `LAB` / `RGB` / `HSV` |
| `--threads` | `4` | Jumlah CPU thread untuk mode Insane |
| `--patch` | `8` | Ukuran patch: `8` atau `16` |
| `--no-eval` | off | Skip kalkulasi MSE / PSNR / SSIM |
| `--quiet` | off | Minimal terminal output |

---

## 🎨 Color Space

| Space | Keunggulan | Kapan digunakan |
|-------|------------|-----------------|
| **LAB** | Sesuai persepsi manusia; jarak Euclidean ≈ jarak visual | ✅ Default, direkomendasikan |
| **RGB** | Sederhana, konsisten secara teknis | Foto natural, konsistensi warna |
| **HSV** | Memisahkan hue dari brightness | Efek artistik, eksperimen |

---

## 📊 Metrik Kualitas

Setelah proses selesai, Pixortify otomatis menampilkan tiga metrik beserta bar chart visualnya:

| Metrik | Penjelasan | Nilai Ideal |
|--------|------------|-------------|
| **MSE** | Mean Squared Error — rata-rata kuadrat selisih tiap pixel | Rendah ↓ — `0` = identik |
| **PSNR** | Peak Signal-to-Noise Ratio dalam dB | Tinggi ↑ — `∞` = identik |
| **SSIM** | Structural Similarity Index | Mendekati `1.0` |

---

## 🚀 GPU Acceleration (Opsional)

Pixortify otomatis mendeteksi dan menggunakan GPU jika tersedia — tidak perlu konfigurasi tambahan.

**PyTorch CUDA (direkomendasikan untuk NVIDIA GPU):**
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

**CuPy (alternatif lebih ringan):**
```bash
pip install cupy-cuda12x   # untuk CUDA 12.x
pip install cupy-cuda11x   # untuk CUDA 11.x
```

> Tanpa GPU, Pixortify tetap berjalan penuh di CPU menggunakan NumPy + SciPy.

---

## ⏱ Estimasi Performa

| Resolusi | Total Pixel | Fast | Balanced | Insane (4-core) |
|----------|-------------|------|----------|-----------------|
| 128 × 128 | 16K | ~0.05s | ~0.3s | ~0.2s |
| 256 × 256 | 65K | ~0.2s | ~2s | ~1s |
| 400 × 400 | 160K | ~0.5s | ~10s | ~5s |
| 512 × 512 | 262K | ~0.8s | ~22s | ~10s |

*Diukur pada CPU Intel Core i5 generasi ke-12. GPU bisa 5–10× lebih cepat.*

---

## 📦 Dependencies Lengkap

```
# Wajib
numpy>=1.24.0          # Array processing & vectorised operations
Pillow>=9.5.0          # Image I/O, resize, format conversion
scipy>=1.10.0          # cKDTree untuk spatial nearest-neighbour
customtkinter>=5.2.0   # Dark-mode GUI (wraps tkinter)

# Opsional — GPU
torch>=2.0.0           # PyTorch CUDA acceleration
cupy-cuda12x>=12.0     # CuPy CUDA acceleration
```

> Semua library stdlib Python (`threading`, `argparse`, `tkinter`, dll.) sudah bundled — tidak perlu diinstall.

---

## 🔬 Cara Kerja (Detail)

```
┌─────────────────────────────────────────────────────┐
│  1. LOAD & RESIZE                                   │
│     Kedua gambar di-resize ke ukuran kerja yang     │
│     sama, menjaga aspek rasio dari gambar target.   │
└──────────────────────┬──────────────────────────────┘
                       ↓
┌─────────────────────────────────────────────────────┐
│  2. KONVERSI WARNA                                  │
│     Pixel dikonversi ke LAB color space untuk       │
│     matching yang lebih akurat secara perseptual.   │
└──────────────────────┬──────────────────────────────┘
                       ↓
┌─────────────────────────────────────────────────────┐
│  3. FLATTEN                                         │
│     Gambar 2D (H × W × 3) diratakan menjadi        │
│     array 1D (N × 3) berisi semua pixel.            │
└──────────────────────┬──────────────────────────────┘
                       ↓
┌─────────────────────────────────────────────────────┐
│  4. MATCHING ENGINE                                 │
│     Untuk setiap pixel target, cari pixel source   │
│     paling mirip (Euclidean distance di LAB).       │
│     Setiap pixel source hanya dipilih SATU KALI.   │
└──────────────────────┬──────────────────────────────┘
                       ↓
┌─────────────────────────────────────────────────────┐
│  5. VERIFIKASI BIJEKSI                              │
│     assert len(np.unique(indices)) == N             │
│     → semua pixel terpakai tepat 1×                 │
└──────────────────────┬──────────────────────────────┘
                       ↓
┌─────────────────────────────────────────────────────┐
│  6. REKONSTRUKSI                                    │
│     Array 1D yang sudah di-reorder dibentuk         │
│     kembali menjadi gambar 2D seukuran target.      │
└─────────────────────────────────────────────────────┘
```

---

## 📁 Format File yang Didukung

| Format | Read | Write |
|--------|------|-------|
| PNG | ✅ | ✅ |
| JPEG / JPG | ✅ | ✅ |
| BMP | ✅ | ✅ |
| WebP | ✅ | ✅ |
| TIFF | ✅ | ✅ |
| GIF | ✅ | ❌ |

---

## 🤝 Kontribusi

Pull request dan issue sangat disambut! Beberapa ide untuk pengembangan selanjutnya:

- [ ] Export comparison report (PDF)
- [ ] Video mode — pixel rearrangement frame-by-frame
- [ ] Web interface (Flask / Gradio)
- [ ] Preset profiles (artistic, photo-realistic, abstract)
- [ ] Progress export sebagai GIF animasi
- [ ] Support untuk gambar transparan (RGBA)

---

## 📜 Lisensi

Didistribusikan di bawah **MIT License** — bebas digunakan, dimodifikasi, dan didistribusikan untuk keperluan apapun.

Lihat file [`LICENSE`](LICENSE) untuk detail lengkap.

---

<div align="center">

## 👤 Author

**Mikhayl**

[![GitHub](https://img.shields.io/badge/GitHub-Mikhayl--05-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Mikhayl-05)
[![Instagram](https://img.shields.io/badge/Instagram-@mhmyl__-E4405F?style=for-the-badge&logo=instagram&logoColor=white)](https://instagram.com/mhmyl_)

<br>

*Dibuat dengan ❤️ dan banyak piksel yang disusun ulang*

<br>

---

⭐ **Kalau project ini berguna atau menarik, jangan lupa kasih bintang di GitHub!** ⭐

</div>
