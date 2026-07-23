# Fashion Classification — Deep Learning Project

## 1. Pemahaman Problem

Dataset berisi sekitar 12.600 gambar produk fashion yang perlu diklasifikasikan secara **multilabel** ke dalam empat atribut sekaligus:

| Atribut | Jumlah Kelas | Contoh Nilai |
|---|---|---|
| Gender | 2 | Male, Female |
| Category | 2 | Topwear, Bottomwear |
| Colour | 5 | Blue, Black, White, Green, Red |
| Usage | 4 | Casual, Ethnic, Formal, Sports |

Setiap gambar memiliki satu label untuk masing-masing atribut, sehingga ini adalah **multi-output classification** (satu model memprediksi empat atribut sekaligus). Evaluasi dilakukan menggunakan **F1-macro** per atribut, kemudian dirata-rata.

Tantangan utama dataset ini:

- **Imbalance kelas yang parah**, terutama pada atribut `usage` (Casual mendominasi 72% data, rasio imbalance 11.43×) dan `category` (Topwear 85%, rasio 5.68×).
- **Dataset relatif kecil** (~9.695 sampel unik setelah pembersihan) untuk melatih model deep learning dari awal tanpa pretrained weights.
- Sebagian besar gambar (~98.5%) adalah *product shots* dengan latar belakang putih, sehingga model harus benar-benar belajar dari fitur garmen itu sendiri, bukan konteks sekitar.

---

## 2. Fitur yang Digunakan

Fitur yang digunakan adalah **representasi visual langsung dari piksel gambar** (raw image), tanpa feature engineering manual. Fitur ini diekstraksi secara otomatis oleh backbone CNN selama pelatihan.

Berdasarkan EDA, beberapa properti penting gambar yang memengaruhi desain pipeline:

- **Resolusi tinggi dan tidak seragam**: median 1800×2400 piksel dengan aspect ratio ~0.75 (portrait). Semua gambar di-pad ke persegi sebelum di-resize agar tidak terdistorsi.
- **Statistik warna berbeda dari ImageNet**: mean channel R/G/B = 0.8153 / 0.7966 / 0.7942, jauh lebih terang dari ImageNet (0.485 / 0.456 / 0.406). Normalisasi menggunakan statistik dataset sendiri.
- **Latar belakang putih dominan (98.5%)**: memudahkan model fokus ke garmen, namun juga berarti variasi konteks sangat rendah sehingga model harus mengandalkan tekstur dan warna garmen.
- **349 gambar duplikat terdeteksi** via MD5 hash dan dibuang sebelum pelatihan.

---

## 3. Rencana Preprocessing

Preprocessing mengikuti pipeline berikut (berdasarkan `approach_1.ipynb`):

### Pembersihan Data
1. Cari path gambar untuk setiap `id` (mendukung ekstensi `.jpg`, `.jpeg`, `.png`).
2. Hapus 4 baris yang tidak memiliki file gambar.
3. Hapus 349 gambar duplikat menggunakan MD5 hash.
4. Encode label (`gender`, `category`, `colour`, `usage`) menggunakan `LabelEncoder`.
5. Split train/val = 80/20 menggunakan `StratifiedShuffleSplit` dengan stratifikasi pada `usage` (kelas paling imbalance).

### Augmentasi Training
```
PadToSquare (pad putih agar aspect ratio terjaga)
→ Resize(224×224)
→ RandomHorizontalFlip(p=0.5)
→ RandomResizedCrop(224, scale=(0.85, 1.0))
→ ColorJitter(brightness=0.1, contrast=0.15, saturation=0.2, hue=0.05)
→ RandAugment(num_ops=2, magnitude=6)
→ ToTensor()
→ Normalize(mean=[0.8153, 0.7966, 0.7942], std=[0.2852, 0.2941, 0.2934])
```

### Preprocessing Validasi / Test
```
PadToSquare
→ Resize(256)
→ CenterCrop(224)
→ ToTensor()
→ Normalize(mean=[0.8153, 0.7966, 0.7942], std=[0.2852, 0.2941, 0.2934])
```

---

## 4. Rencana Model (approach_jay_1)

### Backbone: ConvNeXt-Tiny (dari Scratch)

Backbone yang digunakan adalah **ConvNeXt-Tiny**, arsitektur CNN modern yang terinspirasi dari Vision Transformer namun menggunakan operasi konvolusi. Model dilatih **sepenuhnya dari scratch** tanpa pretrained weights sesuai ketentuan.

Alasan memilih ConvNeXt-Tiny dibanding arsitektur lain:
- Lebih modern dan akurat dibanding EfficientNet-B0 (yang digunakan pendekatan lain) pada ImageNet benchmark.
- Menggunakan *depthwise convolution* dan *inverted bottleneck* yang efisien.
- Komponen arsitekturnya (stage + block) cocok untuk **ablation study** jika diperlukan.

### Arsitektur Multi-Head

```
Input Image (224×224×3)
       ↓
  ConvNeXt-Tiny Backbone  →  feature vector (768-dim)
       ↓
  ┌────────────────────────────────────────┐
  │  Per-attribute head (×4):             │
  │  LayerNorm → Linear(512) → GELU       │
  │  → Dropout(0.4) → Linear(n_classes)   │
  └────────────────────────────────────────┘
       ↓
  [gender logits | category logits | colour logits | usage logits]
```

### Strategi Pelatihan

| Komponen | Nilai | Alasan |
|---|---|---|
| Optimizer | AdamW | Lebih stabil dari Adam untuk model besar |
| Learning rate | 1e-3 | LR tinggi wajar untuk training from scratch |
| Weight decay | 0.05 | Regularisasi kuat karena model 28M param pada dataset ~9.7k |
| Epochs | 100 | From scratch butuh jauh lebih banyak epoch |
| Warmup | 10 epoch linear | Stabilisasi weight random sebelum full LR |
| Scheduler | Warmup + Cosine decay | Konvergensi halus |
| Early stopping | patience=15 | Kurva loss noisier saat from scratch |
| Label smoothing | 0.05 | Penalisasi ringan kelas mayoritas |
| Gradient clipping | max_norm=1.0 | Cegah exploding gradient |

### Penanganan Imbalance

Digunakan **WeightedRandomSampler** pada DataLoader training: setiap sampel diberi bobot terbalik dari frekuensi kelas `usage`-nya, sehingga kelas minoritas (Formal, Sports, Ethnic) muncul lebih sering dalam setiap batch — tanpa mengubah fungsi loss.

Pendekatan ini dipilih setelah approach_2 menunjukkan bahwa Focal Loss justru merusak performa `usage` (F1 turun dari 0.859 → 0.669).

### Inferensi: Test Time Augmentation (TTA)

Setiap gambar test diprediksi sebanyak 5 kali dengan augmentasi berbeda (center crop, horizontal flip, slight zoom, random crop, slight brightness jitter). Probabilitas softmax dari kelima prediksi dirata-rata sebelum diambil argmax-nya.

### EMA (Exponential Moving Average)

Dipertahankan salinan *shadow model* yang diperbarui sebagai rata-rata bergerak eksponensial (decay=0.999) dari weight training. Validasi dan inferensi menggunakan EMA model untuk prediksi yang lebih stabil.

---

## 5. Progress Pengerjaan (approach_jay_1)

| Tahap | Status |
|---|---|
| EDA & analisis dataset | Selesai (dari EDA.ipynb bersama) |
| Pipeline preprocessing | Selesai |
| Implementasi model ConvNeXt-Tiny from scratch | Selesai |
| Implementasi WeightedRandomSampler | Selesai |
| Implementasi EMA | Selesai |
| Loop training dengan warmup + cosine scheduler | Selesai |
| TTA inference | Selesai |
| Training & submission | Sedang berjalan |

---

## 6. Kesulitan yang Dihadapi (approach_jay_1)

**`RandomErasing` error saat training**
`T.RandomErasing` di torchvision mengharapkan input berupa tensor, bukan PIL Image. Awalnya transform ini diletakkan sebelum `T.ToTensor()`, sehingga muncul `AttributeError: 'Image' object has no attribute 'shape'`. Solusinya: pindahkan `RandomErasing` ke setelah `T.Normalize()`.

**Constraint: tidak boleh menggunakan pretrained weights**
Keputusan awal menggunakan `convnext_tiny.fb_in22k_ft_in1k` (pretrained ImageNet-22k) harus diubah setelah konfirmasi dari dosen. Ini berdampak signifikan: strategi dua fase (freeze backbone → unfreeze) menjadi tidak relevan karena backbone dengan weight random tidak menghasilkan fitur yang berguna. Pipeline diubah menjadi single-phase training dengan jumlah epoch yang jauh lebih banyak (100 epoch) dan learning rate yang lebih tinggi.

**Risiko overfitting: model besar, dataset kecil**
ConvNeXt-Tiny memiliki ~28 juta parameter, sementara dataset hanya ~9.700 sampel unik (~290 parameter per sampel). Untuk mitigasi digunakan: weight decay tinggi (0.05), dropout (0.4) di setiap head, label smoothing (0.05), dan augmentasi agresif. Efektivitasnya baru bisa dinilai setelah training selesai.

**Imbalance kelas usage (11.43×)**
Approach_2 sudah membuktikan bahwa Focal Loss memperparah masalah ini — F1 `usage` justru turun drastis. Solusi yang diambil adalah WeightedRandomSampler di level DataLoader, yang menyeimbangkan distribusi batch tanpa mengubah fungsi loss.
