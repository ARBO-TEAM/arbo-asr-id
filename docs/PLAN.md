# Technical Plan: Fine-Tuning Cactus Whistle (16.9 MB) untuk Bilingual ASR (Indonesia + Inggris)

Dokumen ini merancang pipeline adaptasi model [Cactus-Compute/whistle](https://huggingface.co/Cactus-Compute/whistle) (`checkpoints/whistle.safetensors`) agar mendukung transkripsi Bahasa Indonesia secara presisi tanpa mengorbankan performa Bahasa Inggris bawaan (*catastrophic forgetting*), menggunakan GPU RTX 5060 Ti 16GB dan target deployment CPU/Edge (Jetson Orin Nano / WebAssembly / C++).

---

## 1. Analisis Arsitektur Whistle & Strategi Adaptasi

Berdasarkan spesifikasi teknis di [Whistle Architecture](https://cactuscompute.com/blog/whistle#the-model), model ini memiliki karakteristik spesifik yang menentukan strategi *fine-tuning*:

* **Front-End & Encoder:** Menerima audio 16 kHz mono -> 80 log-mel bins -> Convolutional stem (3x halving menjadi 375 frame per 30 detik) -> 8 blok *Simple Attention* (Macaron Monarch Hadamard MLP + Conv kernel 9).
* **Decoder:** 8 blok *Laddered Simple Attention* (width 512, GQA 8q:2kv) dengan *Engram lookups* di layer 3 dan 7 (18.432 slot) serta *Gated Cross-Attention* ke encoder.
* **Vocabulary & Language Tokens:** Memiliki **8.192 subword pieces + 7 language tokens** (`en`, `de`, `fr`, `es`, `it`, `nl`, `pl`).

### Strategi "Token Hijacking" (Tanpa Merombak Struktur Tensor)
Mengubah ukuran matriks embedding dari 8.199 menjadi 8.200 akan merusak kompatibilitas binary compiler `.cact` pada engine C++ Cactus. Solusi paling bersih:
1. **Repurpose Language Token:** Ambil alih salah satu token bahasa Eropa yang tidak digunakan (misal: `nl` / Belanda atau `pl` / Polandia) dan petakan ulang sebagai penanda **Bahasa Indonesia (`id`)**.
2. **Subword Utilization:** Karena Bahasa Indonesia menggunakan alfabet Latin murni tanpa diakritik rumit, 8.192 subword token bawaan sudah mencakup karakter dan suku kata dasar untuk membentuk kata Bahasa Indonesia.
3. **Keyword Biasing (Runtime Boost):** Manfaatkan fitur *Aho-Corasick automaton* bawaan Whistle saat inferensi untuk mendongkrak akurasi istilah lokal/teknis Indonesia.

---

## 2. Kurasi Dataset & Rasio Mixing (Anti-Forgetting)

Untuk menjaga akurasi Bahasa Inggris tetap tajam sekaligus mengajarkan akustik dan morfologi Bahasa Indonesia, gunakan rasio pencampuran **75% Indonesia : 25% Inggris**.

### A. Dataset Bahasa Indonesia (Target Utama - 75%)
1. **Mozilla Common Voice ID (v17.0 / Terbaru):**
   * *Peran:* Fondasi pengenalan suara multi-aksen dan berbagai kualitas mikrofon.
   * *Estimasi Volume:* ~30–50 jam subset *validated* bersih.
2. **Google FLEURS (`id_id`):**
   * *Peran:* Kalimat formal, bacaan berita, dan struktur tata bahasa baku.
   * *Estimasi Volume:* ~10–12 jam.
3. **TITML-IDN / INDOSPEECH (Opsional Tambahan):**
   * *Peran:* Fonetik Bahasa Indonesia yang seimbang untuk memperkaya transisi antar suku kata.
4. **Custom Domain Audio / Code-Switching (Opsional):**
   * *Peran:* Rekaman percakapan sehari-hari yang mencampur istilah Inggris di tengah kalimat Indonesia (misal: *"tolong deploy servernya sekarang"*).

### B. Dataset Bahasa Inggris (Anchor / Replay Buffer - 25%)
1. **LibriSpeech (`train-clean-100` subset):**
   * *Peran:* Menjaga stabilitas bobot *Encoder* dan *Gated Cross-Attention* pada pengucapan bahasa Inggris standar.
   * *Estimasi Volume:* Ambil sampel acak **15–20 jam** saja.
2. **Mozilla Common Voice EN / FLEURS (`en_us`):**
   * *Peran:* Menjaga ketahanan model terhadap *noise* dan aksen non-native pada Bahasa Inggris.
   * *Estimasi Volume:* **5 jam**.

---

## 3. Pipeline Preprocessing Data

Semua audio harus diseragamkan agar sesuai dengan *front-end* Whistle sebelum masuk ke *training loop*:
* **Format Audio:** 16.000 Hz, 1 Channel (Mono), PCM 16-bit.
* **Durasi Chunk:** Maksimal 30 detik (480.000 sampel). Potong atau filter audio yang berada di bawah 0.5 detik atau di atas 30 detik.
* **Normalisasi Teks:**
  * Terapkan *Whisper-style text normalizer* atau pertahankan huruf kapital dan tanda baca dasar jika ingin output berformat rapi.
  * Bersihkan tag non-verbal (seperti `[tertawa]`, `[musik]`).
* **Penugasan Token Bahasa:**
  * Setiap sampel Indonesia diberi prefix token bahasa yang diambil alih (misal `<|pl|>` yang diperlakukan sebagai `<|id|>`).
  * Setiap sampel Inggris tetap menggunakan token `<|en|>`.

---

## 4. Tahapan Training (Two-Stage Fine-Tuning) di RTX 5060 Ti 16GB

Mengingat ukuran model Whistle sangat kecil (~16.9 MB quantized / <80 MB di FP32), seluruh model dapat dimuat dengan *batch size* besar di VRAM 16GB.

### Tahap 1: Decoder & Cross-Attention Warmup (Freeze Encoder)
Tujuannya agar decoder dan *engram lookup* beradaptasi dengan susunan subword Bahasa Indonesia terlebih dahulu tanpa merusak ekstraksi fitur suara di Encoder.
* **Layer yang Dilatih:** Decoder blocks (8 layer), Gated Cross-Attention, dan Token Embeddings.
* **Layer yang Dibekukan (Freeze):** Convolutional Stem + 8 blok Encoder.
* **Hyperparameters:**
  * Learning Rate: `3e-4` (Cosine Annealing)
  * Batch Size: `64` (atau `32` dengan `grad_accum=2`)
  * Durasi: **2 – 3 Epoch** (~15–25 menit di RTX 5060 Ti)

### Tahap 2: Full End-to-End Fine-Tuning (Unfreeze All)
Membuka seluruh jaringan agar Encoder mengenali intonasi dan fonem khas Indonesia (seperti bunyi sengau *ng*, *ny*, dan vokal pendek) sambil mempertahankan fitur Inggris.
* **Layer yang Dilatih:** Seluruh parameter (`Encoder` + `Decoder`).
* **Hyperparameters:**
  * Learning Rate: `5e-5` (rendah agar bobot Inggris tidak bergeser drastis)
  * Weight Decay: `0.01`
  * Warmup Steps: `500`
  * Precision: `bf16`
  * Ladder Training: Jika script resmi [Fine-tuning Cactus](https://huggingface.co/Cactus-Compute/whistle) mendukung *layer-drop* (`--audio-depth`), aktifkan agar model tetap bisa dijalankan pada mode kedalaman parsial.
  * Durasi: **5 – 8 Epoch** (~1 – 1.5 jam di RTX 5060 Ti)

---

## 5. Evaluasi & Target Metrik (Quality Gate)

Sebelum model dikompilasi ke format `.cact`, jalankan evaluasi otomatis menggunakan metrik **Word Error Rate (WER)** dan **Character Error Rate (CER)**:

1. **Test Set Bahasa Indonesia (FLEURS `id_id` test & Common Voice ID test):**
   * *Target WER:* **< 12%** (setara atau lebih baik dari Whisper-base di Bahasa Indonesia).
2. **Test Set Bahasa Inggris (LibriSpeech `test-clean` & `test-other`):**
   * *Baseline Asli Whistle:* `4.31%` (`test-clean`) dan `10.49%` (`test-other`).
   * *Batas Toleransi Degradasi:* WER tidak boleh naik lebih dari **+1.0% hingga +1.5%** dari angka baseline. Jika WER Inggris naik drastis, tingkatkan porsi dataset Inggris dari 25% menjadi 35%.
3. **Uji Latensi:**
   * Pastikan *Time to First Token (TTFT)* tetap di kisaran **10–15 ms** dan kecepatan decode tetap tinggi saat menggunakan 5 beams.

---

## 6. Kompilasi, Kuantisasi, dan Deployment

1. **Ekspor Checkpoint:**
   * Simpan bobot terbaik hasil Tahap 2 kembali ke format `whistle-id-en.safetensors`.
2. **Konversi ke Format `.cact`:**
   * Gunakan toolchain kuantisasi dari repositori [Cactus-Compute/cactus](https://huggingface.co/Cactus-Compute/whistle) untuk mengompilasi `.safetensors` menjadi arsip tunggal `whistle_id.cact` (~16.9 MB).
3. **Integrasi & Penggunaan di Production:**
   * Saat memanggil dari Python atau C API (`cactus_transcribe`), deklarasikan parameter bahasa secara eksplisit atau biarkan auto-detect (dimana output kode bahasa pengganti, misal `"pl"`, diterjemahkan oleh *wrapper* aplikasi menjadi `"id"`).
   * Gunakan fitur **Keyword Biasing** (`keywords=["Majenang", "Cilacap", "OSS", "NIB"]`) saat runtime untuk menjamin akurasi nama tempat atau istilah spesifik tanpa perlu *retraining* ulang.
