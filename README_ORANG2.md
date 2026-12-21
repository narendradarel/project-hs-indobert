# Orang 2: Model IndoBERT

## Persiapan (sekali saja)
1. Pasang Python 3.11 atau 3.12 (centang "Add Python to PATH") dan VS Code + ekstensi "Python" dari Microsoft.
2. VS Code > File > Open Folder > pilih folder project-hs-indobert.
3. Terminal > New Terminal, lalu:

Windows (PowerShell):

    python -m venv .venv
    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
    .venv\Scripts\Activate.ps1

macOS / Linux:

    python3 -m venv .venv
    source .venv/bin/activate

4. Ctrl+Shift+P > "Python: Select Interpreter" > pilih yang berada di .venv.

## Pasang PyTorch DULU (khusus laptop dengan GPU NVIDIA di Windows)
`pip install torch` biasa di Windows hanya memasang versi CPU. Pilih perintah yang sesuai di
https://pytorch.org/get-started/locally/ . Contoh:

    pip install torch --index-url https://download.pytorch.org/whl/cu130
    # GPU lama (mis. GTX 10xx) atau driver lama:
    pip install torch --index-url https://download.pytorch.org/whl/cu126

Tanpa GPU NVIDIA, lewati bagian ini. Cek hasilnya (True = GPU terpakai):

    python -c "import torch; print(torch.cuda.is_available())"

## Jalankan berurutan
    pip install -r requirements-orang2.txt
    python baseline.py                # pembanding, cepat
    python 02_train.py --cepat        # uji alur: 200 baris, 1 epoch
    python 02_train.py --satu         # satu eksperimen penuh
    python 02_train.py                # tiga eksperimen penuh (hasil final)

Internet diperlukan saat pertama kali untuk mengunduh IndoBERT.
--cepat menyimpan ke model/uji dan reports/uji; angkanya JANGAN dipakai di laporan.

## Jika bermasalah
- "CUDA out of memory": di 02_train.py ubah nilai batch (16 -> 8, 32 -> 8), catat di laporan.
- Tanpa GPU: training penuh jauh lebih lama. Pinjam laptop ber-GPU bila bisa.

## Data
data/processed sudah berisi hasil skrip Orang 1 agar kamu bisa langsung mulai.
Jika Orang 1 mengubah preprocessing atau split, ganti dengan file barunya dan training ulang.

## Serahkan ke Orang 3
- folder model/indobert-hs-final (ZIP, kirim lewat Drive/flashdisk)
- folder reports

