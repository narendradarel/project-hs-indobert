# Orang 1: Data & EDA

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

## Jalankan
    pip install -r requirements-orang1.txt
    python 01_data.py

## Hasil
- data/processed/train.csv, valid.csv, test.csv (10.390 / 1.299 / 1.299 baris)
- reports/ berisi audit_data.csv, label_bertentangan.csv, dua grafik PNG

## Serahkan
- Ke Orang 2: folder data/processed
- Ke Orang 3: preprocess.py dan temuan EDA

Catatan: skrip ini baru mencakup grafik distribusi HS dan panjang tweet. Analisis atribut lain
(Abusive, HS_*) di panduan masih perlu kamu tambahkan sendiri.

