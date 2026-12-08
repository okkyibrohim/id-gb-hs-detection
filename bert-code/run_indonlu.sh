#!/bin/bash
# Latih dan prediksi 8 model IndoNLU dalam dua antrean paralel, satu antrean per GPU.
#
# Jalankan dari root repo, di dalam tmux, setelah venv aktif:
#     bash bert-code/run_indonlu.sh
#
# - GPU tiap model ditentukan key "gpu" di config-nya. Pengelompokan antrean di bawah
#   harus cocok dengan itu (GPU 0: lite_base_p1, base_p2, base_p1, lite_base_p2, lite_large_p2;
#   GPU 1: large_p2, large_p1, lite_large_p1).
# - Model yang sudah punya predictions.csv dilewati, jadi aman dijalankan ulang.
# - Sisa run yang gagal (folder result/<model> tanpa training_history.json) dihapus lalu diulang.
# - Log tiap model ada di logs/<model>.txt. Tidak ditaruh di result/ karena train.py menolak
#   folder output yang sudah ada.

if [ -z "$VIRTUAL_ENV" ]; then
    echo "Aktifkan venv dulu: source ~/skripsi/venv/bin/activate"
    exit 1
fi

# cache Hugging Face di home sendiri, /home/shared/huggingface tidak bisa ditulis
export HF_HOME=$HOME/.cache/huggingface
unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE
mkdir -p logs

antrean() {
    for nama in "$@"; do
        cfg=bert-code/config/$nama.json
        out=result/$nama
        if [ -f "$out/predictions.csv" ]; then
            echo "$nama: sudah selesai, dilewati"
            continue
        fi
        if [ ! -f "$out/training_history.json" ]; then
            rm -rf "$out"
            echo "$nama: mulai train"
            python bert-code/train.py "$cfg" >> "logs/$nama.txt" 2>&1 || { echo "$nama: train GAGAL, lihat logs/$nama.txt"; continue; }
        fi
        echo "$nama: mulai inference"
        python bert-code/inference.py "$cfg" >> "logs/$nama.txt" 2>&1 || { echo "$nama: inference GAGAL, lihat logs/$nama.txt"; continue; }
        echo "$nama: selesai"
    done
}

antrean indonlu_lite_base_p1 indonlu_base_p2 indonlu_base_p1 indonlu_lite_base_p2 indonlu_lite_large_p2 &   # GPU 0
antrean indonlu_large_p2 indonlu_large_p1 indonlu_lite_large_p1 &                                         # GPU 1
wait
echo "Semua antrean selesai. Lanjut: python evaluation/evaluation.py"
