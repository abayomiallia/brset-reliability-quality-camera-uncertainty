# Running the code on Windows

The study was run on a Windows laptop (Lenovo Legion 9 16IRX9, NVIDIA RTX 4090, driver 566.26, CUDA 12.7 as reported by `nvidia-smi`) with Python 3.13.2. This file covers the setup and the first steps. The full order of scripts, and the table and figure each one produces, is in `RUN_ORDER.md`.

You need your own copy of BRSET (credentialed PhysioNet access). The repository contains no data (see the data access statement in `README.md`).

## 1. One-time setup (PowerShell)
```powershell
# Python 3.13.2 from python.org, then, from the repository folder:
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# PyTorch with the CUDA 12.4 build (the study used torch 2.6.0 and torchvision 0.21.0)
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```
`requirements_frozen.txt` lists every package of the environment used in the study (`pip freeze`). `requirements.txt` lists the direct dependencies with pinned versions. Keep the laptop on mains power and set the power mode to Performance. The driver and CUDA versions above are those of the study machine; a newer driver is fine.

## 2. Point the code at your data (BRSET v1.0.2)
```powershell
$env:BRSET_ROOT   = "D:\datasets\brset"        # folder with the labels file and the images folder
$env:BRSET_LABELS = "labels.csv"               # name of the labels file inside BRSET_ROOT
$env:BRSET_IMGDIR = "images"                   # name of the images folder inside BRSET_ROOT
$env:BRSET_CACHE  = "D:\datasets\brset_cache"  # preprocessed arrays, a few GB per transform at 384 px
python code/check_env.py
```
Adjust the names to match your download. Keep these folders outside the repository, or make sure git ignores them (see `.gitignore`).

## 3. Data audit and split (no training yet)
```powershell
python code/data.py --root $env:BRSET_ROOT
```
This prints the quality value counts, writes `splits/split_seed42.csv` if it does not exist, and prints the split report. Compare the counts with the paper (11,384 training, 2,440 validation and 2,442 test images). To check that your split is identical to the one used in the study, follow "Verifying the data split" in `README.md`. Do not commit `splits/`.

## 4. Smoke test, then full runs
```powershell
python code/data.py --root $env:BRSET_ROOT --build
python code/train.py --arch resnet50 --prep rgb --seed 0 --epochs 2   # smoke test
python code/train.py --arch resnet50 --prep rgb --seed 0               # first real run
```
Runs are written to `runs/` unless you pass `--out` (the study used `C:/brset_runs`).

The default learning rate of `train.py` is 1e-4, which the study used for ResNet-50 (`--arch resnet50`) and DenseNet-121. Two architectures used a different rate, so pass it explicitly: `--arch efficientnet_b3 --lr 2e-4` and `--arch vit_base_patch16_224.augreg_in21k_ft_in1k --lr 5e-5`. The runner `run_stage3.py` passes the registered learning rates itself; its usage is in `RUN_ORDER.md`.

If you run out of GPU memory, lower `--bs` to 16 (this changes the training configuration and the results). Windows DataLoader workers start slowly; if the first epoch stalls, try `--workers 2`.

Command paths assume the scripts are in the `code/` folder of the repository. Run all commands from the repository root so that `splits/` and the cache are found.
