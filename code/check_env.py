"""check_env.py - run this first on the Windows machine:  python check_env.py
Checks GPU, bf16, packages, BRSET paths, and times a dummy training step per architecture."""
import os, sys, time, importlib

print("Python", sys.version.split()[0])
for m in ["torch", "torchvision", "timm", "cv2", "skimage", "sklearn", "pandas", "joblib", "iterstrat", "mlflow", "scipy"]:
    try:
        mod = importlib.import_module(m)
        print(f"  ok   {m} {getattr(mod, '__version__', '')}")
    except Exception as e:
        print(f"  MISSING {m}: {e}")

import torch
print("CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    sys.exit("No CUDA GPU visible to PyTorch. Install the CUDA build of torch (see README_windows.md).")
p = torch.cuda.get_device_properties(0)
print(f"GPU: {p.name}, {p.total_memory / 2**30:.1f} GiB, bf16 supported: {torch.cuda.is_bf16_supported()}")

root = os.environ.get("BRSET_ROOT", "data/brset")
print("BRSET_ROOT =", os.path.abspath(root))
lab = os.environ.get("BRSET_LABELS", "labels.csv")
print("  labels file:", lab, "| found:", os.path.exists(os.path.join(root, lab)))
if not os.path.exists(os.path.join(root, lab)) and os.path.isdir(root):
    print("  files in BRSET_ROOT:", os.listdir(root)[:20])
imgdir = os.path.join(root, os.environ.get("BRSET_IMGDIR", "images"))
print("  images folder found:", os.path.isdir(imgdir), "| files:", len(os.listdir(imgdir)) if os.path.isdir(imgdir) else 0)

import timm
archs = ["resnet50", "densenet121", "efficientnet_b3", "vit_base_patch16_224.augreg_in21k_ft_in1k"]
for a in archs:
    try:
        kw = {"img_size": 384} if "vit" in a else {}
        m = timm.create_model(a, pretrained=False, num_classes=1, **kw).cuda()
        opt = torch.optim.AdamW(m.parameters(), 1e-4)
        x = torch.randn(32, 3, 384, 384, device="cuda")
        torch.cuda.reset_peak_memory_stats()
        for i in range(4):
            if i == 1: torch.cuda.synchronize(); t0 = time.time()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = m(x).float().mean()
            opt.zero_grad(); loss.backward(); opt.step()
        torch.cuda.synchronize()
        dt = (time.time() - t0) / 3
        print(f"  {a:45s} bs32 @384: {dt:.2f}s/step, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
        del m, opt, x; torch.cuda.empty_cache()
    except Exception as e:
        print(f"  {a}: FAILED {type(e).__name__}: {str(e)[:120]}")
        torch.cuda.empty_cache()
