"""Start the integrated local website with one model-owning worker."""
import os
import threading
import webbrowser
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

if __name__ == "__main__":
    import uvicorn
    if not Path("openclip.npz").exists():
        raise SystemExit("请先把 P4 完整 openclip.npz 放在本目录。")
    print("网站地址 http://127.0.0.1:8766/，首次编码图库约需十几秒。")
    threading.Timer(2, webbrowser.open, args=("http://127.0.0.1:8766/",)).start()
    uvicorn.run("app:app", host="127.0.0.1", port=8766, workers=1)
