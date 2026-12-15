"""Immutable gallery snapshots with one atomic pointer for JSON and NPZ data."""
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

import numpy as np

ROOT = Path(__file__).resolve().parent


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class GalleryStore:
    def __init__(self, directory=None):
        self.directory = Path(directory or os.getenv("FINAL_DATA", ROOT / "data"))
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / "images").mkdir(exist_ok=True)
        self.pointer = self.directory / "current.json"
        self.seed_file = ROOT / "gallery" / "seed.json"

    def snapshot(self):
        """只读一次版本指针，确保后续读取的特征与记录属于同一批。"""
        if not self.pointer.exists():
            return None
        name = json.loads(self.pointer.read_text(encoding="utf8"))["generation"]
        # Names are generated locally and never accepted from a web request.
        if len(name) != 32 or any(c not in "0123456789abcdef" for c in name):
            raise ValueError("图库版本号不合法")
        snapshot = json.loads((self.directory / (name + ".json")).read_text(encoding="utf8"))
        snapshot["generation"] = name
        return snapshot

    def load_features(self, snapshot):
        name = snapshot["generation"]
        with np.load(self.directory / (name + ".npz"), allow_pickle=False) as arrays:
            return arrays["images"], arrays["texts"]

    def commit(self, records, images, texts, model_hash):
        """一个行号对应一条记录和两个向量。两份文件均就绪后再切换版本。"""
        generation = uuid4().hex
        document = {
            "records": records, "model_sha256": model_hash,
            "seed_sha256": sha256(self.seed_file),
        }
        metadata = self.directory / (generation + ".json")
        features = self.directory / (generation + ".npz")
        pointer = self.directory / (generation + ".current")
        metadata.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf8")
        np.savez_compressed(features, images=images, texts=texts)
        pointer.write_text(json.dumps({"generation": generation}), encoding="utf8")
        # Readers see either the previous complete snapshot or the new one.
        os.replace(pointer, self.pointer)

    def image_path(self, record):
        name = record["image"]
        if Path(name).name != name:
            raise ValueError("图片文件名不合法")
        if record["group"] == "custom":
            return self.directory / "images" / name
        return ROOT / "gallery" / "images" / name

    def seed(self):
        return json.loads(self.seed_file.read_text(encoding="utf8"))
