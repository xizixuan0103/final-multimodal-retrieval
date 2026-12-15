"""Serialize model work and publish complete gallery generations."""
from io import BytesIO
import json
from pathlib import Path
import threading
import time
from uuid import uuid4

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from clip import CLIP
from gallery_store import GalleryStore, ROOT, sha256
from visualization import score_chart

MAX_UPLOAD = 15 * 1024 * 1024


def normalized_image(payload):
    """校验上传文件，校正方向并生成无 EXIF 的 RGB JPEG。"""
    if not payload or len(payload) > MAX_UPLOAD:
        raise ValueError("请选择 15 MB 以内的 JPG、PNG 或 WebP 照片。")
    try:
        with Image.open(BytesIO(payload)) as original:
            if original.format not in ("JPEG", "PNG", "WEBP"):
                raise ValueError("支持 JPG、PNG 和 WebP 格式。")
            if original.width * original.height > 40_000_000:
                raise ValueError("照片像素过大，请先缩小到 4000 万像素以内。")
            picture = ImageOps.exif_transpose(original).convert("RGB")
            result = BytesIO()
            picture.save(result, format="JPEG", quality=94)
            return result.getvalue()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("照片无法读取，请重新选择有效图片。") from error


class RetrievalService:
    def __init__(self, directory=None):
        self.lock = threading.RLock()
        self.store = GalleryStore(directory)
        self.model = None
        self.records = []
        self.images = None
        self.texts = None
        self.ready = False
        self.error = None
        self.model_hash = None

    def initialize(self):
        """校验权重、图库和照片摘要，按记录顺序加载或重建两组特征。"""
        try:
            with self.lock:
                self.model_hash = sha256(ROOT / "openclip.npz")
                self.model = CLIP()
                old = self.store.snapshot()
                seed_hash = sha256(self.store.seed_file)
                if old and old["seed_sha256"] == seed_hash:
                    records = old["records"]
                else:
                    custom = [r for r in old["records"] if r["group"] == "custom"] if old else []
                    records = self.store.seed() + custom

                # Changes to either image bytes or source metadata invalidate the cache.
                fingerprints = [sha256(self.store.image_path(record)) for record in records]
                cached = bool(old and old["model_sha256"] == self.model_hash
                              and old["seed_sha256"] == seed_hash
                              and fingerprints == [r.get("sha256") for r in records])
                if cached:
                    images, texts = self.store.load_features(old)
                else:
                    images = np.concatenate([
                        self.model.encode_image(self.store.image_path(record)) for record in records
                    ])
                    texts = self.model.encode_text([record["text"] for record in records])
                expected = (len(records), 512)
                if images.shape != expected or texts.shape != expected:
                    raise ValueError("图库特征与记录数量不一致")
                if not np.isfinite(images).all() or not np.isfinite(texts).all():
                    raise ValueError("图库特征中含有无效数值")
                for record, digest in zip(records, fingerprints):
                    record["sha256"] = digest
                if not cached:
                    self.store.commit(records, images, texts, self.model_hash)
                self.records, self.images, self.texts = records, images, texts
                self.ready = True
        except Exception as error:
            self.error = str(error)
            raise

    @staticmethod
    def public(record, row):
        return {
            "id": record["id"], "row": row, "title": record["title"],
            "text": record["text"], "group": record["group"],
            "image": "/api/images/" + record["id"], "source": record["source"],
        }

    def gallery(self):
        return [self.public(record, i + 1) for i, record in enumerate(self.records)]

    def image(self, record_id):
        with self.lock:
            for record in self.records:
                if record["id"] == record_id:
                    return self.store.image_path(record)
        return None

    def search(self, direction, query, top_k, group):
        """只编码查询。文搜图取 [N,1] 的列，图搜文取 [1,N] 的行。"""
        start = time.perf_counter()
        with self.lock:
            indices = [i for i, r in enumerate(self.records) if group == "all" or r["group"] == group]
            if not indices:
                raise ValueError("所选图库还没有照片。")
            temporary = None
            try:
                if direction == "text":
                    query_feature = self.model.encode_text(query)
                    scores = self.model.similarity(self.images[indices], query_feature)[:, 0]
                else:
                    temporary = self.store.directory / ("query-" + uuid4().hex + ".jpg")
                    temporary.write_bytes(query)
                    query_feature = self.model.encode_image(temporary)
                    scores = self.model.similarity(query_feature, self.texts[indices])[0]
            finally:
                if temporary:
                    temporary.unlink(missing_ok=True)
            # 排名是筛选后的局部索引。映射回原始行，确保结果与柱状图对应。
            ranked = self.model.rank(scores)[:top_k]
            results = []
            for local_index in ranked:
                index = indices[int(local_index)]
                result = self.public(self.records[index], index + 1)
                result["score"] = float(scores[int(local_index)])
                results.append(result)
            all_scores = [
                {"row": index + 1, "id": self.records[index]["id"], "score": float(score)}
                for index, score in zip(indices, scores)
            ]
            chart = score_chart(scores, [i + 1 for i in indices], direction)
            return {
                "direction": direction, "results": results, "scores": all_scores,
                "count": len(indices), "elapsed": round(time.perf_counter() - start, 3),
                "chart": chart,
            }

    def add(self, title, text, payload):
        """仅为新图文对计算向量，成功写盘后再替换内存中的记录。"""
        with self.lock:
            identifier = "custom-" + uuid4().hex
            path = self.store.directory / "images" / (identifier + ".jpg")
            path.write_bytes(payload)
            try:
                image_feature = self.model.encode_image(path)
                text_feature = self.model.encode_text(text)
                record = {
                    "id": identifier, "title": title, "text": text, "group": "custom",
                    "image": path.name, "source": "本机添加", "sha256": sha256(path),
                }
                records = self.records + [record]
                images = np.concatenate([self.images, image_feature])
                texts = np.concatenate([self.texts, text_feature])
                self.store.commit(records, images, texts, self.model_hash)
                self.records, self.images, self.texts = records, images, texts
            except Exception:
                path.unlink(missing_ok=True)
                raise
            return self.public(record, len(records))
