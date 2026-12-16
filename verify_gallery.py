"""Run the real NumPy model on an isolated copy of the initial gallery."""
import gc
import os
from tempfile import TemporaryDirectory
from unittest.mock import patch

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "4"

import numpy as np
from gallery_store import ROOT
from retrieval import RetrievalService, normalized_image


def check():
    """Tests never write to the user's data directory or contact a running server."""
    with TemporaryDirectory(dir=ROOT, prefix=".gallery-test-") as folder:
        service = RetrievalService(folder)
        service.initialize()
        assert len(service.records) == 10
        assert service.images.shape == service.texts.shape == (10, 512)
        assert [r["id"] for r in service.records] == [f"course-{i:02d}" for i in range(1, 11)]
        for features in (service.images, service.texts):
            assert np.allclose(np.linalg.norm(features, axis=1), 1, atol=1e-5)
        photo = normalized_image((ROOT / "gallery/images/course-08.jpg").read_bytes())
        for direction, query, group, row, count in [
            ("text", "a panda", "course", 8, 10),
            ("image", photo, "course", 8, 10),
            ("text", "a panda", "all", 8, 10),
        ]:
            answer = service.search(direction, query, 3, group)
            first = answer["results"][0]
            assert first["row"] == row and len(answer["scores"]) == count
            assert answer["chart"].startswith("data:image/png;base64,")
            print(f"{group} / {direction}: row {row}, cosine {first['score']:.6f}")
        # Add to a temporary store, then start a new service using the saved files.
        item = service.add("Sample", "a panda", photo)
        del service
        gc.collect()
        service = RetrievalService(folder)
        with patch("clip.CLIP.encode_image", side_effect=AssertionError("cache miss")), \
             patch("clip.CLIP.encode_text", side_effect=AssertionError("cache miss")):
            service.initialize()
        assert service.search("text", "a panda", 1, "custom")["results"][0]["id"] == item["id"]
        print("PASS: add, reload without encoding, retrieve")
        # Simulate failure during publication. The old generation must stay usable.
        previous = service.store.pointer.read_bytes()
        photos = set((service.store.directory / "images").iterdir())
        with patch("gallery_store.os.replace", side_effect=OSError("simulated failure")):
            try:
                service.add("Unpublished", "a panda", photo)
            except OSError as error:
                assert str(error) == "simulated failure"
            else:
                raise AssertionError("failure was not triggered")
        assert previous == service.store.pointer.read_bytes()
        assert photos == set((service.store.directory / "images").iterdir())
        assert len(service.records) == 11
        print("PASS: rollback preserves records, image files and active version")


if __name__ == "__main__":
    check()
