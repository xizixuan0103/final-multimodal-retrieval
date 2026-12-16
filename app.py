"""图文检索的本地网页和 API。耗时的模型初始化在后台执行。"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import asyncio
from contextlib import asynccontextmanager
import logging
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from gallery_store import ROOT
from retrieval import MAX_UPLOAD, RetrievalService, normalized_image

service = RetrievalService()


@asynccontextmanager
async def lifespan(app):
    async def load():
        try:
            await asyncio.to_thread(service.initialize)
        except Exception:
            logging.exception("Model initialization failed")
    # 让首页先显示，前端轮询状态，模型加载完成后再启用查询。
    task = asyncio.create_task(load())
    yield
    await task


app = FastAPI(title="山野之间 · 图文检索", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


@app.middleware("http")
async def local_origin(request: Request, call_next):
    origin = request.headers.get("origin")
    if request.method == "POST" and origin and origin not in (
        "http://127.0.0.1:8766", "http://localhost:8766",
    ):
        return JSONResponse({"detail": "请从本机网站提交操作。"}, status_code=403)
    return await call_next(request)


def require_ready():
    if service.error:
        raise HTTPException(503, "模型加载失败，请检查终端日志与模型文件。")
    if not service.ready:
        raise HTTPException(503, "模型与图库正在准备，请稍候。")


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/cover.jpg")
def cover():
    """首页直接使用课程图，模型加载期间也可以显示。"""
    return FileResponse(ROOT / "gallery" / "images" / "course-05.jpg")


@app.get("/api/status")
def status():
    return {"ready": service.ready, "error": bool(service.error),
            "count": len(service.records) if service.ready else 0}


@app.get("/api/gallery")
def gallery():
    require_ready()
    return {"records": service.gallery()}


@app.get("/api/images/{record_id}")
def image(record_id: str):
    require_ready()
    path = service.image(record_id)
    if not path:
        raise HTTPException(404, "图片不存在。")
    return FileResponse(path, media_type="image/jpeg")


def validate_options(top_k, group):
    if not 1 <= top_k <= 20:
        raise HTTPException(422, "返回数量应为 1 至 20。")
    if group not in ("all", "course", "custom"):
        raise HTTPException(422, "请选择有效图库。")


@app.post("/api/search/text")
def search_text(
    text: Annotated[str, Form()],
    top_k: Annotated[int, Form()] = 3,
    group: Annotated[str, Form()] = "all",
):
    require_ready()
    validate_options(top_k, group)
    text = text.strip()
    if not text or len(text) > 500:
        raise HTTPException(422, "请输入 1 至 500 个字符的英文描述。")
    try:
        return service.search("text", text, top_k, group)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


@app.post("/api/search/image")
def search_image(
    image: Annotated[UploadFile, File()],
    top_k: Annotated[int, Form()] = 3,
    group: Annotated[str, Form()] = "all",
):
    require_ready()
    validate_options(top_k, group)
    try:
        data = normalized_image(image.file.read(MAX_UPLOAD + 1))
        return service.search("image", data, top_k, group)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    finally:
        image.file.close()


@app.post("/api/gallery")
def add_record(
    title: Annotated[str, Form()], text: Annotated[str, Form()],
    image: Annotated[UploadFile, File()],
):
    require_ready()
    try:
        title, text = title.strip(), text.strip()
        if not 1 <= len(title) <= 150 or not 1 <= len(text) <= 500:
            raise ValueError("标题限 1 至 150 字，英文描述限 1 至 500 字符。")
        payload = normalized_image(image.file.read(MAX_UPLOAD + 1))
        return service.add(title, text, payload)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    finally:
        image.file.close()
