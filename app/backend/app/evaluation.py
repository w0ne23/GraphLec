"""Local GraphLec evaluation mode: one build queue, four isolated query workers."""
import asyncio
from contextlib import asynccontextmanager, suppress
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import time
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from pipeline.evaluation import LEVELS, read, save

ROOT = Path(__file__).resolve().parents[3]
STORE = Path(os.getenv("GRAPHLEC_EVAL_STORAGE", ROOT / "local_storage/evaluation")).resolve()
MAX_BYTES = 8 * 1024**3


def folder_for(lecture):
    if not re.fullmatch(r"ev-[a-f0-9]{32}", lecture) or not (STORE / lecture / "job.json").is_file():
        raise HTTPException(404, "강의를 찾을 수 없습니다.")
    return STORE / lecture


def worker_env():
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT / "app/backend"), str(ROOT)))
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    return env


async def worker(folder, level=None, question=None):
    args = [sys.executable, "-u", "-m", "pipeline.evaluation", str(folder)]
    if level:
        args.extend(["--ask", level])
    with (folder / ("query.log" if level else "build.log")).open("ab") as log:
        proc = await asyncio.create_subprocess_exec(
            *args, cwd=ROOT, env=worker_env(), start_new_session=True,
            stdin=asyncio.subprocess.PIPE if level else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE if level else log, stderr=log)
        try:
            output, _ = await asyncio.wait_for(
                proc.communicate(question.encode() if level else None), timeout=360 if level else None)
        except (TimeoutError, asyncio.CancelledError):
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            await proc.wait()
            raise
    if proc.returncode:
        raise RuntimeError(f"Worker exited with status {proc.returncode}")
    return output


def fail(folder):
    path = folder / "job.json"
    job = read(path)
    job.update(status="error")
    save(path, job)


async def build_loop(queue):
    while True:
        folder = await queue.get()
        try:
            await worker(folder)
        except asyncio.CancelledError:
            fail(folder)
            raise
        except Exception:
            fail(folder)
        finally:
            queue.task_done()


@asynccontextmanager
async def lifespan(app):
    STORE.mkdir(parents=True, exist_ok=True)
    app.state.builds = asyncio.Queue()
    app.state.queries = asyncio.Semaphore(4)
    for path in sorted(STORE.glob("ev-*/job.json")):
        job = read(path)
        status = job["status"]
        if status == "running":
            fail(path.parent)
        elif status in ("ready", "checking"):
            job.update(status="checking", stage="저장된 그래프 확인")
            save(path, job)
            app.state.builds.put_nowait(path.parent)
        elif status == "queued":
            app.state.builds.put_nowait(path.parent)
    task = asyncio.create_task(build_loop(app.state.builds))
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


async def validate_video(path):
    probe = await asyncio.create_subprocess_exec(
        "ffprobe", "-v", "error", "-protocol_whitelist", "file", "-f", "mov",
        "-show_entries", "stream=codec_type:stream_disposition=attached_pic", "-of", "json", str(path),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
    try:
        data, _ = await asyncio.wait_for(probe.communicate(), 30)
    except TimeoutError:
        probe.kill()
        await probe.wait()
        raise HTTPException(422, "영상 확인 시간이 초과되었습니다.")
    if probe.returncode or not data.strip():
        raise HTTPException(422, "재생 가능한 MP4 강의를 선택해 주세요.")
    streams = json.loads(data).get("streams", [])
    types = {s["codec_type"] for s in streams if not s.get("disposition", {}).get("attached_pic")}
    if not {"video", "audio"} <= types:
        raise HTTPException(422, "영상과 음성이 모두 있는 MP4 강의를 선택해 주세요.")


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


def create_app():
    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

    @app.middleware("http")
    async def same_origin(request: Request, call_next):
        if request.method == "POST" and (request.headers.get("x-graphlec-evaluation") != "1"
                or request.headers.get("origin", "").rstrip("/") != str(request.base_url).rstrip("/")):
            return Response(status_code=403)
        return await call_next(request)

    @app.get("/api/evaluation")
    async def lectures():
        jobs = [read(p) for p in STORE.glob("ev-*/job.json")]
        return sorted(jobs, key=lambda job: job["created"], reverse=True)

    @app.post("/api/evaluation", status_code=202)
    async def upload(request: Request, title: str):
        if not title.strip() or len(title) > 256:
            raise HTTPException(422, "강의명을 확인해 주세요.")
        if request.headers.get("content-type") != "video/mp4":
            raise HTTPException(415, "MP4 영상만 지원합니다.")
        if not all(os.getenv(k) for k in ("OPENAI_API_KEY", "GROQ_API_KEY", "NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD")):
            raise HTTPException(503, "OpenAI·Groq API 키와 Neo4j 설정을 확인해 주세요.")
        key = "ev-" + uuid4().hex
        folder = STORE / key
        folder.mkdir(mode=0o700)
        video = folder / (key + ".mp4")
        try:
            with video.open("xb") as out:
                async for block in request.stream():
                    if out.tell() + len(block) > MAX_BYTES:
                        raise HTTPException(413, "8GB 이하의 영상을 선택해 주세요.")
                    if block:
                        await asyncio.to_thread(out.write, block)
            await validate_video(video)
            job = dict(id=key, title=title.strip(), created=time.time(), status="queued",
                       stage="순서 대기", levels={})
            save(folder / "job.json", job)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        app.state.builds.put_nowait(folder)
        return job

    @app.post("/api/evaluation/{lecture}/retry", status_code=202)
    async def retry(lecture: str):
        folder = folder_for(lecture)
        job = read(folder / "job.json")
        if job["status"] != "error":
            raise HTTPException(409, "실패한 작업만 재시도할 수 있습니다.")
        job.update(status="queued", stage="재시도 대기")
        save(folder / "job.json", job)
        app.state.builds.put_nowait(folder)
        return job

    @app.get("/api/evaluation/{lecture}/video")
    async def video(lecture: str):
        return FileResponse(folder_for(lecture) / (lecture + ".mp4"), media_type="video/mp4")

    @app.post("/api/evaluation/{lecture}/ask/{level}")
    async def ask(lecture: str, level: str, body: Question):
        folder = folder_for(lecture)
        if level not in LEVELS or not body.question.strip():
            raise HTTPException(422, "단계와 질문을 확인해 주세요.")
        job = read(folder / "job.json")
        if job["status"] != "ready" or set(job["levels"]) != set(LEVELS):
            raise HTTPException(409, "네 단계의 그래프가 아직 준비되지 않았습니다.")
        async with app.state.queries:
            try:
                result = await worker(folder, level, body.question.strip())
            except (TimeoutError, RuntimeError) as exc:
                raise HTTPException(503, "질의에 실패했습니다. DB 연결과 모델 설정을 확인해 주세요.") from exc
        return Response(content=result, media_type="application/json")

    assets = Path(os.getenv("GRAPHLEC_EVAL_WEB", ROOT / "app/frontend/dist-evaluation"))
    if assets.is_dir():
        app.mount("/", StaticFiles(directory=assets, html=True))
    return app
