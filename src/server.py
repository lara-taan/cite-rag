"""Step 7: the web app.

Run from the project root:  python src/server.py     then open http://127.0.0.1:8000
Interactive documentation of the API:                http://127.0.0.1:8000/docs

POST   /api/ask              a question; the results arrive one by one, one JSON object per line
POST   /api/documents        the bytes of a PDF or text file; returns its secret id
DELETE /api/documents        forget that document (id in the X-Document-Id header)
GET    /api/status           is the app ready?
"""
import asyncio
import json
import os
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote

import anyio
import uvicorn
import yaml
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from generate import ROOT, Stop
from pipeline import Pipeline, built_in_collection, load_models
from read_upload import UnreadableFile
from uploads import UploadStore, extract_pages, make_passages


BUSY = "Too many people are using the demo. Please try again in a few minutes."


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    document_id: str | None = None  # None: ask the built-in documents


class TimeLog:
    """One line per question: how long each stage took. Never the question, the answer or the document."""

    def __init__(self, path):
        self.path = Path(path)

    def write(self, **fields):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), **fields}) + "\n")


class Busy(Exception):
    pass


class Turns:
    """The models use the whole processor, so questions and uploads are handled one at a time."""

    def __init__(self, max_waiting):
        self.places = threading.BoundedSemaphore(max_waiting + 1)
        self.working = threading.Lock()

    @contextmanager
    def turn(self):
        """Wait for our turn; gives the seconds waited. Refuses at once if the queue is full."""
        if not self.places.acquire(blocking=False):
            raise Busy
        try:
            start = time.perf_counter()
            with self.working:
                yield round(time.perf_counter() - start, 2)
        finally:
            self.places.release()


def create_app(config, pipeline=None, built_in=None, log=None):
    """The tests give their own small pipeline; otherwise the real models are loaded at startup."""
    s = config["app"]
    store = UploadStore(s["max_documents"], s["forget_after_minutes"])
    turns = Turns(s["max_waiting"])
    log = log or TimeLog(ROOT / s["time_log"])
    state = {"pipeline": pipeline, "built_in": built_in}

    async def clean_up():
        while True:  # forget old uploads even when nobody uses the app
            await asyncio.sleep(60)
            store.forget_old()

    @asynccontextmanager
    async def lifespan(_):
        if pipeline is None:
            print("Loading the models (about a minute; much longer the first time)...", flush=True)
            state["pipeline"] = Pipeline(config, *load_models(config))
            state["built_in"] = built_in_collection(config, state["pipeline"].embedder)
            print("Ready.", flush=True)
        task = asyncio.create_task(clean_up())
        yield
        task.cancel()
        if pipeline is None:
            state["pipeline"].writer.close()

    app = FastAPI(title="Bilingual question answering over open AI theses", lifespan=lifespan)

    @app.get("/api/status")
    def status():
        documents = [{"doc_id": i, **source} for i, source in state["built_in"].sources.items()]
        return {"ready": True, "passages": len(state["built_in"].ids), "documents": documents,
                "limits": {k: s[k] for k in ("max_megabytes", "max_pages", "forget_after_minutes")}}

    @app.post("/api/ask")
    def ask(body: Question):
        collection = state["built_in"] if body.document_id is None else store.get(body.document_id)
        if collection is None:
            raise HTTPException(404, "This document is no longer here. Please add it again.")

        stop = Stop()

        def results():
            """Runs the pipeline and writes its results as lines of JSON."""
            try:
                with turns.turn() as waited:
                    if stop.stopped:  # the visitor left while waiting
                        return
                    for event in state["pipeline"].ask(body.question, collection, stop):
                        if event["type"] == "done":
                            log.write(source="built-in" if body.document_id is None else "upload", waited=waited,
                                      **{k: event[k] for k in ("language", "refused", "sentences")}, **event["seconds"])
                        yield json.dumps(event, ensure_ascii=False) + "\n"
            except Busy:
                yield json.dumps({"type": "error", "message": BUSY}) + "\n"
            except Exception as error:
                if stop.stopped:  # not a failure: the visitor left and we cut the answer
                    return
                log.write(source="built-in" if body.document_id is None else "upload", error=type(error).__name__)
                yield json.dumps({"type": "error", "message": "Something went wrong. Please try again."}) + "\n"

        return StreamingResponse(close_when_left(results(), stop), media_type="application/x-ndjson")

    @app.post("/api/documents")
    async def add_document(request: Request, x_filename: str = Header(default="Your document", max_length=800)):
        limit, data = s["max_megabytes"] * 1024 * 1024, bytearray()
        if store.full():
            raise HTTPException(503, "Too many documents are open. Please try again later.")
        async for chunk in request.stream():  # stop as soon as the limit is passed
            data += chunk
            if len(data) > limit:
                raise HTTPException(413, f"This file is larger than {s['max_megabytes']} MB.")
        title = unquote(x_filename)[:120]
        doc_id = store.new_id()

        def index():
            with turns.turn():
                start = time.perf_counter()
                pages = extract_pages(bytes(data), s["max_pages"], s["read_timeout_seconds"])
                passages = make_passages(pages, doc_id, config["processing"], s["max_passages"])
                read = time.perf_counter()
                source = {"title": title, "author": "", "item_url": "", "licence": "", "licence_url": ""}
                store.add(doc_id, state["pipeline"].new_collection(passages, {doc_id: source}))
                log.write(source="new upload", pages=len(pages), passages=len(passages),
                          read=round(read - start, 2), index=round(time.perf_counter() - read, 2))
                return {"document_id": doc_id, "title": title, "pages": len(pages), "passages": len(passages)}

        try:
            return await run_in_threadpool(index)
        except UnreadableFile as error:
            raise HTTPException(422, str(error))
        except Busy:
            raise HTTPException(503, BUSY)

    @app.delete("/api/documents")
    def delete_document(x_document_id: str = Header()):
        if not store.delete(x_document_id):
            raise HTTPException(404, "This document is no longer here.")
        return {"deleted": True}

    app.mount("/", StaticFiles(directory=ROOT / "web", html=True))
    return app


async def close_when_left(generator, stop):
    """Stop working when the visitor closes the page, so the next person does not wait for nothing."""
    def next_line():
        line = next(generator, None)
        if stop.stopped:  # the visitor left during this step, and nobody will ask for the next one
            generator.close()
        return line

    try:
        # abandon_on_cancel: do not wait for the current step before stopping it.
        while (line := await anyio.to_thread.run_sync(next_line, abandon_on_cancel=True)) is not None:
            yield line
    finally:
        stop.now()
        try:
            generator.close()
        except ValueError:
            pass  # still in its last step, which will close it


if __name__ == "__main__":
    settings = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    # 127.0.0.1: only this computer. Docker sets HOST to 0.0.0.0 to be reachable from outside the container.
    # No access log: it would record who asked and when.
    uvicorn.run(create_app(settings), host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")),
                access_log=False)
