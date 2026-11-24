"""mini·llm doom – Server. Dashboard unter http://localhost:8000"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agent import Agent, SPEEDS

ROOT = Path(__file__).resolve().parent.parent
CKPT = Path(os.getenv("CHECKPOINT_DIR", ROOT / "checkpoints"))
FRONT = ROOT / "frontend"

app = FastAPI(title="mini·llm doom")


class Hub:
    def __init__(self):
        self.subs: set[asyncio.Queue] = set()
        self.loop: asyncio.AbstractEventLoop | None = None

    def _put(self, q, msg):
        try:
            q.put_nowait(msg)
        except asyncio.QueueFull:
            # langsamer Browser: Bilder verwerfen, wichtige Events behalten
            if msg["type"] != "step":
                try:
                    q.get_nowait()
                    q.put_nowait(msg)
                except Exception:  # noqa: BLE001
                    pass

    def publish(self, msg):
        if self.loop:
            for q in list(self.subs):
                self.loop.call_soon_threadsafe(self._put, q, msg)


hub = Hub()
agent: Agent | None = None


@app.on_event("startup")
async def startup():
    global agent
    hub.loop = asyncio.get_running_loop()
    agent = await asyncio.to_thread(Agent, str(CKPT), hub.publish,
                                    os.getenv("GAME", "doom2"), os.getenv("MAP") or None)
    if os.getenv("AUTOSTART", "0") == "1":
        agent.running = True


@app.on_event("shutdown")
def shutdown():
    if agent:
        agent.shutdown()


@app.get("/")
def page():
    return FileResponse(FRONT / "index.html")


app.mount("/static", StaticFiles(directory=FRONT), name="static")


def _cmd(cmd, **kw):
    try:
        return agent.command(cmd, **kw)
    except (ValueError, TimeoutError, FileNotFoundError) as e:
        raise HTTPException(400, str(e))


@app.get("/api/status")
def status():
    return agent.status()


class ControlIn(BaseModel):
    running: bool | None = None
    learning: bool | None = None
    speed: str | None = None


@app.post("/api/control")
def control(c: ControlIn):
    if c.running is not None:
        agent.running = c.running
    if c.learning is not None:
        agent.learning = c.learning
        agent.buf = []
    if c.speed is not None:
        if c.speed not in SPEEDS:
            raise HTTPException(400, "Unbekanntes Tempo")
        agent.speed = c.speed
    st = agent.status()
    hub.publish({"type": "status", **st})
    return st


class GameIn(BaseModel):
    game: str
    map: str | None = None
    skill: int | None = None


@app.post("/api/game")
async def game(g: GameIn):
    return await asyncio.to_thread(_cmd, "configure", game=g.game, map=g.map, skill=g.skill)


class NameIn(BaseModel):
    name: str


@app.post("/api/save")
async def save(n: NameIn):
    return await asyncio.to_thread(_cmd, "save", name=n.name)


@app.get("/api/checkpoints")
def checkpoints():
    return agent.list_checkpoints()


@app.post("/api/load")
async def load(n: NameIn):
    return await asyncio.to_thread(_cmd, "load", name=n.name)


@app.delete("/api/checkpoints/{name}")
async def delete(name: str):
    return await asyncio.to_thread(_cmd, "delete", name=name)


class ResetIn(BaseModel):
    arch: dict | None = None
    allow_large: bool = False


@app.post("/api/reset")
async def reset(r: ResetIn):
    return await asyncio.to_thread(_cmd, "reset", arch=r.arch, allow_large=r.allow_large)


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    q: asyncio.Queue = asyncio.Queue(maxsize=40)
    hub.subs.add(q)
    try:
        await sock.send_json({"type": "status", **agent.status()})
        while True:
            await sock.send_json(await q.get())
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        hub.subs.discard(q)
