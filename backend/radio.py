import asyncio, array, hmac, math, os, time
from aiohttp import web, WSMsgType, ClientSession

KEY = os.environ["RADIO_KEY"]
CHUNK = 1600          # 0.1 s of 8 kHz 16-bit mono
GAP = 1.0             # seconds of nothing = transmission over
channels, listeners, fast = {}, set(), set()

waiting, current = [], {}   # transmissions in the order they started

def feed(ch, pcm):
    now = time.monotonic()
    t = current.get(ch)
    if t is None or now - t["last"] > GAP:
        t = current[ch] = {"buf": bytearray(), "last": now, "ready": False}
        waiting.append(t)
    t["buf"] += pcm
    t["last"] = now
    while len(waiting) > 1 and sum(len(x["buf"]) for x in waiting) > 90 * 16000:
        waiting.pop(0)     # never fall more than 90 s behind

def next_chunk():
    now = time.monotonic()
    while waiting:
        t = waiting[0]
        ended = now - t["last"] > 0.5
        if ended and not t["buf"]:
            waiting.pop(0)     # finished: move to the next one
            continue
        if not t["ready"]:     # save 0.4 s so words don't chop
            t["ready"] = len(t["buf"]) >= 4 * CHUNK or ended
        if not t["ready"] or (len(t["buf"]) < CHUNK and not ended):
            t["ready"] = False
            break
        out = bytes(t["buf"][:CHUNK])
        del t["buf"][:CHUNK]
        return out.ljust(CHUNK, b"\0")
    return bytes(CHUNK)

def push(queues, data):
    for q in queues:
        if q.full():
            q.get_nowait()
        q.put_nowait(data)

async def mixer(enc):
    t = time.monotonic()
    while True:
        chunk = next_chunk()
        push(fast, chunk)
        enc.stdin.write(chunk)
        if hls:
            hls.stdin.write(chunk)
        await enc.stdin.drain()
        t += 0.1
        await asyncio.sleep(max(0, t - time.monotonic()))

async def broadcaster(enc):
    while data := await enc.stdout.read(512):
        push(listeners, data)
    os._exit(1)

INGEST = os.environ.get("INGEST_URL")      # fire: send each transmission to the backend
HLS = os.environ.get("HLS") == "1"          # police: make a .m3u8 playlist
calls, outbox, hls = {}, asyncio.Queue(maxsize=200), None

def tap(ch, pcm):
    if not INGEST:
        return
    if ch not in calls:
        calls[ch] = {"pcm": bytearray()}
        outbox.put_nowait((ch, "start", b""))
    calls[ch]["pcm"] += pcm
    calls[ch]["last"] = time.monotonic()

async def flusher():
    while True:
        for ch, c in list(calls.items()):
            if time.monotonic() - c["last"] > 1 or len(c["pcm"]) > 90 * 16000:
                del calls[ch]
                outbox.put_nowait((ch, "audio", bytes(c["pcm"])))
        await asyncio.sleep(0.2)

async def poster():
    async with ClientSession(headers={"Authorization": f"Bearer {KEY}"}) as s:
        while True:
            ch, event, data = await outbox.get()
            for _ in range(5):
                try:
                    async with s.post(INGEST, params={"ch": ch, "event": event}, data=data) as r:
                        r.raise_for_status()
                    break
                except Exception as e:
                    print("backend not reachable:", e, flush=True)
                    await asyncio.sleep(3)

def allowed(req):
    return hmac.compare_digest(req.headers.get("Authorization", "").encode(), f"Bearer {KEY}".encode())

async def live(req):
    res = web.StreamResponse(headers={"Content-Type": "audio/mpeg", "Cache-Control": "no-cache, no-store"})
    await res.prepare(req)
    q = asyncio.Queue(maxsize=40)
    listeners.add(q)
    try:
        while True:
            await res.write(await q.get())
    except ConnectionError:
        pass
    finally:
        listeners.discard(q)
    return res

async def listen(req):
    ws = web.WebSocketResponse(heartbeat=20)
    await ws.prepare(req)
    q = asyncio.Queue(maxsize=5)
    fast.add(q)
    async def send():
        while True:
            await ws.send_bytes(await q.get())
    task = asyncio.create_task(send())
    try:
        async for _ in ws:      # reading keeps the connection alive
            pass
    finally:
        task.cancel()
        fast.discard(q)
    return ws

async def pi_feed(req):
    if not allowed(req):
        raise web.HTTPUnauthorized()
    ws = web.WebSocketResponse(heartbeat=20)
    await ws.prepare(req)
    async for m in ws:
        if m.type == WSMsgType.BINARY and len(m.data) > 1:
            tap(m.data[0], m.data[1:])   # every channel, even ones skipped live
            feed(m.data[0], m.data[1:])
    return ws

async def player(req):
    return web.FileResponse("player.html")

async def start(app):
    enc = await asyncio.create_subprocess_exec(
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-probesize", "32", "-analyzeduration", "0",
        "-f", "s16le", "-ar", "8000", "-ac", "1", "-i", "pipe:0",
        "-c:a", "libmp3lame", "-b:a", "64k", "-ar", "22050", "-write_xing", "0",
        "-id3v2_version", "0", "-flush_packets", "1", "-f", "mp3", "pipe:1",
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
    app["tasks"] = [asyncio.create_task(mixer(enc)), asyncio.create_task(broadcaster(enc))]
    if INGEST:
        app["tasks"] += [asyncio.create_task(flusher()), asyncio.create_task(poster())]
    if HLS:
        global hls
        os.makedirs("hls", exist_ok=True)
        hls = await asyncio.create_subprocess_exec(
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "s16le", "-ar", "8000", "-ac", "1",
            "-i", "pipe:0", "-c:a", "aac", "-b:a", "32k", "-ar", "16000", "-f", "hls", "-hls_time", "4",
            "-hls_list_size", "6", "-hls_flags", "delete_segments+omit_endlist",
            "-hls_start_number_source", "epoch", "hls/stream.m3u8", stdin=asyncio.subprocess.PIPE)

app = web.Application()
app.add_routes([web.get("/radio/live", live), web.get("/radio/listen", listen),
                web.get("/radio/player", player), web.get("/radio/feed", pi_feed)])
if HLS:
    os.makedirs("hls", exist_ok=True)
    app.router.add_static("/radio/hls", "hls")
app.on_startup.append(start)
web.run_app(app, host="127.0.0.1", port=8100)
