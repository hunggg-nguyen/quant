"""Tiny TCP fault-injection proxy (no external deps): pass | blackhole | reset."""
import asyncio
import contextlib


class ChaosProxy:
    def __init__(self, upstream_port: int) -> None:
        self.up = upstream_port
        self.mode = "pass"
        self.conns: set[asyncio.StreamWriter] = set()
        self.server: asyncio.Server | None = None
        self.port = 0

    async def start(self) -> None:
        self.server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.port = self.server.sockets[0].getsockname()[1]

    async def stop(self) -> None:
        self.drop_all()
        if self.server:
            self.server.close()
            await self.server.wait_closed()

    def drop_all(self) -> None:
        for w in list(self.conns):
            with contextlib.suppress(Exception):
                w.transport.abort()                      # RST, like a dead network path
        self.conns.clear()

    async def _handle(self, cr: asyncio.StreamReader, cw: asyncio.StreamWriter) -> None:
        self.conns.add(cw)
        if self.mode == "reset":
            cw.transport.abort()
            return
        try:
            ur, uw = await asyncio.open_connection("127.0.0.1", self.up)
        except OSError:
            cw.transport.abort()
            return
        self.conns.add(uw)

        async def pipe(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
            try:
                while data := await r.read(65536):
                    if self.mode == "blackhole":
                        continue                         # swallow: connection stays open, nothing flows
                    w.write(data)
                    await w.drain()
            except (ConnectionError, OSError, asyncio.CancelledError):
                pass
            finally:
                with contextlib.suppress(Exception):
                    w.transport.abort()
        await asyncio.gather(pipe(cr, uw), pipe(ur, cw))
