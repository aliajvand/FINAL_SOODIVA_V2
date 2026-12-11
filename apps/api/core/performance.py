"""Pure-ASGI SSE-safe GZip compression middleware compatible with P11 security middlewares."""
from __future__ import annotations

import gzip
import zlib
from typing import Any

_SKIP_CONTENT_TYPES = (
    b"text/event-stream",
    b"image/",
    b"video/",
    b"audio/",
    b"application/zip",
    b"application/octet-stream",
    b"application/vnd.openxmlformats-officedocument.",
)


def _merge_vary_header(headers: list[tuple[bytes, bytes]]) -> list[tuple[bytes, bytes]]:
    out: list[tuple[bytes, bytes]] = []
    has_vary = False
    for k, v in headers:
        if k.lower() == b"vary":
            has_vary = True
            existing = v.decode("latin-1")
            parts = [p.strip() for p in existing.split(",") if p.strip()]
            if not any(p.lower() == "accept-encoding" for p in parts):
                parts.append("Accept-Encoding")
            out.append((k, ", ".join(parts).encode("latin-1")))
        else:
            out.append((k, v))
    if not has_vary:
        out.append((b"vary", b"Accept-Encoding"))
    return out


class SseSafeGZipMiddleware:
    """Pure ASGI GZip middleware that never buffers SSE streams or weakens security headers."""

    def __init__(self, app: Any, *, minimum_size: int = 500, compresslevel: int = 5) -> None:
        self.app = app
        self.minimum_size = int(minimum_size)
        self.compresslevel = int(compresslevel)

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        if path.endswith("/stream"):
            await self.app(scope, receive, send)
            return

        accept_encoding = ""
        for k, v in scope.get("headers", []):
            if k.lower() == b"accept-encoding":
                accept_encoding = v.decode("latin-1").lower()
                break

        if "gzip" not in accept_encoding:
            await self.app(scope, receive, send)
            return

        start_message: dict[str, Any] | None = None
        passthrough = False
        streaming_compressor: Any = None

        async def send_compressed(message: dict[str, Any]) -> None:
            nonlocal start_message, passthrough, streaming_compressor
            msg_type = message.get("type")

            if msg_type == "http.response.start":
                status = int(message.get("status", 200))
                raw_headers: list[tuple[bytes, bytes]] = list(message.get("headers", []))
                hdr_map = {k.lower(): v for k, v in raw_headers}
                ctype = hdr_map.get(b"content-type", b"").lower()
                cl_raw = hdr_map.get(b"content-length")

                should_skip = (
                    status < 200
                    or status in (204, 304)
                    or b"content-encoding" in hdr_map
                    or any(ctype.startswith(prefix) for prefix in _SKIP_CONTENT_TYPES)
                )
                if not should_skip and cl_raw is not None:
                    try:
                        if int(cl_raw) < self.minimum_size:
                            should_skip = True
                    except ValueError:
                        pass

                if should_skip:
                    passthrough = True
                    await send(message)
                    return

                start_message = message
                return

            if msg_type == "http.response.body":
                if passthrough or (streaming_compressor is None and start_message is None):
                    await send(message)
                    return

                body = bytes(message.get("body", b""))
                more_body = bool(message.get("more_body", False))

                if streaming_compressor is None:
                    if not more_body:
                        if len(body) < self.minimum_size:
                            start_to_send = start_message
                            start_message = None
                            await send(start_to_send)
                            await send(message)
                            return

                        compressed = gzip.compress(body, compresslevel=self.compresslevel)
                        headers = [
                            (k, v)
                            for k, v in start_message.get("headers", [])
                            if k.lower() != b"content-length"
                        ]
                        headers.append((b"content-length", str(len(compressed)).encode("ascii")))
                        headers.append((b"content-encoding", b"gzip"))
                        headers = _merge_vary_header(headers)
                        start_message["headers"] = headers
                        start_to_send = start_message
                        start_message = None
                        await send(start_to_send)
                        await send({"type": "http.response.body", "body": compressed, "more_body": False})
                        return

                    # Non-SSE multi-chunk stream
                    headers = [
                        (k, v)
                        for k, v in start_message.get("headers", [])
                        if k.lower() != b"content-length"
                    ]
                    headers.append((b"content-encoding", b"gzip"))
                    headers = _merge_vary_header(headers)
                    start_message["headers"] = headers
                    start_to_send = start_message
                    start_message = None
                    streaming_compressor = zlib.compressobj(
                        self.compresslevel,
                        zlib.DEFLATED,
                        16 + zlib.MAX_WBITS,
                    )
                    await send(start_to_send)
                    chunk = streaming_compressor.compress(body) + streaming_compressor.flush(zlib.Z_SYNC_FLUSH)
                    await send({"type": "http.response.body", "body": chunk, "more_body": True})
                    return

                # Subsequent chunk of a multi-chunk stream
                if more_body:
                    chunk = streaming_compressor.compress(body) + streaming_compressor.flush(zlib.Z_SYNC_FLUSH)
                    await send({"type": "http.response.body", "body": chunk, "more_body": True})
                else:
                    tail = streaming_compressor.compress(body) + streaming_compressor.flush(zlib.Z_FINISH)
                    streaming_compressor = None
                    await send({"type": "http.response.body", "body": tail, "more_body": False})
                return

            await send(message)

        await self.app(scope, receive, send_compressed)
