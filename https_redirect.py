"""One public port for both http:// and https:// links.

The portal runs with HTTPS on 127.0.0.1:INNER_PORT (browsers allow the webcam only on https). This small
forwarder listens on PUBLIC_PORT for every device on the Wi-Fi:
  * a TLS (https) connection is passed through unchanged to the portal;
  * a plain http request gets a redirect to the same address on https.
So http://<ip>:7860 and https://<ip>:7860 both open the portal.
"""
import asyncio
import os

PUBLIC_HOST = os.environ.get("PUBLIC_HOST", "0.0.0.0")
PUBLIC_PORT = int(os.environ.get("PUBLIC_PORT", "7860"))
INNER_PORT = int(os.environ.get("INNER_PORT", "7861"))


async def pipe(reader, writer):
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        try:
            writer.close()
        except Exception:
            pass


async def redirect(first, reader, writer):
    head = first
    while b"\r\n\r\n" not in head and len(head) < 16384:
        chunk = await reader.read(4096)
        if not chunk:
            break
        head += chunk
    lines = head.decode("latin-1").split("\r\n")
    parts = lines[0].split(" ")
    path = parts[1] if len(parts) > 1 and parts[1].startswith("/") else "/"
    host = next((ln.split(":", 1)[1].strip() for ln in lines[1:] if ln.lower().startswith("host:")), "")
    if not host:
        host = f"{writer.get_extra_info('sockname')[0]}:{PUBLIC_PORT}"
    loc = f"https://{host}{path}"
    body = f'<a href="{loc}">Open the portal over https: {loc}</a>'.encode()
    writer.write(b"HTTP/1.1 301 Moved Permanently\r\nLocation: " + loc.encode() +
                 b"\r\nContent-Type: text/html\r\nContent-Length: " + str(len(body)).encode() +
                 b"\r\nConnection: close\r\n\r\n" + body)
    await writer.drain()
    writer.close()


async def handle(reader, writer):
    try:
        first = await asyncio.wait_for(reader.read(5), timeout=30)
    except (asyncio.TimeoutError, ConnectionError):
        writer.close()
        return
    if not first:
        writer.close()
        return
    if first[0] != 0x16:  # not a TLS handshake: plain http
        await redirect(first, reader, writer)
        return
    try:
        up_r, up_w = await asyncio.open_connection("127.0.0.1", INNER_PORT)
    except OSError:
        writer.close()
        return
    up_w.write(first)
    await up_w.drain()
    await asyncio.gather(pipe(reader, up_w), pipe(up_r, writer))


async def main():
    server = await asyncio.start_server(handle, PUBLIC_HOST, PUBLIC_PORT)
    print(f"Forwarder on {PUBLIC_HOST}:{PUBLIC_PORT} -> https portal on 127.0.0.1:{INNER_PORT} (http redirects to https)")
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
