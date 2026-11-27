"""TCP forwarder: routes Modal traffic through egress proxy via IPv6.

- Port 443: raw TLS from DNS-remapped api.modal.com -> CONNECT api.modal.com upstream
- Port 3128: general HTTP CONNECT proxy -> CONNECT <any host> upstream (via IPv6)

Upstream proxy connection always forces IPv6 (IPv4 path breaks TLS tunnels).
"""
import asyncio
import base64
import os
import socket
import urllib.parse

LISTEN_TLS = 443      # raw TLS in; route by SNI (api.modal.com, *.r2.cloudflarestorage.com)
LISTEN_PROXY = 3128   # general CONNECT proxy (fallback)


def proxy_info():
    v = os.environ.get("MODAL_UPSTREAM_PROXY")
    if not v:
        for k in ("https_proxy", "HTTPS_PROXY", "http_proxy", "HTTP_PROXY"):
            v = os.environ.get(k)
            if v:
                break
    if not v:
        raise RuntimeError("no proxy env var")
    u = urllib.parse.urlparse(v)
    auth = ""
    if u.username:
        cred = f"{urllib.parse.unquote(u.username)}:{urllib.parse.unquote(u.password or '')}"
        auth = "Proxy-Authorization: Basic " + base64.b64encode(cred.encode()).decode() + "\r\n"
    return u.hostname, u.port or 3128, auth


async def open_proxy_connection(phost, pport):
    """Connect to upstream proxy preferring IPv6."""
    try:
        infos = await asyncio.get_event_loop().getaddrinfo(
            phost, pport, family=socket.AF_INET6, type=socket.SOCK_STREAM)
        for fam, typ, proto, _, addr in infos:
            try:
                return await asyncio.open_connection(addr[0], addr[1], family=fam, proto=proto)
            except Exception:
                continue
    except Exception:
        pass
    return await asyncio.open_connection(phost, pport)


async def pipe(src, dst):
    try:
        while True:
            data = await src.read(65536)
            if not data:
                break
            dst.write(data)
            await dst.drain()
    except Exception:
        pass
    try:
        dst.close()
    except Exception:
        pass


async def do_connect(pr, pw, pauth, host, port):
    req = f"CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\n{pauth}\r\n"
    pw.write(req.encode())
    await pw.drain()
    head = await asyncio.wait_for(pr.readuntil(b"\r\n\r\n"), timeout=20)
    status = head.split(b"\r\n", 1)[0]
    return b" 200" in status


def extract_sni(data: bytes) -> str | None:
    """Extract SNI hostname from a TLS ClientHello."""
    try:
        if len(data) < 5 or data[0] != 0x16:
            return None
        # skip record header (5), handshake header (4), version (2), random (32)
        p = 5 + 4 + 2 + 32
        if p >= len(data):
            return None
        # session id
        sid_len = data[p]; p += 1 + sid_len
        # cipher suites
        cs_len = int.from_bytes(data[p:p+2], "big"); p += 2 + cs_len
        # compression methods
        cm_len = data[p]; p += 1 + cm_len
        # extensions
        ext_total = int.from_bytes(data[p:p+2], "big"); p += 2
        end = p + ext_total
        while p + 4 <= end and p + 4 <= len(data):
            etype = int.from_bytes(data[p:p+2], "big")
            elen = int.from_bytes(data[p+2:p+4], "big")
            p += 4
            if etype == 0:  # server_name
                # list len (2), then: name_type (1), name_len (2), name
                lp = p + 2
                if data[lp] == 0:
                    nl = int.from_bytes(data[lp+1:lp+3], "big")
                    return data[lp+3:lp+3+nl].decode("ascii", "ignore")
                return None
            p += elen
    except Exception:
        pass
    return None


async def handle_tls(client_r, client_w):
    """Raw TLS in (from DNS remap) -> route by SNI, tunnel upstream via IPv6."""
    peer = client_w.get_extra_info("peername")
    print(f"[tls {peer}] new", flush=True)
    phost, pport, pauth = proxy_info()
    try:
        # Peek ClientHello (don't consume yet)
        hello = await asyncio.wait_for(client_r.read(4096), timeout=10)
        if not hello:
            print(f"[tls {peer}] empty", flush=True)
            client_w.close()
            return
        sni = extract_sni(hello)
        target = sni if sni else "api.modal.com"
        # MQTT brokers use TLS on 8883
        tport = 8883 if target in ("broker.hivemq.com", "test.mosquitto.org") else 443
        print(f"[tls {peer}] SNI={sni} -> {target}:{tport}", flush=True)
        # Re-inject the bytes we consumed
        async def replay(src, dst, first):
            try:
                dst.write(first)
                await dst.drain()
                await pipe(src, dst)
            except Exception:
                pass
        pr, pw = await open_proxy_connection(phost, pport)
        print(f"[tls {peer}] proxy ok", flush=True)
        ok = await do_connect(pr, pw, pauth, target, tport)
        print(f"[tls {peer}] CONNECT {target}:{tport} -> {ok}", flush=True)
        if not ok:
            client_w.close()
            pw.close()
            return
        # pipe with replayed ClientHello on client->proxy direction
        await asyncio.gather(replay(client_r, pw, hello), pipe(pr, client_w))
    except Exception as e:
        print(f"[tls {peer}] err {e}", flush=True)
    finally:
        try:
            client_w.close()
        except Exception:
            pass


async def handle_proxy(client_r, client_w):
    """HTTP CONNECT proxy in -> tunnel to requested host."""
    phost, pport, pauth = proxy_info()
    try:
        head = await asyncio.wait_for(client_r.readuntil(b"\r\n\r\n"), timeout=10)
    except Exception:
        client_w.close()
        return
    try:
        line = head.split(b"\r\n", 1)[0].decode()
        _, target, _ = line.split(" ", 2)
        host, _, port_s = target.partition(":")
        port = int(port_s) if port_s else 443
    except Exception:
        client_w.close()
        return
    try:
        pr, pw = await open_proxy_connection(phost, pport)
        ok = await do_connect(pr, pw, pauth, host, port)
        if not ok:
            client_w.write(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
            await client_w.drain()
            client_w.close()
            return
        client_w.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
        await client_w.drain()
        await asyncio.gather(pipe(client_r, pw), pipe(pr, client_w))
    except Exception:
        pass
    finally:
        try:
            client_w.close()
        except Exception:
            pass


async def main():
    s1 = await asyncio.start_server(handle_tls, "127.0.0.1", LISTEN_TLS)
    s2 = await asyncio.start_server(handle_proxy, "127.0.0.1", LISTEN_PROXY)
    print(f"forwarder: TLS on 127.0.0.1:{LISTEN_TLS}, proxy on 127.0.0.1:{LISTEN_PROXY}", flush=True)
    async with s1, s2:
        await asyncio.gather(s1.serve_forever(), s2.serve_forever())


if __name__ == "__main__":
    asyncio.run(main())
