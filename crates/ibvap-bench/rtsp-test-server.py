#!/usr/bin/env python3
"""Local RTSP H.264 test server for IBVAP-rs Phase 4 (no external camera).

Serves a golden MP4's H.264 samples over RTSP/1.0, RTP-over-TCP
interleaved, RFC 6184 packetization (single NAL + FU-A), looping at
the file's fps. Multiple concurrent clients (10-stream test connects
10x to the same URL). This is a test fixture, not a product server:
no auth, no RTCP handling beyond ignoring interleaved RTCP, no UDP.

Usage: rtsp-test-server.py <video.mp4> [port] [fps]
"""
import base64
import socket
import struct
import sys
import threading
import time


def read_boxes(f, end):
    while f.tell() < end:
        hdr = f.read(8)
        if len(hdr) < 8:
            return
        size, typ = struct.unpack(">I4s", hdr)
        start = f.tell() - 8
        if size == 1:
            size = struct.unpack(">Q", f.read(8))[0]
        elif size == 0:
            size = end - start
        yield typ.decode("latin1"), start, size
        f.seek(start + size)


def find_box(f, path, start, end):
    for typ, s, size in read_boxes(f, end):
        if typ == path[0]:
            if len(path) == 1:
                return s, size
            hdr = 16 if size > 0xFFFFFFFF else 8
            return find_box(f, path[1:], s + hdr, s + size)
    return None


def parse_mp4(path):
    """Return (sps, pps, samples) where samples = list of [nal, ...]."""
    import os
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        moov = find_box(f, ["moov"], 0, size)
        assert moov, "no moov"
        # find avcC anywhere under moov (single video track assumed)
        f.seek(moov[0])
        blob = f.read(moov[1])
        i = blob.find(b"avcC")
        assert i > 0, "no avcC (not H.264?)"
        cfg = blob[i + 4:]
        # avcC: ver,profile,compat,level,lenSizeMinusOne(2bits),
        # numSPS(5bits), spsLen(2), sps, numPPS(1), ppsLen(2), pps
        length_size = (cfg[4] & 0x03) + 1
        num_sps = cfg[5] & 0x1F
        off = 6
        sps = None
        for _ in range(num_sps):
            ln = struct.unpack(">H", cfg[off:off + 2])[0]
            sps = cfg[off + 2:off + 2 + ln]
            off += 2 + ln
        num_pps = cfg[off]; off += 1
        pps = None
        for _ in range(num_pps):
            ln = struct.unpack(">H", cfg[off:off + 2])[0]
            pps = cfg[off + 2:off + 2 + ln]
            off += 2 + ln
        # sample table: stsz + stco/co64 + stsc + stts not needed (fps arg)
        def box_data(name):
            j = blob.find(name.encode())
            assert j > 0, f"no {name}"
            sz = struct.unpack(">I", blob[j - 4:j])[0]
            return blob[j + 4:j - 4 + sz]
        stsz = box_data("stsz")
        sample_size, count = struct.unpack(">II", stsz[4:12])
        sizes = [sample_size] * count if sample_size else [
            struct.unpack(">I", stsz[12 + 4 * k:16 + 4 * k])[0]
            for k in range(count)]
        # chunk offsets
        try:
            stco = box_data("stco")
            nch = struct.unpack(">I", stco[4:8])[0]
            offsets = [struct.unpack(">I", stco[8 + 4 * k:12 + 4 * k])[0]
                       for k in range(nch)]
        except AssertionError:
            co64 = box_data("co64")
            nch = struct.unpack(">I", co64[4:8])[0]
            offsets = [struct.unpack(">Q", co64[8 + 8 * k:16 + 8 * k])[0]
                       for k in range(nch)]
        stsc = box_data("stsc")
        nent = struct.unpack(">I", stsc[4:8])[0]
        entries = [struct.unpack(">III", stsc[8 + 12 * k:20 + 12 * k])
                   for k in range(nent)]
        # samples per chunk
        spc = []
        for ci in range(len(offsets)):
            cur = entries[0][1]
            for first_chunk, per, _ in entries:
                if ci + 1 >= first_chunk:
                    cur = per
            spc.append(cur)
        samples = []
        si = 0
        for ci, off0 in enumerate(offsets):
            pos = off0
            for _ in range(spc[ci]):
                if si >= count:
                    break
                f.seek(pos)
                raw = f.read(sizes[si])
                nals = []
                p = 0
                while p + length_size <= len(raw):
                    ln = int.from_bytes(raw[p:p + length_size], "big")
                    p += length_size
                    nals.append(raw[p:p + ln])
                    p += ln
                samples.append(nals)
                pos += sizes[si]
                si += 1
        return sps, pps, samples


def parse_annexb(path):
    """Split Annex-B stream into (sps, pps, samples[[nal,...],...]).
    A new sample starts at a slice NAL (type 1/5) when the current
    sample already has a slice."""
    data = open(path, "rb").read()
    nals = []
    i = 0
    starts = []
    while True:
        j = data.find(b"\x00\x00\x00\x01", i)
        if j < 0:
            break
        starts.append((j, 4))
        i = j + 4
    # also 3-byte start codes not part of 4-byte
    for k, (pos, ln) in enumerate(starts):
        end = starts[k + 1][0] if k + 1 < len(starts) else len(data)
        nal = data[pos + ln:end].rstrip(b"\x00")
        if nal:
            nals.append(nal)
    sps = next(n for n in nals if (n[0] & 0x1F) == 7)
    pps = next(n for n in nals if (n[0] & 0x1F) == 8)
    samples, cur, cur_has_slice = [], [], False
    for nal in nals:
        t = nal[0] & 0x1F
        if t in (1, 5) and cur_has_slice:
            samples.append(cur)
            cur, cur_has_slice = [], False
        if t in (7, 8):
            continue  # sent in-band by server before IDR + in SDP
        cur.append(nal)
        if t in (1, 5):
            cur_has_slice = True
    if cur:
        samples.append(cur)
    return sps, pps, samples


class Client(threading.Thread):
    def __init__(self, conn, addr, sps, pps, samples, fps):
        super().__init__(daemon=True)
        self.conn, self.addr = conn, addr
        self.sps, self.pps, self.samples, self.fps = sps, pps, samples, fps
        self.seq = 0
        self.ssrc = 0x12345678

    def send_rtp(self, payload, ts, marker):
        hdr = struct.pack(">BBHII", 0x80, (0x80 if marker else 0) | 96,
                          self.seq & 0xFFFF, ts & 0xFFFFFFFF, self.ssrc)
        pkt = hdr + payload
        self.conn.sendall(b"$" + bytes([0]) + struct.pack(">H", len(pkt)) + pkt)
        self.seq += 1

    def send_nal(self, nal, ts, last):
        mtu = 1200
        if len(nal) <= mtu:
            self.send_rtp(nal, ts, last)
            return
        # FU-A
        hdr0, hdr1 = nal[0], nal[1:]
        fu_indicator = (hdr0 & 0xE0) | 28
        nal_type = hdr0 & 0x1F
        chunks = [hdr1[i:i + mtu - 2] for i in range(0, len(hdr1), mtu - 2)]
        for i, ch in enumerate(chunks):
            fu_header = nal_type
            if i == 0:
                fu_header |= 0x80
            if i == len(chunks) - 1:
                fu_header |= 0x40
            self.send_rtp(bytes([fu_indicator, fu_header]) + ch, ts,
                          last and i == len(chunks) - 1)

    def respond(self, cseq, extra="", body=b""):
        head = (f"RTSP/1.0 200 OK\r\nCSeq: {cseq}\r\n{extra}"
                f"Content-Length: {len(body)}\r\n\r\n").encode()
        self.conn.sendall(head + body)

    def run(self):
        buf = b""
        playing = False
        session = "12345678"
        try:
            self.conn.settimeout(30)
            while not playing:
                while b"\r\n\r\n" not in buf:
                    data = self.conn.recv(4096)
                    if not data:
                        return
                    buf += data
                req, buf = buf.split(b"\r\n\r\n", 1)
                lines = req.decode("latin1").split("\r\n")
                method = lines[0].split(" ")[0]
                cseq = "0"
                for ln in lines[1:]:
                    if ln.lower().startswith("cseq:"):
                        cseq = ln.split(":", 1)[1].strip()
                if method == "OPTIONS":
                    self.respond(cseq, "Public: OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN\r\n")
                elif method == "DESCRIBE":
                    sprop = (base64.b64encode(self.sps).decode() + "," +
                             base64.b64encode(self.pps).decode())
                    sdp = (
                        "v=0\r\n"
                        "o=- 0 0 IN IP4 127.0.0.1\r\n"
                        "s=IBVAP test\r\n"
                        "c=IN IP4 127.0.0.1\r\n"
                        "t=0 0\r\n"
                        "a=control:*\r\n"
                        "m=video 0 RTP/AVP 96\r\n"
                        "a=rtpmap:96 H264/90000\r\n"
                        f"a=fmtp:96 packetization-mode=1;sprop-parameter-sets={sprop}\r\n"
                        f"a=framerate:{self.fps}\r\n"
                        "a=control:trackID=0\r\n"
                    ).encode()
                    self.respond(cseq, "Content-Type: application/sdp\r\n", sdp)
                elif method == "SETUP":
                    self.respond(cseq,
                                 "Transport: RTP/AVP/TCP;unicast;interleaved=0-1\r\n"
                                 f"Session: {session}\r\n")
                elif method == "PLAY":
                    self.respond(cseq,
                                 f"Session: {session}\r\n"
                                 "RTP-Info: url=trackID=0;seq=0;rtptime=0\r\n")
                    playing = True
                elif method == "TEARDOWN":
                    self.respond(cseq)
                    return
                else:
                    self.respond(cseq)
            # stream loop, paced; also drain client keepalives non-blocking
            self.conn.setblocking(False)
            ts = 0
            step = int(90000 / self.fps)
            idx = 0
            next_t = time.monotonic()
            while True:
                nals = self.samples[idx % len(self.samples)]
                # SPS/PPS in-band before keyframes (IDR type 5)
                is_idr = any(n and (n[0] & 0x1F) == 5 for n in nals)
                send = ([self.sps, self.pps] if is_idr else []) + nals
                for i, nal in enumerate(send):
                    self.send_nal(nal, ts, i == len(send) - 1)
                idx += 1
                ts += step
                next_t += 1.0 / self.fps
                delay = next_t - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                else:
                    next_t = time.monotonic()
                try:
                    data = self.conn.recv(4096)
                    if data == b"":
                        return
                    # answer keepalive OPTIONS if present
                    if b"OPTIONS" in data:
                        cseq = "0"
                        for ln in data.decode("latin1").split("\r\n"):
                            if ln.lower().startswith("cseq:"):
                                cseq = ln.split(":", 1)[1].strip()
                        self.respond(cseq, "Public: OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN\r\n")
                except BlockingIOError:
                    pass
        except (ConnectionError, OSError, socket.timeout):
            return
        finally:
            try:
                self.conn.close()
            except OSError:
                pass


def main():
    video = sys.argv[1]
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 8554
    fps = float(sys.argv[3]) if len(sys.argv) > 3 else 24.0
    if video.endswith(".h264"):
        sps, pps, samples = parse_annexb(video)
    else:
        sps, pps, samples = parse_mp4(video)
    print(f"sps={len(sps)}B pps={len(pps)}B samples={len(samples)} "
          f"fps={fps} port={port}", flush=True)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(32)
    print(f"rtsp://127.0.0.1:{port}/cam", flush=True)
    while True:
        conn, addr = srv.accept()
        Client(conn, addr, sps, pps, samples, fps).start()


if __name__ == "__main__":
    main()
