"""
placeholder.py - makes a small pretend camera picture (a PNG) with ONLY the
Python standard library. Used by MOCK_EVENTS=1 mode and tools/mock_protect.py so
the camera feed panel can be tested without a real UniFi console.

The picture is a dark blue gradient (a different tint for each camera) with:
  * a glowing bar that slides across once every 10 seconds
  * a row of little squares that count the seconds in binary
So when the panel refreshes about once a second you can SEE it change.
Nothing is ever saved to disk.
"""
import struct
import time
import zlib


def _chunk(kind, data):
    """One PNG chunk: length + type + data + CRC check number."""
    return (struct.pack(">I", len(data)) + kind + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))


def make_png(seed_text="camera", width=480, height=270, now=None):
    now = time.time() if now is None else now
    seed = zlib.crc32(seed_text.encode("utf-8"))
    tint = (seed % 60, (seed >> 8) % 80 + 40, (seed >> 16) % 90 + 110)   # each camera gets its own colour
    bar_x = int((now % 10) / 10 * width)                                  # the sliding bar
    secs = int(now) % 256                                                 # the binary second counter
    rows = []
    for y in range(height):
        fade = 0.25 + 0.75 * (y / height)
        row = bytearray(b"\x00")                                          # PNG "filter: none" byte per row
        for x in range(width):
            r, g, b = (int(c * fade * 0.5) for c in tint)
            d = abs(x - bar_x)
            if d < 18:                                                    # bright glowing bar
                k = 1 - d / 18
                r, g, b = (min(255, int(v + k * 200)) for v in (r, g, b))
            if 20 <= y < 36 and 20 <= x < 20 + 8 * 22:                    # 8 squares = 8 bits of the seconds
                bit = (x - 20) // 22
                if (x - 20) % 22 < 16:
                    on = (secs >> (7 - bit)) & 1
                    r, g, b = (90, 255, 160) if on else (30, 50, 60)
            row += bytes((r, g, b))
        rows.append(bytes(row))
    raw = b"".join(rows)
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)        # 8-bit RGB
    return (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", header)
            + _chunk(b"IDAT", zlib.compress(raw, 6)) + _chunk(b"IEND", b""))
