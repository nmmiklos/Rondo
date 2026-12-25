"""Small valid files that nobody can mistake for real output. Standard library only."""

from __future__ import annotations

import math
import struct
import wave
import zlib
from array import array
from pathlib import Path

_LETTERS = {  # 5x7, one number per row
    "S": (15, 16, 16, 14, 1, 1, 30),
    "I": (14, 4, 4, 4, 4, 4, 14),
    "M": (17, 27, 21, 21, 17, 17, 17),
    "U": (17, 17, 17, 17, 17, 17, 14),
    "L": (16, 16, 16, 16, 16, 16, 31),
    "A": (14, 17, 17, 31, 17, 17, 17),
    "T": (31, 4, 4, 4, 4, 4, 4),
    "E": (31, 16, 16, 30, 16, 16, 31),
    "D": (30, 17, 17, 17, 17, 17, 30),
}
_WORD = "SIMULATED"
_WORD_WIDTH = 6 * len(_WORD) - 1


def write_png(path: Path, width: int, height: int, seed: int) -> None:
    """A colour gradient chosen by ``seed``, with the word SIMULATED across it if there is room."""
    pixel = max(1, width * 3 // 4 // _WORD_WIDTH)
    left, top = (width - _WORD_WIDTH * pixel) // 2, (height - 7 * pixel) // 2
    base = (seed & 0xFF, seed >> 8 & 0xFF, seed >> 16 & 0xFF)
    rows = bytearray()
    block = max(1, pixel // 2)
    for y in range(0, height, block):
        row = bytearray()
        for x in range(width):
            row += bytes(
                ((base[0] + x * 160 // width) % 200, (base[1] + y * 160 // height) % 200, base[2] % 200)
            )
        for y_line in range(y, min(y + block, height)):
            line = bytearray(row)
            letter_row = (y_line - top) // pixel
            if left >= 0 and 0 <= letter_row < 7:
                for index, letter in enumerate(_WORD):
                    for column in range(5):
                        if _LETTERS[letter][letter_row] >> (4 - column) & 1:
                            start = (left + (index * 6 + column) * pixel) * 3
                            line[start : start + pixel * 3] = b"\xff" * (pixel * 3)
            rows += b"\0" + line
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(bytes(rows), 6))
        + _chunk(b"IEND", b"")
    )


def _chunk(kind: bytes, body: bytes) -> bytes:
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


def write_wav(path: Path, seconds: float, *, pitch_hz: float = 440.0, rate: int = 22_050) -> None:
    """A quiet beep."""
    samples = array(
        "h", (int(3000 * math.sin(math.tau * pitch_hz * n / rate)) for n in range(int(seconds * rate)))
    )
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        audio.writeframes(samples.tobytes())
