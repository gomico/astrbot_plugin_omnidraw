"""Local visual similarity checks for generated images."""

import base64
from dataclasses import dataclass
from io import BytesIO
from typing import Iterable, Optional

import aiohttp
from PIL import Image, ImageOps


DHASH_SIZE = 8
DHASH_WIDTH = DHASH_SIZE + 1
DHASH_HEIGHT = DHASH_SIZE


@dataclass(frozen=True)
class SimilarityCheckResult:
    matched: bool
    distance: Optional[int] = None
    ref_index: Optional[int] = None


def _as_ref_list(refs: Iterable[str]) -> list[str]:
    seen = set()
    result = []
    for ref in refs:
        value = str(ref or "").strip()
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _decode_data_url(value: str) -> bytes:
    if "," not in value:
        raise ValueError("invalid image data URL")
    return base64.b64decode(value.split(",", 1)[1], validate=False)


async def _read_image_bytes(image_ref: str, session: aiohttp.ClientSession) -> bytes:
    lowered = image_ref.lower()
    if lowered.startswith("data:image"):
        return _decode_data_url(image_ref)
    if lowered.startswith("http://") or lowered.startswith("https://"):
        timeout = aiohttp.ClientTimeout(total=15)
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            )
        }
        async with session.get(image_ref, headers=headers, timeout=timeout) as resp:
            if resp.status != 200:
                raise RuntimeError(f"download failed with status {resp.status}")
            return await resp.read()
    with open(image_ref, "rb") as image_file:
        return image_file.read()


def dhash_bytes(image_bytes: bytes) -> int:
    """Return a 64-bit dHash for an image byte payload."""
    with Image.open(BytesIO(image_bytes)) as image:
        normalized = ImageOps.exif_transpose(image).convert("L")
        resampling = getattr(Image, "Resampling", Image).LANCZOS
        resized = normalized.resize((DHASH_WIDTH, DHASH_HEIGHT), resampling)
        if hasattr(resized, "get_flattened_data"):
            pixels = list(resized.get_flattened_data())
        else:
            pixels = list(resized.getdata())

    value = 0
    for row in range(DHASH_HEIGHT):
        offset = row * DHASH_WIDTH
        for col in range(DHASH_SIZE):
            value <<= 1
            if pixels[offset + col] > pixels[offset + col + 1]:
                value |= 1
    return value


def hamming_distance(left: int, right: int) -> int:
    return int(left ^ right).bit_count()


async def compare_image_to_refs(
    image_ref: str,
    reference_images: Iterable[str],
    session: aiohttp.ClientSession,
    threshold: int,
) -> SimilarityCheckResult:
    """Compare one generated image with reference images using dHash."""
    refs = _as_ref_list(reference_images)
    if not image_ref or not refs:
        return SimilarityCheckResult(matched=False)

    normalized_threshold = max(0, min(20, int(threshold)))
    generated_hash = dhash_bytes(await _read_image_bytes(str(image_ref), session))

    best_distance: Optional[int] = None
    best_index: Optional[int] = None
    for index, ref in enumerate(refs, start=1):
        ref_hash = dhash_bytes(await _read_image_bytes(ref, session))
        distance = hamming_distance(generated_hash, ref_hash)
        if best_distance is None or distance < best_distance:
            best_distance = distance
            best_index = index
        if distance <= normalized_threshold:
            return SimilarityCheckResult(matched=True, distance=distance, ref_index=index)

    return SimilarityCheckResult(matched=False, distance=best_distance, ref_index=best_index)
