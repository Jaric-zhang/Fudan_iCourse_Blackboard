"""Locate physical writing surfaces, then read the originals at crop resolution."""
import base64
import io
import json
import math
import os
import re
import time

from PIL import Image, ImageOps
import requests


LOCATE = """Locate the physical chalkboards/whiteboards on the classroom wall, including
boards behind the instructor or beside a projection. Ignore projected slides, monitors,
screenshares and people. Return only JSON {"boards":[[left,top,right,bottom], ...]}.
Coordinates are integers on a 0..1000 scale relative to this image. Give one tight box per
physical board panel, maximum four. For a slide-only scene return an empty list."""

READ = """Transcribe only visible handwritten mathematical expressions on this physical
classroom board, reading top to bottom, left to right. Ignore the instructor, slides,
projected material, captions, posters and printed text. Return exactly one JSON object:
{"status":"readable","formulas":[{"latex":"x^2","uncertain":false}]}.
Replace the example with actual visible writing. The status must be readable, blank,
unreadable, or no_board. Do not infer hidden symbols or supply missing lines. Mark partly legible
expressions uncertain and use \\square for an unknown symbol. If no expression can be
read return an empty array. Escape LaTeX backslashes for JSON."""

VISION_MODELS = (
    "Qwen/Qwen3.5-35B-A3B", "Qwen/Qwen3.5-27B", "Qwen/Qwen3.5-122B-A10B",
    "Qwen/Qwen3.5-397B-A17B", "Qwen/Qwen3-VL-32B-Instruct", "Qwen/Qwen3-VL-8B-Instruct",
    "PaddlePaddle/ERNIE-4.5-VL-28B-A3B-PT",
)


def catalog_choice(catalog):
    available = {entry.get("id") for entry in catalog.get("data", [])}
    for name in VISION_MODELS:
        if name in available:
            return name
    raise ValueError("No recognized vision model in the live catalog; specify an available image-capable model.")


def boxes(payload):
    entries = payload.get("boards") if isinstance(payload, dict) else payload
    if not isinstance(entries, list) or len(entries) > 4:
        raise ValueError("Invalid board list")
    result = []
    for entry in entries:
        if isinstance(entry, dict):
            label = str(entry.get("label", "")).lower()
            if label and not re.search(r"board|黑板|白板|板书", label):
                continue
            entry = entry.get("bbox_2d", entry.get("bbox", entry.get("box")))
        if not isinstance(entry, list) or len(entry) != 4 or not all(type(n) in (int, float) and math.isfinite(n) for n in entry):
            raise ValueError("Invalid board box")
        if max(entry) <= 1 and any(0 < n < 1 for n in entry):
            entry = [n * 1000 for n in entry]
        entry = [round(n) for n in entry]
        x, y, right, bottom = entry
        if not (0 <= x < right <= 1000 and 0 <= y < bottom <= 1000):
            raise ValueError("Board coordinates are outside the image")
        result.append(entry)
    return result


def parse_reply(content):
    if isinstance(content, list):
        content = "".join(item.get("text", "") for item in content if isinstance(item, dict))
    if not isinstance(content, str) or not content.strip():
        raise ValueError("empty output")
    text = content.rsplit("</think>", 1)[-1].strip()
    start = re.search(r"[\[{]", text)
    if not start:
        raise ValueError("no JSON object")
    value, _ = json.JSONDecoder().raw_decode(text[start.start():])
    return value


def reading(payload):
    if isinstance(payload, list):
        items, status = payload, None
    elif isinstance(payload, dict):
        status = payload.get("status")
        items = payload.get("formulas", payload.get("expressions"))
        if items is None and status in {"blank", "unreadable", "no_board"}:
            items = []
    else:
        raise ValueError("Invalid reading root")
    if status is None and isinstance(items, list) and items:
        status = "readable"
    if status not in {"readable", "blank", "unreadable", "no_board"} or not isinstance(items, list):
        raise ValueError("Invalid reading")
    if (status == "readable") != bool(items):
        raise ValueError("Inconsistent formula status")
    result = []
    for item in items:
        if isinstance(item, str):
            item = {"latex": item}
        if not isinstance(item, dict):
            raise ValueError("Invalid formula record")
        tex = item.get("latex", item.get("formula"))
        if not isinstance(tex, str) or not tex.strip() or any(ord(char) < 32 for char in tex):
            raise ValueError("Malformed LaTeX text")
        # Absent or ambiguous confidence always requests human review.
        result.append({"latex": tex.strip(), "uncertain": item.get("uncertain") is not False})
    return {"status": status, "formulas": result}


def crop(image, box):
    x, y, right, bottom = box
    w, h = image.size
    left, top = min(w - 1, x * w // 1000), min(h - 1, y * h // 1000)
    return image.crop((left, top, max(left + 1, (right * w + 999) // 1000),
                        max(top + 1, (bottom * h + 999) // 1000)))


class BoardReader:
    def __init__(self, model):
        self.model = model
        self.alternate = None
        self.key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
        if not self.key:
            raise ValueError("Set DASHSCOPE_API_KEY to the repository's ModelScope key.")
        base = os.getenv("DASHSCOPE_BASE_URL", "https://api-inference.modelscope.cn/v1/").rstrip("/")
        self.endpoint = base + "/chat/completions"
        if model == "auto":
            reply = requests.get(base + "/models", headers={"Authorization": "Bearer " + self.key}, timeout=(12, 30))
            reply.raise_for_status()
            catalog = reply.json()
            self.model = catalog_choice(catalog)
            available = {entry.get("id") for entry in catalog.get("data", [])}
            self.alternate = next((m for m in VISION_MODELS
                                   if m != self.model and m in available), None)
        print(f"Vision model: {self.model}", flush=True)

    def ask(self, image, prompt, validate, limit):
        try:
            return self._request(image, prompt, validate, limit)
        except RuntimeError as exc:
            if not self.alternate or any(code in str(exc) for code in ("HTTP 401", "HTTP 403", "HTTP 429")):
                raise
            print(f"Primary vision model failed: {exc}. Trying {self.alternate}.", flush=True)
            primary = self.model
            self.model, self.alternate = self.alternate, None
            try:
                return self._request(image, prompt, validate, limit)
            except RuntimeError:
                self.model = primary
                raise

    def _request(self, image, prompt, validate, limit):
        view = image.copy()
        view.thumbnail((limit, limit), Image.Resampling.LANCZOS)
        jpeg = io.BytesIO()
        view.convert("RGB").save(jpeg, "JPEG", quality=91)
        data = base64.b64encode(jpeg.getvalue()).decode("ascii")
        body = {"model": self.model, "temperature": 0, "max_tokens": 1800,
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + data}},
                    {"type": "text", "text": prompt}]}]}
        if self.model.startswith("Qwen/Qwen3.5-"):
            body["enable_thinking"] = False
        for attempt in range(3):
            try:
                response = requests.post(self.endpoint, headers={"Authorization": "Bearer " + self.key},
                                         json=body, timeout=(12, 100))
                if response.status_code in {429, 500, 502, 503, 504} and attempt < 2:
                    time.sleep(2 ** (attempt + 1))
                    continue
                if response.status_code != 200:
                    try:
                        error = response.json().get("error", {})
                        raw_code = error.get("code") if isinstance(error, dict) else None
                        code = str(raw_code) if re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", str(raw_code)) else "unspecified"
                    except ValueError:
                        code = "unspecified"
                    raise RuntimeError(f"Vision API HTTP {response.status_code} ({code}) for model {self.model}")
                item = response.json()["choices"][0]
                finish = str(item.get("finish_reason", "unknown"))
                reply = item["message"].get("content")
                try:
                    value = parse_reply(reply)
                    return validate(value)
                except (ValueError, TypeError, KeyError) as exc:
                    # Only report structure, never model text or image data.
                    safe_finish = finish if finish in {"stop", "length", "content_filter"} else "other"
                    detail = f"{validate.__name__}, {type(exc).__name__}, finish={safe_finish}, output_chars={len(reply or '')}"
                    if attempt == 2:
                        raise RuntimeError(f"Vision output could not be parsed ({detail}).") from None
                    print(f"Retrying vision output ({detail}).", flush=True)
            except (requests.RequestException, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
                if attempt == 2:
                    raise RuntimeError(f"Vision response failed ({validate.__name__}, {type(exc).__name__}).") from None
                time.sleep(2 ** attempt)

    def locate(self, frame):
        return self.ask(frame, LOCATE, boxes, 1280)

    def analyze(self, frame, roi, evidence, tag):
        image = ImageOps.exif_transpose(frame).convert("RGB")
        areas = [roi] if roi else self.locate(image)
        panels = []
        for i, area in enumerate(areas):
            region = crop(image, area)
            result = self.ask(region, READ, reading, 2048)
            if result["status"] == "no_board":
                continue
            filename = f"{tag}-{i + 1}.jpg"
            region.save(evidence / filename, "JPEG", quality=93)
            panels.append({**result, "box_1000": area, "image": "boards/" + filename, "model": self.model})
        return panels
