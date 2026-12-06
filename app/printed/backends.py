"""Printed Arabic OCR backends: an OpenAI-compatible server (vLLM, the default), or the model in this process.

Model: SalahALHaismawi/Nuqta-Arabic-OCR-4B, a fine-tune of Qwen3.5-4B for Arabic documents (Apache-2.0). Everything
below follows its model card (README at the pinned revision):
- the prompts, verbatim (`PROMPTS`);
- the input size (`prepare`): page-shaped images resized to about 2.4 MP, crops kept, all capped at 2.4 MP;
- thinking disabled (the chat template opens a <think> block otherwise), greedy decoding, up to 8192 new tokens.

The model gives no confidence, so none is reported (`confidence: null`); the service cross-checks its reading with
PaddleOCR's instead (app/printed/crosscheck.py). Never logs prompts, images or model output: only timings and status.
"""

import base64
import logging
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Protocol

import cv2
import httpx
import numpy as np

from app.config import Settings
from app.handwriting.backends import deps_installed, model_cached

log = logging.getLogger(__name__)

# The model card's prompts ("Prompts and settings"), verbatim
PROMPTS = {
    "as-written": "Transcribe the Arabic text in this image exactly as written. Include only the diacritics "
                  "(tashkeel) that are visible in the image.",
    "bare": "Transcribe the Arabic text in this image without any diacritics.",
    "markdown": "Convert this document to Markdown: headings, paragraphs, lists and tables in reading order. Include "
                "only the diacritics visible in the image.",
}
# A leading reasoning block, closed or cut off at max_tokens (unclosed: all of it is reasoning, none is text). Thinking
# is switched off, but a server may still open the block; same rule as Azm-OCR's Nuqta profile (reader_profile.py).
_THINK = re.compile(r"\A\s*<think>(?:.*?</think>|.*\Z)\s*", re.DOTALL)
# The repo has processor_config.json (no preprocessor_config.json)
REQUIRED_FILES = ("config.json", "processor_config.json", "tokenizer_config.json")


class PrintedUnavailable(RuntimeError):
    """The printed Arabic model can't be used right now (disabled, not installed, not downloaded, unreachable).
    The message is safe to return to API clients: it never contains document content."""

    code = "printed_ar_unavailable"


@dataclass(frozen=True)
class PrintedOutput:
    text: str  # as the model produced it (special tokens removed)
    ms: int
    tokens: int | None = None
    finish_reason: str | None = None  # "stop", or "length" when max_new_tokens cut the output off


class PrintedBackend(Protocol):
    name: str

    def transcribe(self, img_bgr: np.ndarray) -> PrintedOutput: ...

    def info(self) -> dict: ...

    def status(self) -> dict: ...

    def load(self) -> Any: ...


def prepare(img_bgr: np.ndarray, max_pixels: int) -> np.ndarray:
    """The model card's recommended input size: page-shaped images (aspect ratio <= 2, short side >= 450 px) are
    resized to about `max_pixels` (its 2.4 MP training size, up or down), crops keep their size, and every image is
    capped at `max_pixels`. Lanczos, as in the card."""
    from PIL import Image

    h, w = img_bgr.shape[:2]
    page = max(w, h) <= 2 * min(w, h) and min(w, h) >= 450
    if not (page or w * h > max_pixels):
        return img_bgr
    k = (max_pixels / (w * h)) ** 0.5
    size = (max(32, int(w * k)), max(32, int(h * k)))
    if size == (w, h):
        return img_bgr
    rgb = Image.fromarray(np.ascontiguousarray(img_bgr[:, :, ::-1]))
    return np.ascontiguousarray(np.asarray(rgb.resize(size, Image.LANCZOS))[:, :, ::-1])


def png_data_url(img_bgr: np.ndarray) -> str:
    """Lossless: JPEG artefacts on small Arabic dots and diacritics could change what the model reads."""
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise PrintedUnavailable("could not encode the page image")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def prompt_of(s: Settings) -> str:
    return PROMPTS[s.printed_ar_prompt_mode]


# --- OpenAI-compatible server (vLLM) ---------------------------------------------------------------------------------

class OpenAIBackend:
    name = "openai"

    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None = None):
        self.s = settings
        headers = {"Authorization": f"Bearer {settings.printed_ar_api_key}"} if settings.printed_ar_api_key else {}
        self.http = httpx.Client(base_url=settings.printed_ar_base_url, timeout=settings.printed_ar_timeout_s,
                                 transport=transport, headers=headers)

    def close(self) -> None:
        self.http.close()

    def load(self) -> None:  # the server holds the model
        return None

    def request_body(self, img_bgr: np.ndarray) -> dict:
        image = {"type": "image_url", "image_url": {"url": png_data_url(img_bgr)}}
        return {
            "model": self.s.printed_ar_served_name,
            "messages": [{"role": "user", "content": [image, {"type": "text", "text": prompt_of(self.s)}]}],
            # explicit on every call: greedy, never the server's defaults
            "temperature": 0,
            "top_p": 1,
            "top_k": 1,  # vLLM extension; as Azm-OCR calls the hosted Nuqta (greedy)
            "max_tokens": self.s.printed_ar_max_new_tokens,
            "chat_template_kwargs": {"enable_thinking": False},  # vLLM extension of the OpenAI API
        }

    def transcribe(self, img_bgr: np.ndarray) -> PrintedOutput:
        body = self.request_body(img_bgr)
        t0 = time.perf_counter()
        try:
            r = self.http.post("/chat/completions", json=body)
            r.raise_for_status()
            data = r.json()
            choice = data["choices"][0]
            text = _THINK.sub("", choice["message"].get("content") or "", count=1)
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as e:
            log.error("printed transcribe backend=openai failed error=%s", type(e).__name__)
            raise PrintedUnavailable(f"the printed Arabic model server failed ({type(e).__name__})") from e
        ms = round((time.perf_counter() - t0) * 1000)
        tokens = (data.get("usage") or {}).get("completion_tokens")
        log.info("printed transcribe backend=openai ms=%d tokens=%s", ms, tokens)
        return PrintedOutput(text, ms, tokens, choice.get("finish_reason"))

    def info(self) -> dict:
        return {"backend": self.name, "name": self.s.printed_ar_model, "revision": self.s.printed_ar_revision or None,
                "servedName": self.s.printed_ar_served_name, "device": None}

    def status(self) -> dict:
        try:
            r = self.http.get("/models", timeout=3)
            r.raise_for_status()
            served = {m.get("id") for m in r.json().get("data", [])}
            return {"backend": self.name, "reachable": True, "modelServed": self.s.printed_ar_served_name in served}
        except (httpx.HTTPError, ValueError, AttributeError, TypeError):
            return {"backend": self.name, "reachable": False, "modelServed": False}


# --- transformers (in process) ---------------------------------------------------------------------------------------

@dataclass
class Loaded:
    """What `TransformersBackend` needs from torch/transformers; tests pass fakes."""
    model: Any
    processor: Any
    device: str
    dtype: str
    inference_mode: Any  # callable() -> context manager


def pick_dtype(setting: str, device: str, bf16_supported: bool) -> str:
    if setting != "auto":
        return setting
    if device != "cuda":
        return "float32"  # most CPUs have no fast bf16 matmul
    return "bfloat16" if bf16_supported else "float16"  # T4 (Turing) has no bf16


def load_transformers(s: Settings) -> Loaded:
    if not deps_installed():
        raise PrintedUnavailable("the printed Arabic model needs torch and transformers: uv sync --extra handwriting")
    if not model_cached(s.printed_ar_model, REQUIRED_FILES, s.printed_ar_revision):
        raise PrintedUnavailable("the printed Arabic model is not downloaded: "
                                 "uv run python -m app.cli download-printed-model")
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    device = s.printed_ar_device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise PrintedUnavailable("PRINTED_AR_DEVICE=cuda but no CUDA device is available")
    dtype = pick_dtype(s.printed_ar_dtype, device, device == "cuda" and torch.cuda.is_bf16_supported())
    rev = s.printed_ar_revision or None
    t0 = time.perf_counter()
    model = AutoModelForImageTextToText.from_pretrained(
        s.printed_ar_model, revision=rev, dtype=getattr(torch, dtype), local_files_only=True).to(device).eval()
    processor = AutoProcessor.from_pretrained(s.printed_ar_model, revision=rev, local_files_only=True)
    log.info("printed model loaded device=%s dtype=%s ms=%d", device, dtype, (time.perf_counter() - t0) * 1000)
    return Loaded(model, processor, device, dtype, torch.inference_mode)


class TransformersBackend:
    """One page at a time (a lock): the GPU is shared with PaddleOCR and the text LLM."""
    name = "transformers"

    def __init__(self, settings: Settings, loader=load_transformers):
        self.s = settings
        self._loader = loader
        self._lock = threading.Lock()  # loading
        self._run = threading.Lock()  # generating
        self._loaded: Loaded | None = None
        self._error: str | None = None

    def load(self) -> Loaded:
        with self._lock:
            if self._loaded is None:
                try:
                    self._loaded = self._loader(self.s)
                    self._error = None
                except PrintedUnavailable as e:
                    self._error = str(e)
                    raise
                except Exception as e:  # noqa: BLE001 - e.g. out of memory, corrupt weights; never the document
                    self._error = f"the printed Arabic model could not be loaded ({type(e).__name__})"
                    log.error("printed model load failed error=%s", type(e).__name__)
                    raise PrintedUnavailable(self._error) from e
            return self._loaded

    def transcribe(self, img_bgr: np.ndarray) -> PrintedOutput:
        from PIL import Image

        m = self.load()
        with self._run:
            t0 = time.perf_counter()
            image = Image.fromarray(np.ascontiguousarray(img_bgr[:, :, ::-1]))  # BGR -> RGB
            messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                     {"type": "text", "text": prompt_of(self.s)}]}]
            try:
                inputs = m.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                         return_dict=True, return_tensors="pt",
                                                         enable_thinking=False).to(m.device)
                with m.inference_mode():
                    out = m.model.generate(**inputs, max_new_tokens=self.s.printed_ar_max_new_tokens,
                                           do_sample=False, num_beams=1)
            except Exception as e:  # noqa: BLE001 - e.g. CUDA out of memory; never the document
                log.error("printed transcribe backend=transformers failed error=%s", type(e).__name__)
                raise PrintedUnavailable(f"the printed Arabic model failed ({type(e).__name__})") from e
            new = out[:, inputs["input_ids"].shape[1]:]
            text = m.processor.decode(new[0], skip_special_tokens=True)
            n = int(new.shape[1])
            eos = m.model.generation_config.eos_token_id
            eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
            cut = n >= self.s.printed_ar_max_new_tokens and (n == 0 or int(new[0, -1]) not in eos)
            ms = round((time.perf_counter() - t0) * 1000)
        log.info("printed transcribe backend=transformers ms=%d tokens=%d", ms, n)
        return PrintedOutput(text, ms, n, "length" if cut else "stop")

    def info(self) -> dict:
        m = self._loaded
        return {"backend": self.name, "name": self.s.printed_ar_model, "revision": self.s.printed_ar_revision or None,
                "servedName": None, "device": m.device if m else None}

    def status(self) -> dict:
        return {"backend": self.name, "depsInstalled": deps_installed(),
                "modelDownloaded": model_cached(self.s.printed_ar_model, REQUIRED_FILES, self.s.printed_ar_revision),
                "loaded": self._loaded is not None, "error": self._error}


def make_backend(s: Settings) -> PrintedBackend:
    return OpenAIBackend(s) if s.printed_ar_backend == "openai" else TransformersBackend(s)
