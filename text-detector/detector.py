"""v3c 추론 진입점. 분할된 FP16 가중치를 합친 뒤 AI 확률을 반환한다."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"
THRESHOLD = 0.50
MAX_LENGTH = 128

_CONTROL_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F-\x9F]")
_ZERO_WIDTH_RE = re.compile("[\u200b\u200c\u200d\ufeff]")
_MULTI_SPACE_RE = re.compile(r"[^\S\n]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    text = unicodedata.normalize("NFC", text)
    text = _CONTROL_RE.sub("", text)
    text = _ZERO_WIDTH_RE.sub("", text)
    text = _MULTI_SPACE_RE.sub(" ", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_manifest(model_dir: Path) -> dict:
    path = model_dir / "checksum.json"
    if not path.is_file():
        raise FileNotFoundError(f"가중치 체크섬이 없습니다: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def ensure_model_weights(model_dir: Path = MODEL_DIR) -> Path:
    """model.safetensors가 없거나 체크섬이 다르면 part 파일을 합친다."""
    manifest = _load_manifest(model_dir)
    target = model_dir / manifest["filename"]
    expected_size = int(manifest["size"])
    expected_hash = str(manifest["sha256"])
    if (
        target.is_file()
        and target.stat().st_size == expected_size
        and _sha256(target) == expected_hash
    ):
        return target

    parts = manifest["parts"]
    blob = bytearray()
    for part in parts:
        path = model_dir / part["name"]
        if not path.is_file():
            raise FileNotFoundError(f"가중치 조각이 없습니다: {path}")
        size = path.stat().st_size
        if size != int(part["size"]):
            raise RuntimeError(f"조각 크기가 다릅니다: {path.name} {size} != {part['size']}")
        digest = _sha256(path)
        if digest != part["sha256"]:
            raise RuntimeError(f"조각 체크섬이 다릅니다: {path.name}")
        blob += path.read_bytes()

    if len(blob) != expected_size:
        raise RuntimeError(f"병합 크기가 다릅니다: {len(blob)} != {expected_size}")
    merged_hash = hashlib.sha256(blob).hexdigest()
    if merged_hash != expected_hash:
        raise RuntimeError("병합 결과 SHA-256이 checksum.json과 다릅니다.")

    partial = model_dir / "model.safetensors.partial"
    partial.write_bytes(blob)
    if target.exists():
        target.unlink()
    partial.replace(target)
    if target.stat().st_size != expected_size or _sha256(target) != expected_hash:
        target.unlink()
        raise RuntimeError("복원된 model.safetensors 검증에 실패했습니다.")
    return target


def _pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class Detector:
    def __init__(self, model_dir: Path = MODEL_DIR, threshold: float = THRESHOLD) -> None:
        self.threshold = float(threshold)
        self.device = _pick_device()
        ensure_model_weights(model_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(model_dir),
            torch_dtype=torch.float32,
            local_files_only=True,
        )
        self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def predict(self, text: str) -> dict:
        cleaned = clean_text(text)
        if not cleaned:
            return {"text": "", "prob_ai": None, "label": None, "threshold": self.threshold}
        encoded = self.tokenizer(
            cleaned,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        logits = self.model(**encoded).logits
        prob = float(torch.softmax(logits.float(), dim=-1)[0, 1])
        label = "ai" if prob >= self.threshold else "human"
        return {
            "text": cleaned,
            "prob_ai": prob,
            "label": label,
            "threshold": self.threshold,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="v3c SNS AI 텍스트 판별")
    parser.add_argument("text", nargs="?", help="판별할 텍스트. 없으면 표준입력.")
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    args = parser.parse_args()
    raw = args.text if args.text is not None else input()
    result = Detector(threshold=args.threshold).predict(raw)
    print(result)


if __name__ == "__main__":
    main()
