"""
Backend: FastAPI + aiortc (WebRTC) + WebSocket para inferencia YOLOv8 em tempo real.
Device: CUDA se disponivel, senao CPU.
"""

import asyncio
import base64
import hashlib
import json
import logging
import os
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional
from uuid import uuid4

import aiosqlite
import av
import cv2
import numpy as np
import torch
from aiortc import MediaStreamTrack, RTCPeerConnection, RTCSessionDescription
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from ultralytics import YOLO


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", BASE_DIR / "best.pt"))
APP_DATA_DIR = Path(os.getenv("APP_DATA_DIR", BASE_DIR))
DB_PATH = Path(os.getenv("DB_PATH", APP_DATA_DIR / "feedback.db"))
DATASET_DIR = Path(os.getenv("DATASET_DIR", APP_DATA_DIR / "feedback_dataset"))
DATASET_IMAGES_DIR = DATASET_DIR / "images"
DATASET_LABELS_DIR = DATASET_DIR / "labels"
DATASET_METADATA_PATH = DATASET_DIR / "metadata.jsonl"
DATASET_CLASSES_PATH = DATASET_DIR / "classes.txt"

DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:5174",
    "http://127.0.0.1:5174",
]
DEFAULT_CORS_ORIGIN_REGEX = (
    r"https?://("
    r"localhost|"
    r"127\.0\.0\.1|"
    r"10(?:\.\d{1,3}){3}|"
    r"192\.168(?:\.\d{1,3}){2}|"
    r"172\.(?:1[6-9]|2\d|3[0-1])(?:\.\d{1,3}){2}"
    r"):(5173|5174)"
)


def get_cors_origins() -> list[str]:
    extra = os.getenv("FRONTEND_ORIGINS", "")
    origins = DEFAULT_CORS_ORIGINS + [
        origin.strip().rstrip("/")
        for origin in extra.split(",")
        if origin.strip()
    ]
    return list(dict.fromkeys(origins))


def get_cors_origin_regex() -> str:
    return os.getenv("FRONTEND_ORIGIN_REGEX", DEFAULT_CORS_ORIGIN_REGEX)

MIN_IMAGE_DIM = 128
MIN_BBOX_AREA_RATIO = 0.01
MAX_BBOX_AREA_RATIO = 0.90
MIN_LAPLACIAN_VAR = 40.0
MIN_BRIGHTNESS = 30.0
MAX_BRIGHTNESS = 225.0
PHASH_DISTANCE_THRESHOLD = 5

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICE_MODE: Literal["auto", "cuda", "cpu"] = "auto"
DEVICE = "cuda" if CUDA_AVAILABLE else "cpu"
model_device: int | str = 0 if DEVICE == "cuda" else "cpu"
INFER_FPS: float = 12.0
CONF_THRES: float = 0.35
IOU_THRES: float = 0.45
IOU_TRACK_MIN: float = 0.30

log.info("=== Iniciando backend ===")
log.info("Modelo  : %s", MODEL_PATH)
log.info("Device  : %s", DEVICE.upper())


def _normalize_model_names(names) -> dict[int, str]:
    if isinstance(names, dict):
        return {int(idx): str(name) for idx, name in names.items()}
    return {idx: str(name) for idx, name in enumerate(names)}


model = YOLO(str(MODEL_PATH))


def _resolve_device(mode: str) -> str:
    if mode == "cpu":
        return "cpu"
    if mode == "cuda":
        if not CUDA_AVAILABLE:
            raise HTTPException(400, "GPU/CUDA nao esta disponivel neste ambiente")
        return "cuda"
    if mode == "auto":
        return "cuda" if CUDA_AVAILABLE else "cpu"
    raise HTTPException(400, "device_mode deve ser 'auto', 'cuda' ou 'cpu'")


def _set_device_mode(mode: Literal["auto", "cuda", "cpu"]) -> None:
    global DEVICE_MODE, DEVICE, model_device

    next_device = _resolve_device(mode)
    if mode == DEVICE_MODE and next_device == DEVICE:
        return

    DEVICE_MODE = mode
    DEVICE = next_device
    model_device = 0 if DEVICE == "cuda" else "cpu"

    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
    model.predict(dummy, conf=CONF_THRES, iou=IOU_THRES, device=model_device, verbose=False)
    log.info("Device atualizado: mode=%s device=%s", DEVICE_MODE, DEVICE.upper())

_dummy = np.zeros((640, 640, 3), dtype=np.uint8)
model.predict(_dummy, conf=CONF_THRES, iou=IOU_THRES, device=model_device, verbose=False)
log.info("Modelo carregado e aquecido.")

MODEL_NAMES = _normalize_model_names(model.names)
CLASS_TO_ID = {name: idx for idx, name in MODEL_NAMES.items()}


app = FastAPI(title="FaceExpr API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_origins(),
    allow_origin_regex=get_cors_origin_regex(),
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


async def init_db():
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS feedback (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp     REAL    NOT NULL,
                date_str      TEXT    NOT NULL,
                scenario      TEXT    NOT NULL DEFAULT '',
                cls_predicted TEXT,
                confidence    REAL,
                label         TEXT    NOT NULL CHECK(label IN ('correct','wrong','unsure','no_detection')),
                cls_corrected TEXT
            )
            """
        )
        cur = await db.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='feedback'")
        row = await cur.fetchone()
        schema_sql = row[0] if row else ""
        cur = await db.execute("PRAGMA table_info(feedback)")
        columns = {column[1]: column[3] for column in await cur.fetchall()}
        if "no_detection" not in schema_sql or columns.get("cls_predicted") == 1 or columns.get("confidence") == 1:
            await db.execute("DROP TABLE IF EXISTS feedback_new")
            await db.execute(
                """
                CREATE TABLE feedback_new (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp     REAL    NOT NULL,
                    date_str      TEXT    NOT NULL,
                    scenario      TEXT    NOT NULL DEFAULT '',
                    cls_predicted TEXT,
                    confidence    REAL,
                    label         TEXT    NOT NULL CHECK(label IN ('correct','wrong','unsure','no_detection')),
                    cls_corrected TEXT
                )
                """
            )
            await db.execute(
                """
                INSERT INTO feedback_new (
                    id,
                    timestamp,
                    date_str,
                    scenario,
                    cls_predicted,
                    confidence,
                    label,
                    cls_corrected
                )
                SELECT
                    id,
                    timestamp,
                    date_str,
                    scenario,
                    cls_predicted,
                    confidence,
                    label,
                    cls_corrected
                FROM feedback
                """
            )
            await db.execute("DROP TABLE feedback")
            await db.execute("ALTER TABLE feedback_new RENAME TO feedback")
        await db.commit()
    log.info("SQLite pronto: %s", DB_PATH)


def init_feedback_dataset():
    DATASET_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    DATASET_LABELS_DIR.mkdir(parents=True, exist_ok=True)
    DATASET_CLASSES_PATH.write_text(
        "\n".join(MODEL_NAMES[idx] for idx in sorted(MODEL_NAMES)) + "\n",
        encoding="utf-8",
    )
    log.info("Dataset de feedback pronto: %s", DATASET_DIR)


@app.on_event("startup")
async def startup():
    await init_db()
    init_feedback_dataset()


class WSManager:
    def __init__(self):
        self.active: list[WebSocket] = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.active.append(ws)
        log.info("WS conectado - total: %s", len(self.active))

    def disconnect(self, ws: WebSocket):
        if ws in self.active:
            self.active.remove(ws)
        log.info("WS desconectado - total: %s", len(self.active))

    async def broadcast(self, data: dict):
        msg = json.dumps(data)
        dead: list[WebSocket] = []
        for ws in self.active:
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(ws)

        for ws in dead:
            if ws in self.active:
                self.active.remove(ws)


ws_manager = WSManager()


class PseudoTracker:
    """Mantem IDs estaveis por associacao de IoU entre frames."""

    def __init__(self, max_age: int = 10):
        self.tracks: dict[int, dict] = {}
        self._next_id = 1
        self.max_age = max_age

    @staticmethod
    def _iou(a, b) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)
        iw = max(0, ix2 - ix1)
        ih = max(0, iy2 - iy1)
        inter = iw * ih
        union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
        return inter / union if union > 0 else 0.0

    def update(self, detections: list[dict]) -> list[dict]:
        matched_ids = set()
        result = []

        for det in detections:
            box = (det["x1"], det["y1"], det["x2"], det["y2"])
            best_id, best_iou = None, IOU_TRACK_MIN

            for tid, track in self.tracks.items():
                if tid in matched_ids:
                    continue
                iou = self._iou(box, track["box"])
                if iou > best_iou:
                    best_iou = iou
                    best_id = tid

            if best_id is not None:
                self.tracks[best_id]["box"] = box
                self.tracks[best_id]["age"] = 0
                matched_ids.add(best_id)
                tid = best_id
            else:
                tid = self._next_id
                self._next_id += 1
                self.tracks[tid] = {"box": box, "age": 0, "cls": det["cls_name"]}
                matched_ids.add(tid)

            result.append({**det, "track_id": tid})

        dead = []
        for tid, track in self.tracks.items():
            if tid not in matched_ids:
                track["age"] += 1
                if track["age"] >= self.max_age:
                    dead.append(tid)

        for tid in dead:
            del self.tracks[tid]

        return result


tracker = PseudoTracker()


class VideoProcessor:
    """
    Le frames do track WebRTC recebido em loop proprio.
    A inferencia roda em task independente na taxa INFER_FPS.
    """

    def __init__(self, track: MediaStreamTrack):
        self._track = track
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_size: tuple[int, int] = (640, 480)
        self._infer_task: Optional[asyncio.Task] = None
        self._running = True

    async def run(self):
        self._infer_task = asyncio.create_task(self._infer_loop())
        log.info("Loop de recepcao de frames iniciado.")

        try:
            while self._running:
                frame: av.VideoFrame = await self._track.recv()
                img = frame.to_ndarray(format="bgr24")
                h, w = img.shape[:2]
                self._latest_frame = img
                self._frame_size = (w, h)
        except Exception as exc:
            log.info("Track encerrado: %s", exc)
        finally:
            self.stop()

    async def _infer_loop(self):
        global INFER_FPS, CONF_THRES, IOU_THRES

        fps_window: deque[float] = deque(maxlen=30)
        log.info("Loop de inferencia iniciado.")

        try:
            while self._running:
                interval = 1.0 / max(INFER_FPS, 1.0)
                t0 = time.monotonic()

                frame = self._latest_frame
                if frame is None:
                    await asyncio.sleep(interval)
                    continue

                w, h = self._frame_size
                scale = 640 / max(w, h)
                nw, nh = int(w * scale), int(h * scale)
                inp = cv2.resize(frame, (nw, nh))

                t_inf = time.monotonic()
                results = await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda f=inp: model.predict(
                        f,
                        conf=CONF_THRES,
                        iou=IOU_THRES,
                        device=model_device,
                        verbose=False,
                    ),
                )
                infer_ms = (time.monotonic() - t_inf) * 1000

                boxes_out = []
                for result in results:
                    if result.boxes is None:
                        continue

                    for box in result.boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        cls_id = int(box.cls[0].cpu().item())
                        conf = float(box.conf[0].cpu().item())
                        cls_name = MODEL_NAMES.get(cls_id, str(cls_id))

                        boxes_out.append(
                            {
                                "x1": float(x1 / scale),
                                "y1": float(y1 / scale),
                                "x2": float(x2 / scale),
                                "y2": float(y2 / scale),
                                "cls_id": cls_id,
                                "cls_name": cls_name,
                                "conf": conf,
                            }
                        )

                tracked = tracker.update(boxes_out)

                elapsed = time.monotonic() - t0
                fps_window.append(1.0 / max(elapsed, 1e-6))
                server_fps = sum(fps_window) / len(fps_window)

                payload = {
                    "timestamp": time.time(),
                    "frame_width": w,
                    "frame_height": h,
                    "infer_ms": round(infer_ms, 1),
                    "server_fps": round(server_fps, 1),
                    "device": DEVICE,
                    "device_mode": DEVICE_MODE,
                    "boxes": tracked,
                }
                await ws_manager.broadcast(payload)

                sleep_t = interval - (time.monotonic() - t0)
                if sleep_t > 0:
                    await asyncio.sleep(sleep_t)
        except asyncio.CancelledError:
            log.info("Loop de inferencia cancelado.")
        except Exception as exc:
            log.exception("Erro no loop de inferencia: %s", exc)

    def stop(self):
        self._running = False
        if self._infer_task:
            self._infer_task.cancel()


peer_connections: set[RTCPeerConnection] = set()


class SDPOffer(BaseModel):
    sdp: str
    type: str


class ConfigUpdate(BaseModel):
    conf_thres: Optional[float] = None
    iou_thres: Optional[float] = None
    infer_fps: Optional[float] = None
    device_mode: Optional[Literal["auto", "cuda", "cpu"]] = None


class PredictRequest(BaseModel):
    image_base64: str


class FeedbackBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    track_id: Optional[int] = None


class FeedbackCreate(BaseModel):
    cls_predicted: Optional[str] = None
    confidence: Optional[float] = None
    label: str
    cls_corrected: Optional[str] = None
    scenario: str = ""
    frame_image_base64: Optional[str] = None
    frame_mime_type: Optional[str] = None
    frame_width: Optional[int] = None
    frame_height: Optional[int] = None
    box: Optional[FeedbackBox] = None


def _relpath_str(path: Path, root: Path = DATASET_DIR) -> str:
    return path.relative_to(root).as_posix()


def _guess_extension(mime_type: Optional[str]) -> str:
    mime = (mime_type or "image/jpeg").lower()
    if mime == "image/png":
        return ".png"
    if mime == "image/webp":
        return ".webp"
    return ".jpg"


def _decode_base64_image(image_base64: str, context: str = "imagem") -> tuple[bytes, np.ndarray]:
    try:
        payload = image_base64.split(",", 1)[-1]
        raw = base64.b64decode(payload)
    except Exception as exc:
        raise ValueError(f"Nao foi possivel decodificar o base64 da {context}.") from exc

    arr = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"A {context} enviada e invalida.")

    return raw, image


def _decode_feedback_image(frame_image_base64: str) -> tuple[bytes, np.ndarray]:
    return _decode_base64_image(frame_image_base64, "imagem do feedback")


async def _predict_image_payload(image: np.ndarray) -> dict[str, Any]:
    image_h, image_w = image.shape[:2]

    t_inf = time.monotonic()
    results = await asyncio.get_event_loop().run_in_executor(
        None,
        lambda: model.predict(
            image,
            conf=CONF_THRES,
            iou=IOU_THRES,
            device=model_device,
            verbose=False,
        ),
    )
    infer_ms = (time.monotonic() - t_inf) * 1000

    boxes_out = []
    detections = []
    for result in results:
        if result.boxes is None:
            continue

        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            cls_id = int(box.cls[0].cpu().item())
            conf = float(box.conf[0].cpu().item())
            cls_name = MODEL_NAMES.get(cls_id, str(cls_id))

            box_out = {
                "x1": float(x1),
                "y1": float(y1),
                "x2": float(x2),
                "y2": float(y2),
                "cls_id": cls_id,
                "cls_name": cls_name,
                "conf": conf,
            }
            boxes_out.append(box_out)
            detections.append(
                {
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "confidence": conf,
                    "bbox": {
                        "x1": box_out["x1"],
                        "y1": box_out["y1"],
                        "x2": box_out["x2"],
                        "y2": box_out["y2"],
                    },
                }
            )

    return {
        "timestamp": time.time(),
        "frame_width": image_w,
        "frame_height": image_h,
        "infer_ms": round(infer_ms, 1),
        "server_fps": 0,
        "device": DEVICE,
        "device_mode": DEVICE_MODE,
        "boxes": boxes_out,
        "detections": detections,
    }


def _sha256_hexdigest(raw_bytes: bytes) -> str:
    return hashlib.sha256(raw_bytes).hexdigest()


def _compute_phash(image: np.ndarray, hash_size: int = 8, highfreq_factor: int = 4) -> str:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    img_size = hash_size * highfreq_factor
    resized = cv2.resize(gray, (img_size, img_size))
    dct = cv2.dct(np.float32(resized))
    low_freq = dct[:hash_size, :hash_size]
    median = np.median(low_freq[1:, 1:]) if low_freq.size > 1 else np.median(low_freq)
    bits = "".join("1" if value > median else "0" for value in low_freq.flatten())
    return f"{int(bits, 2):0{hash_size * hash_size // 4}x}"


def _hamming_distance_hex(left: str, right: str) -> int:
    if not left or not right:
        return 1_000_000
    return (int(left, 16) ^ int(right, 16)).bit_count()


def _variance_of_laplacian(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _mean_brightness(image: np.ndarray) -> float:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return float(hsv[:, :, 2].mean())


def _load_existing_metadata() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not DATASET_METADATA_PATH.exists():
        return rows

    with DATASET_METADATA_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                log.warning("Linha invalida ignorada em metadata.jsonl")

    return rows


def _box_to_yolo(
    box: FeedbackBox,
    source_w: int,
    source_h: int,
    image_w: int,
    image_h: int,
) -> Optional[tuple[float, float, float, float]]:
    if source_w <= 0 or source_h <= 0 or image_w <= 0 or image_h <= 0:
        return None

    scale_x = image_w / source_w
    scale_y = image_h / source_h

    x1 = max(0.0, min(float(image_w), box.x1 * scale_x))
    y1 = max(0.0, min(float(image_h), box.y1 * scale_y))
    x2 = max(0.0, min(float(image_w), box.x2 * scale_x))
    y2 = max(0.0, min(float(image_h), box.y2 * scale_y))

    if x2 <= x1 or y2 <= y1:
        return None

    xc = ((x1 + x2) / 2.0) / image_w
    yc = ((y1 + y2) / 2.0) / image_h
    bw = (x2 - x1) / image_w
    bh = (y2 - y1) / image_h
    return xc, yc, bw, bh


def _build_validation_flags(
    *,
    raw_image: bytes,
    image: np.ndarray,
    fb: FeedbackCreate,
    yolo_box: Optional[tuple[float, float, float, float]],
    existing_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    image_h, image_w = image.shape[:2]
    corrected_class = fb.cls_corrected or ""
    sha256 = _sha256_hexdigest(raw_image)
    phash = _compute_phash(image)
    blur_var = _variance_of_laplacian(image)
    brightness_mean = _mean_brightness(image)

    class_valid = corrected_class in CLASS_TO_ID
    bbox_area_ratio = float(yolo_box[2] * yolo_box[3]) if yolo_box else 0.0
    bbox_valid = yolo_box is not None and MIN_BBOX_AREA_RATIO <= bbox_area_ratio <= MAX_BBOX_AREA_RATIO
    image_decode_ok = True
    size_valid = image_w >= MIN_IMAGE_DIM and image_h >= MIN_IMAGE_DIM
    blur_valid = blur_var >= MIN_LAPLACIAN_VAR
    brightness_valid = MIN_BRIGHTNESS <= brightness_mean <= MAX_BRIGHTNESS

    duplicate_of: Optional[str] = None
    near_duplicate_of: Optional[str] = None
    is_exact_duplicate = False
    is_near_duplicate = False

    for row in existing_rows:
        if row.get("sha256") == sha256:
            duplicate_of = row.get("sample_id")
            is_exact_duplicate = True
            break

    if not is_exact_duplicate:
        for row in existing_rows:
            if row.get("corrected_class") != corrected_class:
                continue
            row_phash = row.get("phash")
            if not row_phash:
                continue
            if _hamming_distance_hex(phash, row_phash) <= PHASH_DISTANCE_THRESHOLD:
                near_duplicate_of = row.get("sample_id")
                is_near_duplicate = True
                break

    validation_errors = []
    if not class_valid:
        validation_errors.append("invalid_corrected_class")
    if not bbox_valid:
        validation_errors.append("invalid_bbox")
    if not size_valid:
        validation_errors.append("image_too_small")
    if not blur_valid:
        validation_errors.append("low_sharpness")
    if not brightness_valid:
        validation_errors.append("brightness_out_of_range")
    if is_exact_duplicate:
        validation_errors.append("exact_duplicate")
    if is_near_duplicate:
        validation_errors.append("near_duplicate")

    train_ready = all(
        [
            image_decode_ok,
            class_valid,
            bbox_valid,
            size_valid,
            blur_valid,
            brightness_valid,
            not is_exact_duplicate,
            not is_near_duplicate,
        ]
    )

    return {
        "image_decode_ok": image_decode_ok,
        "class_valid": class_valid,
        "bbox_valid": bbox_valid,
        "size_valid": size_valid,
        "blur_valid": blur_valid,
        "brightness_valid": brightness_valid,
        "bbox_area_ratio": bbox_area_ratio,
        "blur_var_laplacian": blur_var,
        "brightness_mean": brightness_mean,
        "sha256": sha256,
        "phash": phash,
        "is_exact_duplicate": is_exact_duplicate,
        "is_near_duplicate": is_near_duplicate,
        "duplicate_of": duplicate_of,
        "near_duplicate_of": near_duplicate_of,
        "train_ready": train_ready,
        "round_eligible": train_ready,
        "validation_errors": validation_errors,
    }


def _persist_wrong_feedback_sample(fb: FeedbackCreate, created_at: float) -> dict:
    if fb.label != "wrong":
        return {"saved": False, "reason": "label_is_not_wrong"}

    if not fb.frame_image_base64:
        log.warning("Feedback errado sem snapshot; dataset nao atualizado.")
        return {"saved": False, "reason": "missing_frame_image"}

    existing_rows = _load_existing_metadata()
    raw_image, decoded = _decode_feedback_image(fb.frame_image_base64)
    image_h, image_w = decoded.shape[:2]

    sample_id = f"{int(created_at * 1000)}_{uuid4().hex[:8]}"
    extension = _guess_extension(fb.frame_mime_type)
    image_path = DATASET_IMAGES_DIR / f"{sample_id}{extension}"
    image_path.write_bytes(raw_image)

    source_w = fb.frame_width or image_w
    source_h = fb.frame_height or image_h
    corrected_id = CLASS_TO_ID.get(fb.cls_corrected or "")
    yolo_box = _box_to_yolo(fb.box, source_w, source_h, image_w, image_h) if fb.box else None
    validation = _build_validation_flags(
        raw_image=raw_image,
        image=decoded,
        fb=fb,
        yolo_box=yolo_box,
        existing_rows=existing_rows,
    )

    label_path: Optional[Path] = None
    if corrected_id is not None and yolo_box is not None:
        label_path = DATASET_LABELS_DIR / f"{sample_id}.txt"
        xc, yc, bw, bh = yolo_box
        label_path.write_text(
            f"{corrected_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n",
            encoding="utf-8",
        )

    metadata = {
        "sample_id": sample_id,
        "created_at": created_at,
        "image_path": _relpath_str(image_path),
        "label_path": _relpath_str(label_path) if label_path else None,
        "predicted_class": fb.cls_predicted,
        "corrected_class": fb.cls_corrected,
        "confidence": fb.confidence,
        "scenario": fb.scenario,
        "frame_width": source_w,
        "frame_height": source_h,
        "image_width": image_w,
        "image_height": image_h,
        "track_id": fb.box.track_id if fb.box else None,
        "bbox_xyxy": (
            {"x1": fb.box.x1, "y1": fb.box.y1, "x2": fb.box.x2, "y2": fb.box.y2}
            if fb.box
            else None
        ),
        "bbox_yolo": (
            {
                "x_center": yolo_box[0],
                "y_center": yolo_box[1],
                "width": yolo_box[2],
                "height": yolo_box[3],
            }
            if yolo_box
            else None
        ),
        **validation,
    }

    with DATASET_METADATA_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(metadata, ensure_ascii=False) + "\n")

    return {
        "saved": True,
        "sample_id": sample_id,
        "train_ready": validation["train_ready"],
        "round_eligible": validation["round_eligible"],
        "validation_errors": validation["validation_errors"],
        "image_path": str(image_path),
        "label_path": str(label_path) if label_path else None,
    }


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "device": DEVICE,
        "device_mode": DEVICE_MODE,
        "cuda_available": CUDA_AVAILABLE,
        "model": MODEL_PATH.name,
    }


@app.post("/predict")
async def predict(body: PredictRequest):
    try:
        _, image = _decode_base64_image(body.image_base64, "imagem para inferencia")
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    return await _predict_image_payload(image)


@app.post("/config")
async def update_config(cfg: ConfigUpdate):
    global CONF_THRES, IOU_THRES, INFER_FPS

    if cfg.conf_thres is not None:
        CONF_THRES = float(cfg.conf_thres)
    if cfg.iou_thres is not None:
        IOU_THRES = float(cfg.iou_thres)
    if cfg.infer_fps is not None:
        INFER_FPS = float(cfg.infer_fps)
    if cfg.device_mode is not None:
        _set_device_mode(cfg.device_mode)

    log.info(
        "Config atualizada: CONF=%s IOU=%s FPS=%s DEVICE_MODE=%s DEVICE=%s",
        CONF_THRES,
        IOU_THRES,
        INFER_FPS,
        DEVICE_MODE,
        DEVICE,
    )
    return {
        "conf_thres": CONF_THRES,
        "iou_thres": IOU_THRES,
        "infer_fps": INFER_FPS,
        "device_mode": DEVICE_MODE,
        "device": DEVICE,
        "cuda_available": CUDA_AVAILABLE,
    }


@app.post("/webrtc/offer")
async def webrtc_offer(body: SDPOffer):
    log.info("WebRTC offer recebida (type=%s)", body.type)

    pc = RTCPeerConnection()
    peer_connections.add(pc)

    @pc.on("connectionstatechange")
    async def on_state():
        log.info("RTCPeerConnection state: %s", pc.connectionState)
        if pc.connectionState in ("failed", "closed"):
            await pc.close()
            peer_connections.discard(pc)

    @pc.on("track")
    def on_track(track: MediaStreamTrack):
        log.info("Track recebido: kind=%s", track.kind)
        if track.kind == "video":
            processor = VideoProcessor(track)

            @track.on("ended")
            async def on_ended():
                processor.stop()
                log.info("Track de video encerrado.")

            asyncio.create_task(processor.run())

    offer = RTCSessionDescription(sdp=body.sdp, type=body.type)
    await pc.setRemoteDescription(offer)

    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)

    log.info("WebRTC answer enviada.")
    return {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}


@app.websocket("/ws/detections")
async def ws_detections(websocket: WebSocket):
    await ws_manager.connect(websocket)
    try:
        while True:
            try:
                data = await asyncio.wait_for(websocket.receive_text(), timeout=5.0)
                try:
                    msg = json.loads(data)
                except json.JSONDecodeError:
                    msg = None

                if msg and msg.get("type") == "config":
                    global CONF_THRES, IOU_THRES, INFER_FPS
                    if "conf_thres" in msg:
                        CONF_THRES = float(msg["conf_thres"])
                    if "iou_thres" in msg:
                        IOU_THRES = float(msg["iou_thres"])
                    if "infer_fps" in msg:
                        INFER_FPS = float(msg["infer_fps"])
                    if "device_mode" in msg:
                        _set_device_mode(msg["device_mode"])
                    log.info(
                        "Config via WS: CONF=%s IOU=%s FPS=%s DEVICE_MODE=%s DEVICE=%s",
                        CONF_THRES,
                        IOU_THRES,
                        INFER_FPS,
                        DEVICE_MODE,
                        DEVICE,
                    )
            except asyncio.TimeoutError:
                pass
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)


@app.get("/model/classes")
async def model_classes():
    return {"classes": [MODEL_NAMES[idx] for idx in sorted(MODEL_NAMES)]}


@app.post("/feedback", status_code=201)
async def save_feedback(fb: FeedbackCreate):
    if fb.label not in ("correct", "wrong", "unsure", "no_detection"):
        raise HTTPException(400, "label deve ser 'correct', 'wrong', 'unsure' ou 'no_detection'")

    if fb.label != "no_detection" and (fb.cls_predicted is None or fb.confidence is None):
        raise HTTPException(400, "cls_predicted e confidence sao obrigatorios para feedbacks com deteccao")

    if fb.cls_corrected and fb.cls_corrected not in CLASS_TO_ID:
        raise HTTPException(400, "cls_corrected nao pertence as classes conhecidas do modelo")

    corrected_class = fb.cls_predicted if fb.label == "correct" else fb.cls_corrected

    now = time.time()
    date_str = datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y-%m-%d")

    if fb.label == "wrong":
        try:
            dataset_info = _persist_wrong_feedback_sample(fb, now)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except Exception as exc:
            log.exception("Erro ao persistir amostra do dataset: %s", exc)
            raise HTTPException(500, "Nao foi possivel salvar a amostra do dataset.") from exc
    else:
        dataset_info = {"saved": False, "reason": "label_is_not_wrong"}

    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            INSERT INTO feedback (
                timestamp,
                date_str,
                scenario,
                cls_predicted,
                confidence,
                label,
                cls_corrected
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now,
                date_str,
                fb.scenario,
                fb.cls_predicted,
                fb.confidence,
                fb.label,
                corrected_class,
            ),
        )
        await db.commit()

    log.info("Feedback salvo: %s -> %s (%s)", fb.cls_predicted, fb.label, corrected_class)

    if fb.label == "wrong":
        if dataset_info.get("saved"):
            log.info(
                "Amostra de erro salva no dataset: %s (train_ready=%s)",
                dataset_info.get("sample_id"),
                dataset_info.get("train_ready"),
            )
        else:
            log.warning("Feedback errado salvo sem amostra treinavel: %s", dataset_info.get("reason"))

    return {"saved": True, "dataset": dataset_info}


def _build_where(date_from, date_to, cls, scenario):
    clauses, params = [], []
    if date_from:
        clauses.append("date_str >= ?")
        params.append(date_from)
    if date_to:
        clauses.append("date_str <= ?")
        params.append(date_to)
    if cls:
        clauses.append("cls_predicted = ?")
        params.append(cls)
    if scenario:
        clauses.append("scenario = ?")
        params.append(scenario)
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    return where, params


@app.get("/dashboard/stats")
async def dashboard_stats(
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    cls: Optional[str] = None,
    scenario: Optional[str] = None,
):
    where, params = _build_where(date_from, date_to, cls, scenario)
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row

        cur = await db.execute(f"SELECT COUNT(*) as n FROM feedback {where}", params)
        total = (await cur.fetchone())["n"]

        cur = await db.execute(f"SELECT label, COUNT(*) as n FROM feedback {where} GROUP BY label", params)
        by_label = {row["label"]: row["n"] for row in await cur.fetchall()}

        correct = by_label.get("correct", 0)
        wrong = by_label.get("wrong", 0)
        unsure = by_label.get("unsure", 0)
        no_detection = by_label.get("no_detection", 0)

        where_wrong = (where + " AND label='wrong'") if where else "WHERE label='wrong'"
        cur = await db.execute(
            f"""
            SELECT cls_predicted, COUNT(*) as n
            FROM feedback {where_wrong}
            GROUP BY cls_predicted
            ORDER BY n DESC
            """,
            params,
        )
        errors_by_class = [{"cls": row["cls_predicted"], "errors": row["n"]} for row in await cur.fetchall()]

        where_no_detection = (
            where + " AND label='no_detection' AND cls_corrected IS NOT NULL"
            if where
            else "WHERE label='no_detection' AND cls_corrected IS NOT NULL"
        )
        cur = await db.execute(
            f"""
            SELECT cls_corrected, COUNT(*) as n
            FROM feedback {where_no_detection}
            GROUP BY cls_corrected
            ORDER BY n DESC
            """,
            params,
        )
        no_detection_by_class = [{"cls": row["cls_corrected"], "count": row["n"]} for row in await cur.fetchall()]

        cur = await db.execute(f"SELECT DISTINCT scenario FROM feedback {where}", params)
        scenarios = [row["scenario"] for row in await cur.fetchall()]

    def pct(n):
        return round(n / total * 100, 1) if total else 0.0

    return {
        "total": total,
        "correct": correct,
        "wrong": wrong,
        "unsure": unsure,
        "no_detection": no_detection,
        "correct_pct": pct(correct),
        "wrong_pct": pct(wrong),
        "unsure_pct": pct(unsure),
        "no_detection_pct": pct(no_detection),
        "errors_by_class": errors_by_class,
        "no_detection_by_class": no_detection_by_class,
        "scenarios": scenarios,
    }


@app.get("/dashboard/confusion")
async def dashboard_confusion(
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    cls: Optional[str] = None,
    scenario: Optional[str] = None,
):
    where, params = _build_where(date_from, date_to, cls, scenario)
    where_corr = (
        where
        + """
        AND cls_predicted IS NOT NULL
        AND (
            label='correct'
            OR (label='wrong' AND cls_corrected IS NOT NULL)
        )
        """
        if where
        else """
        WHERE cls_predicted IS NOT NULL
        AND (
            label='correct'
            OR (label='wrong' AND cls_corrected IS NOT NULL)
        )
        """
    )

    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            f"""
            SELECT
                cls_predicted,
                CASE
                    WHEN label='correct' THEN cls_predicted
                    ELSE cls_corrected
                END AS cls_corrected,
                COUNT(*) as n
            FROM feedback {where_corr}
            GROUP BY
                cls_predicted,
                CASE
                    WHEN label='correct' THEN cls_predicted
                    ELSE cls_corrected
                END
            """,
            params,
        )
        rows = await cur.fetchall()

    cells = [
        {
            "predicted": row["cls_predicted"],
            "corrected": row["cls_corrected"],
            "count": row["n"],
        }
        for row in rows
    ]

    all_cls = [MODEL_NAMES[idx] for idx in sorted(MODEL_NAMES)]
    return {"matrix": cells, "classes": all_cls}


@app.get("/dashboard/recent")
async def dashboard_recent(
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    cls: Optional[str] = None,
    scenario: Optional[str] = None,
    limit: int = 20,
):
    where, params = _build_where(date_from, date_to, cls, scenario)
    safe_limit = max(1, min(limit, 100))

    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            f"""
            SELECT timestamp, cls_predicted, confidence, label, cls_corrected
            FROM feedback {where}
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            [*params, safe_limit],
        )
        rows = await cur.fetchall()

    return {
        "items": [
            {
                "timestamp": row["timestamp"],
                "predicted_class": row["cls_predicted"],
                "confidence": row["confidence"],
                "feedback": row["label"],
                "corrected_class": row["cls_corrected"],
            }
            for row in rows
        ]
    }


@app.on_event("shutdown")
async def on_shutdown():
    for pc in list(peer_connections):
        await pc.close()
