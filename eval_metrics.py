"""Evaluate restoration and face quality metrics reported in DriftIR."""

import argparse
import bz2
import json
import os
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.functional as TF
from tqdm import tqdm


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
SUPPORTED_METRICS = ("psnr", "ssim", "lpips", "dists", "niqe", "fid", "deg", "lmd")
FULL_REF_METRICS = {"psnr", "ssim", "lpips", "dists", "deg", "lmd"}
DLIB_CACHE_PATH = Path.home() / ".cache" / "driftir" / "shape_predictor_68_face_landmarks.dat"
DLIB_PREDICTOR_URLS = (
    "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2",
    "https://github.com/davisking/dlib-models/raw/master/shape_predictor_68_face_landmarks.dat.bz2",
)


@dataclass
class ImagePair:
    key: str
    sr: Path
    ref: Optional[Path] = None


class EvalDataset(Dataset):
    """Load restored and optional reference images scaled to [0, 1]."""

    def __init__(self, pairs: List[ImagePair]):
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        pair = self.pairs[idx]
        sr = TF.to_tensor(Image.open(pair.sr).convert("RGB")).float().clamp(0, 1)
        ref = TF.to_tensor(Image.open(pair.ref).convert("RGB")).float().clamp(0, 1) if pair.ref else torch.zeros(1)
        return {"sr": sr, "ref": ref}


def _build_key_map(root: Path) -> Dict[str, Path]:
    paths = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]
    key_map: Dict[str, Path] = {}
    for p in sorted(paths):
        key = str(p.relative_to(root).with_suffix("")).replace("\\", "/")
        if key not in key_map:
            key_map[key] = p
    return key_map


def match_pairs(sr_dir: Path, ref_dir: Optional[Path]) -> List[ImagePair]:
    sr_map = _build_key_map(sr_dir)
    if ref_dir is None:
        return [ImagePair(k, sr_map[k], None) for k in sorted(sr_map.keys())]
    ref_map = _build_key_map(ref_dir)
    keys = sorted(set(sr_map.keys()).intersection(ref_map.keys()))
    return [ImagePair(k, sr_map[k], ref_map[k]) for k in keys]


def _import_optional(module_name: str, pip_name: str):
    try:
        return __import__(module_name)
    except ImportError as exc:
        raise ImportError(
            f"Missing optional dependency '{module_name}' required for evaluation. "
            f"Install it with: pip install {pip_name}"
        ) from exc


def ensure_dlib_predictor(predictor_path: Optional[str]) -> Path:
    """Resolve the Dlib 68-landmark model path, downloading it when omitted and uncached."""
    if predictor_path:
        path = Path(predictor_path)
        if not path.is_file():
            raise FileNotFoundError(f"Dlib landmark predictor not found: {path}")
        return path

    if DLIB_CACHE_PATH.is_file():
        return DLIB_CACHE_PATH

    DLIB_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    last_err = None
    for url in DLIB_PREDICTOR_URLS:
        tmp_bz2 = None
        tmp_dat = None
        try:
            print(f"Downloading Dlib 68-landmark predictor from {url} ...")
            with tempfile.NamedTemporaryFile(dir=DLIB_CACHE_PATH.parent, suffix=".bz2", delete=False) as f_bz2:
                tmp_bz2 = Path(f_bz2.name)
                with urllib.request.urlopen(url, timeout=120) as resp:
                    shutil.copyfileobj(resp, f_bz2)
            with tempfile.NamedTemporaryFile(dir=DLIB_CACHE_PATH.parent, suffix=".dat", delete=False) as f_dat:
                tmp_dat = Path(f_dat.name)
                with bz2.open(tmp_bz2, "rb") as src:
                    shutil.copyfileobj(src, f_dat)
            os.replace(tmp_dat, DLIB_CACHE_PATH)
            tmp_dat = None
            print(f"Saved Dlib landmark predictor to {DLIB_CACHE_PATH}")
            return DLIB_CACHE_PATH
        except Exception as exc:
            last_err = exc
        finally:
            for tmp in (tmp_bz2, tmp_dat):
                if tmp is not None and tmp.exists():
                    tmp.unlink(missing_ok=True)

    raise RuntimeError(
        f"Failed to download Dlib landmark predictor to {DLIB_CACHE_PATH}: {last_err}"
    )


class FaceMetricsCalculator:
    """Compute identity angle (Deg) via InsightFace and landmark distance (LMD) via Dlib."""

    def __init__(self, device: torch.device, want_deg: bool, want_lmd: bool, dlib_predictor: Optional[str]):
        self.app = None
        self.detector = None
        self.predictor = None

        if want_deg:
            ort = _import_optional("onnxruntime", "onnxruntime-gpu")
            ort.set_default_logger_severity(4)
            _import_optional("insightface", "insightface")
            from insightface.app import FaceAnalysis

            providers = ["CUDAExecutionProvider"] if "cuda" in str(device).lower() else ["CPUExecutionProvider"]
            self.app = FaceAnalysis(name="buffalo_l", providers=providers)
            self.app.prepare(ctx_id=0, det_size=(512, 512))

        if want_lmd:
            dlib = _import_optional("dlib", "dlib")
            pred_path = ensure_dlib_predictor(dlib_predictor)
            self.detector = dlib.get_frontal_face_detector()
            self.predictor = dlib.shape_predictor(str(pred_path))

    @staticmethod
    def _to_bgr_uint8(tensor: torch.Tensor) -> np.ndarray:
        img = (tensor.permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        return img[:, :, ::-1]

    def compute_batch(self, sr_batch: torch.Tensor, ref_batch: torch.Tensor):
        deg_scores, lmd_scores = [], []
        for i in range(sr_batch.shape[0]):
            sr_img = self._to_bgr_uint8(sr_batch[i])
            ref_img = self._to_bgr_uint8(ref_batch[i])

            if self.app is not None:
                val_deg = np.nan
                try:
                    faces_sr = self.app.get(sr_img)
                    faces_ref = self.app.get(ref_img)
                    if len(faces_sr) > 0 and len(faces_ref) > 0:
                        idx_sr = int(np.argmax([f.det_score for f in faces_sr]))
                        idx_ref = int(np.argmax([f.det_score for f in faces_ref]))
                        emb_sr = faces_sr[idx_sr].embedding
                        emb_ref = faces_ref[idx_ref].embedding
                        cosine = np.dot(emb_sr, emb_ref) / (np.linalg.norm(emb_sr) * np.linalg.norm(emb_ref) + 1e-6)
                        val_deg = float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
                except Exception:
                    pass
                deg_scores.append(val_deg)

            if self.detector is not None and self.predictor is not None:
                val_lmd = np.nan
                try:
                    rects_sr = self.detector(sr_img, 1)
                    rects_ref = self.detector(ref_img, 1)
                    if len(rects_sr) > 0 and len(rects_ref) > 0:
                        shape_sr = self.predictor(sr_img, rects_sr[0])
                        shape_ref = self.predictor(ref_img, rects_ref[0])
                        pts_sr = np.array([(shape_sr.part(k).x, shape_sr.part(k).y) for k in range(68)], dtype=np.int64)
                        pts_ref = np.array([(shape_ref.part(k).x, shape_ref.part(k).y) for k in range(68)], dtype=np.int64)
                        val_lmd = float(np.linalg.norm(pts_sr - pts_ref, axis=1).mean())
                except Exception:
                    pass
                lmd_scores.append(val_lmd)

        return deg_scores, lmd_scores


def get_args_parser():
    parser = argparse.ArgumentParser(description="Evaluate DriftIR metrics.")
    parser.add_argument("--sr_dir", type=str, required=True, help="Directory with restored images")
    parser.add_argument("--ref_dir", "--hr_dir", dest="ref_dir", type=str, default=None,
                        help="Reference image directory (HR for CelebA; LR for WIDER/LFW LMD)")
    parser.add_argument("--metrics", type=str, nargs="+", choices=SUPPORTED_METRICS,
                        default=["psnr", "ssim", "lpips", "dists", "fid", "deg", "lmd"])
    parser.add_argument("--dlib_predictor", type=str, default=None,
                        help="Path to shape_predictor_68_face_landmarks.dat (auto-downloaded if omitted)")
    parser.add_argument("--device", type=str, default=("cuda:0" if torch.cuda.is_available() else "cpu"))
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on number of images (0 = all)")
    parser.add_argument("--out_json", type=str, default="", help="Optional path to save metrics JSON")
    return parser


def main():
    args = get_args_parser().parse_args()
    sr_dir = Path(args.sr_dir)
    if not sr_dir.is_dir():
        raise FileNotFoundError(f"Restored image directory not found: {sr_dir}")

    ref_dir = Path(args.ref_dir) if args.ref_dir else None
    if ref_dir is not None and not ref_dir.is_dir():
        raise FileNotFoundError(f"Reference image directory not found: {ref_dir}")

    metrics = list(dict.fromkeys(args.metrics))
    needs_ref = [m for m in metrics if m in FULL_REF_METRICS or m == "fid"]
    if needs_ref and ref_dir is None:
        raise ValueError(f"Metrics {needs_ref} require --ref_dir (or --hr_dir).")

    pairs = match_pairs(sr_dir, ref_dir)
    if args.limit > 0:
        pairs = pairs[: args.limit]
    if not pairs:
        target = f"{sr_dir} and {ref_dir}" if ref_dir else str(sr_dir)
        raise FileNotFoundError(f"No matched images found in {target}")
    print(f"Matched images: {len(pairs)}")

    device = torch.device(args.device)
    want_fid = "fid" in metrics
    want_deg = "deg" in metrics
    want_lmd = "lmd" in metrics
    pyiqa_names = [m for m in metrics if m not in {"fid", "deg", "lmd"}]

    pyiqa = _import_optional("pyiqa", "pyiqa") if (pyiqa_names or want_fid) else None
    full_ref_mods, no_ref_mods = {}, {}
    for name in pyiqa_names:
        metric_dev = torch.device("cpu") if name == "niqe" else device
        mod = pyiqa.create_metric(name, device=metric_dev)
        if hasattr(mod, "eval"):
            mod.eval()
        if name in FULL_REF_METRICS:
            full_ref_mods[name] = mod
        else:
            no_ref_mods[name] = mod

    fid_metric = pyiqa.create_metric("fid", device=device) if want_fid else None
    if fid_metric is not None and hasattr(fid_metric, "eval"):
        fid_metric.eval()

    face_calc = FaceMetricsCalculator(device, want_deg, want_lmd, args.dlib_predictor) if (want_deg or want_lmd) else None

    sums = {m: 0.0 for m in pyiqa_names + (["deg"] if want_deg else []) + (["lmd"] if want_lmd else [])}
    counts = {k: 0 for k in sums}

    if sums:
        loader = DataLoader(
            EvalDataset(pairs), batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=("cuda" in str(device)), drop_last=False,
        )
        for batch in tqdm(loader, desc="Evaluating"):
            sr = batch["sr"].to(device, non_blocking=True)
            ref = batch["ref"].to(device, non_blocking=True) if ref_dir else None
            with torch.no_grad():
                for name, mod in full_ref_mods.items():
                    val = mod(sr, ref).mean()
                    sums[name] += float(val.cpu()) * sr.size(0)
                    counts[name] += sr.size(0)
                for name, mod in no_ref_mods.items():
                    val = mod(sr).mean()
                    sums[name] += float(val.cpu()) * sr.size(0)
                    counts[name] += sr.size(0)
                if face_calc is not None and ref is not None:
                    deg_vals, lmd_vals = face_calc.compute_batch(sr, ref)
                    if want_deg:
                        valid = [v for v in deg_vals if not np.isnan(v)]
                        sums["deg"] += sum(valid)
                        counts["deg"] += len(valid)
                    if want_lmd:
                        valid = [v for v in lmd_vals if not np.isnan(v)]
                        sums["lmd"] += sum(valid)
                        counts["lmd"] += len(valid)

    results = {k: (sums[k] / counts[k] if counts[k] > 0 else None) for k in sums}
    if want_fid and fid_metric is not None:
        results["fid"] = float(fid_metric(str(sr_dir), str(ref_dir)))

    print("\n==== Results ====")
    for key in sorted(results.keys()):
        val = results[key]
        print(f"{key:10s}: {val if val is None else f'{val:.6f}'}")

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"ref_dir": str(ref_dir) if ref_dir else None, "sr_dir": str(sr_dir), "metrics": results}
        out_path.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"\nSaved JSON to: {out_path}")


if __name__ == "__main__":
    main()
