# -*- coding: utf-8 -*-
"""Benchmark 1/3: raw ONNX (fp32, 256x256 static) on SOTS pairs.

256 tiles over the original image, reflect-pad the edge tiles.
Prints per-image latency and PSNR against GT.
"""
import os
import sys
import glob
import time
import numpy as np
import cv2
import onnxruntime as ort

TILE = 256
LIMIT = 10


def list_pairs(lq_dir, gt_dir):
    """SOTS naming: hazy '1400_3.png' -> gt '1400.png'. One sample per scene."""
    out, seen = [], set()
    for p in sorted(glob.glob(os.path.join(lq_dir, '*'))):
        n = os.path.basename(p)
        stem, ext = os.path.splitext(n)
        base = stem.rsplit('_', 1)[0] if '_' in stem else stem
        if base in seen:
            continue
        g = os.path.join(gt_dir, base + ext)
        if os.path.exists(g):
            seen.add(base)
            out.append((n, p, g))
            if len(out) >= LIMIT:
                break
    return out


def run_tiles(sess, iname, rgb):
    h, w = rgb.shape[:2]
    pred = np.zeros((h, w, 3), dtype=np.float32)
    ys = list(range(0, h, TILE))
    xs = list(range(0, w, TILE))
    for y0 in ys:
        for x0 in xs:
            th = min(TILE, h - y0)
            tw = min(TILE, w - x0)
            patch = rgb[y0:y0 + th, x0:x0 + tw]
            pad_h, pad_w = TILE - th, TILE - tw
            if pad_h or pad_w:
                patch = np.pad(patch, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')
            x = np.transpose(patch, (2, 0, 1))[None].astype(np.float32)
            y = sess.run(None, {iname: x})[0]
            out = np.clip(y[0].transpose(1, 2, 0), 0, 1)
            pred[y0:y0 + th, x0:x0 + tw] = out[:th, :tw]
    return pred


def main():
    lq_dir, gt_dir, onnx_path = sys.argv[1], sys.argv[2], sys.argv[3]
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(onnx_path, so, providers=['CPUExecutionProvider'])
    iname = sess.get_inputs()[0].name

    pairs = list_pairs(lq_dir, gt_dir)
    print(f'ONNX  | {len(pairs)} pairs | tile={TILE}', flush=True)
    psnrs, times = [], []
    for n, lp, gp in pairs:
        lq = cv2.imread(lp, cv2.IMREAD_COLOR)
        gt = cv2.imread(gp, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(lq, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        t0 = time.perf_counter()
        pred = run_tiles(sess, iname, rgb)
        dt = (time.perf_counter() - t0) * 1000
        pred_u8 = (pred * 255.0).astype(np.uint8)
        ref = cv2.cvtColor(gt, cv2.COLOR_BGR2RGB)
        mse = np.mean((pred_u8.astype(np.float64) - ref.astype(np.float64)) ** 2)
        p = 10 * np.log10(255.0 * 255.0 / mse)
        psnrs.append(p)
        times.append(dt)
        print(f'  {n}: {dt:.1f} ms  PSNR={p:.3f}', flush=True)
    print(f'== ONNX fp32 | PSNR={np.mean(psnrs):.3f} dB | avg={np.mean(times):.1f} ms '
          f'| min={np.min(times):.1f} | max={np.max(times):.1f}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
