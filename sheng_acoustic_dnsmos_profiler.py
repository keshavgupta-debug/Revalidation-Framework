#!/usr/bin/env python3
"""
Sheng Acoustic & DNSMOS Profiler (Strictly Read-Only)
=====================================================
Computes SNR, Speech RMS, Noise RMS, and TorchMetrics DNSMOS (P.808, SIG, BAK, OVR)
across Accepted and Rejected Sheng recordings streamed read-only from GCS.

Zero modifications are made to any input TSVs or GCS objects.
"""

import argparse
import csv
import io
import math
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import librosa
import numpy as np
import soundfile as sf
from google.cloud import storage

try:
    import torch
    from torchmetrics.functional.audio.dnsmos import deep_noise_suppression_mean_opinion_score
    HAS_DNSMOS = True
except ImportError:
    HAS_DNSMOS = False

csv.field_size_limit(20 * 1024 * 1024)

EPS = 1e-12
DEFAULT_BUCKET = "karya-language-server-main"


def to_dbfs(linear_amp: float) -> float:
    if linear_amp <= EPS:
        return -120.0
    return round(20.0 * math.log10(max(linear_amp, EPS)), 2)


def parse_gcs_uri(uri: str) -> tuple[str, str]:
    if uri and uri.startswith("gs://"):
        parts = uri[5:].split("/", 1)
        return parts[0], parts[1]
    return DEFAULT_BUCKET, uri or ""


def download_audio_bytes(client: storage.Client, buckets: dict, gcs_uri: str, fn: str, dataset_id: str) -> tuple[bytes, str]:
    """Download audio bytes from gcs_uri or fallback GCS paths."""
    def get_bucket(bname: str):
        if bname not in buckets:
            buckets[bname] = client.bucket(bname)
        return buckets[bname]

    if gcs_uri and gcs_uri.startswith("gs://"):
        bname, blob_name = parse_gcs_uri(gcs_uri)
        if blob_name:
            return get_bucket(bname).blob(blob_name).download_as_bytes(timeout=30), gcs_uri

    # Fallback paths when gcs_uri is empty in deliverable TSVs
    candidates = [
        ("karyademo-datapoint", fn),
        ("karya-language-server-main", f"sheng/revalidation_audios/dataset_{dataset_id}/{fn}"),
        ("karya-language-server-main", f"sheng/{fn}"),
        ("karya-language-server-main", fn),
    ]
    for bname, blob_name in candidates:
        try:
            blob = get_bucket(bname).blob(blob_name)
            return blob.download_as_bytes(timeout=30), f"gs://{bname}/{blob_name}"
        except Exception:
            continue

    raise FileNotFoundError(f"Audio '{fn}' not found in GCS")


def analyze_audio_metrics(raw_bytes: bytes, compute_dnsmos: bool = True, top_db_vad: float = 30.0) -> dict:
    """Compute Speech RMS, Noise RMS, SNR, and DNSMOS from raw WAV bytes."""
    if not raw_bytes or len(raw_bytes) < 44:
        return {"error": "EMPTY_OR_CORRUPT_BYTES"}

    data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
    num_frames, num_channels = data.shape
    if num_frames == 0 or sr <= 0:
        return {"error": "ZERO_FRAMES"}

    mono = data.mean(axis=1) if num_channels > 1 else data[:, 0]
    duration_s = round(num_frames / float(sr), 4)

    peak_dbfs = to_dbfs(float(np.max(np.abs(mono))))
    overall_rms_dbfs = to_dbfs(float(np.sqrt(np.mean(mono * mono))))

    # VAD split for Speech RMS vs Noise RMS
    frame_len = 1024
    hop_len = 256
    intervals = librosa.effects.split(y=mono, top_db=top_db_vad, frame_length=frame_len, hop_length=hop_len)

    speech_mask = np.zeros(num_frames, dtype=bool)
    for start, end in intervals:
        speech_mask[start:end] = True

    speech_samples = mono[speech_mask]
    noise_samples = mono[~speech_mask]

    if len(speech_samples) > 0:
        speech_rms_dbfs = to_dbfs(float(np.sqrt(np.mean(speech_samples * speech_samples))))
    else:
        speech_rms_dbfs = overall_rms_dbfs

    if len(noise_samples) > 0:
        noise_rms_dbfs = to_dbfs(float(np.sqrt(np.mean(noise_samples * noise_samples))))
    else:
        # Fallback to 15th-percentile frame RMS if no silence frames were isolated
        rms_frames = librosa.feature.rms(y=mono, frame_length=frame_len, hop_length=hop_len)[0]
        noise_rms_dbfs = to_dbfs(float(np.percentile(rms_frames, 15)))

    snr_db_est = round(speech_rms_dbfs - noise_rms_dbfs, 2)
    speech_ratio = round(float(np.sum(speech_mask)) / float(num_frames), 4)

    dnsmos_p808 = None
    dnsmos_sig = None
    dnsmos_bak = None
    dnsmos_ovr = None

    if compute_dnsmos and HAS_DNSMOS:
        audio_16k = mono if sr == 16000 else librosa.resample(mono, orig_sr=sr, target_sr=16000)
        tensor_16k = torch.from_numpy(audio_16k).float()
        scores = deep_noise_suppression_mean_opinion_score(tensor_16k, fs=16000, personalized=False)
        dnsmos_p808 = round(float(scores[0].item()), 4)
        dnsmos_sig = round(float(scores[1].item()), 4)
        dnsmos_bak = round(float(scores[2].item()), 4)
        dnsmos_ovr = round(float(scores[3].item()), 4)

    return {
        "duration_s": duration_s,
        "sample_rate_hz": int(sr),
        "peak_dbfs": peak_dbfs,
        "overall_rms_dbfs": overall_rms_dbfs,
        "speech_rms_dbfs": speech_rms_dbfs,
        "noise_rms_dbfs": noise_rms_dbfs,
        "snr_db_est": snr_db_est,
        "speech_ratio": speech_ratio,
        "dnsmos_p808": dnsmos_p808,
        "dnsmos_sig": dnsmos_sig,
        "dnsmos_bak": dnsmos_bak,
        "dnsmos_ovr": dnsmos_ovr,
        "error": "",
    }


def load_rows_readonly(tsv_path: str, cohort_label: str, sample_n: int, seed: int) -> list[dict]:
    if not os.path.exists(tsv_path):
        raise FileNotFoundError(f"Input TSV not found: {tsv_path}")
    with open(tsv_path, "r", encoding="utf-8", errors="ignore") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if sample_n > 0 and len(rows) > sample_n:
        rng = random.Random(seed)
        rows = rng.sample(rows, sample_n)
    for r in rows:
        r["_cohort"] = cohort_label
    return rows


def print_distribution_summary(results: list[dict], metric: str) -> None:
    print(f"\n--- {metric} Distribution ---")
    for cohort in ["ACCEPTED", "REJECTED"]:
        vals = [r[metric] for r in results if r["cohort"] == cohort and r.get(metric) not in (None, "")]
        if not vals:
            print(f"  {cohort:8s}: N=0")
            continue
        arr = np.array(vals, dtype=float)
        print(
            f"  {cohort:8s}: N={len(arr):,} | Mean={np.mean(arr):.2f} | "
            f"P10={np.percentile(arr, 10):.2f} | P25={np.percentile(arr, 25):.2f} | "
            f"Median={np.median(arr):.2f} | P75={np.percentile(arr, 75):.2f} | P90={np.percentile(arr, 90):.2f}"
        )


def main():
    parser = argparse.ArgumentParser(description="Read-Only Sheng Acoustic & DNSMOS Profiler")
    parser.add_argument("--accepted-tsv", required=True, help="Path to accepted TSV (read-only)")
    parser.add_argument("--rejected-tsv", required=True, help="Path to rejected/quarantined TSV (read-only)")
    parser.add_argument("--out", default="sheng_acoustic_profile_metrics.tsv", help="Output metrics TSV")
    parser.add_argument("--sample-per-bucket", type=int, default=500, help="Random sample per cohort (0 = all)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--workers", type=int, default=16, help="Parallel GCS download/analysis threads")
    parser.add_argument("--gcs-key", default=None, help="Optional GCS service account JSON path")
    parser.add_argument("--skip-dnsmos", action="store_true", help="Skip DNSMOS computation")
    args = parser.parse_args()

    compute_dnsmos = (not args.skip_dnsmos) and HAS_DNSMOS
    if not args.skip_dnsmos and not HAS_DNSMOS:
        print("WARNING: torchmetrics[audio] not installed. Running SNR/RMS only (use pip install 'torchmetrics[audio]' onnxruntime for DNSMOS).")

    accepted_rows = load_rows_readonly(args.accepted_tsv, "ACCEPTED", args.sample_per_bucket, args.seed)
    rejected_rows = load_rows_readonly(args.rejected_tsv, "REJECTED", args.sample_per_bucket, args.seed)
    all_rows = accepted_rows + rejected_rows

    print(f"Loaded {len(accepted_rows):,} ACCEPTED and {len(rejected_rows):,} REJECTED clips (Total: {len(all_rows):,}).")
    client = storage.Client.from_service_account_json(args.gcs_key) if args.gcs_key else storage.Client()
    buckets = {}

    def process_row(row: dict) -> dict:
        fn = row.get("audio_filename", "")
        ds_id = str(row.get("dataset_id", "")).strip()
        gcs_uri = row.get("gcs_uri", "").strip()
        try:
            raw, resolved_uri = download_audio_bytes(client, buckets, gcs_uri, fn, ds_id)
            metrics = analyze_audio_metrics(raw, compute_dnsmos=compute_dnsmos)
            gcs_uri = resolved_uri
        except Exception as e:
            metrics = {"error": str(e)[:120]}

        return {
            "cohort": row["_cohort"],
            "audio_filename": fn,
            "dataset_id": row.get("dataset_id", ""),
            "gcs_uri": gcs_uri,
            "reason": row.get("reason", row.get("exclusion_reason", "")),
            "norm_wer": row.get("norm_wer", row.get("wer", "")),
            "char_sim": row.get("char_sim", ""),
            **metrics,
        }

    t0 = time.time()
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(process_row, r) for r in all_rows]
        for i, fut in enumerate(as_completed(futures), 1):
            results.append(fut.result())
            if i % 100 == 0 or i == len(all_rows):
                print(f"  Processed {i:,}/{len(all_rows):,} clips ({time.time() - t0:.1f}s)...", flush=True)

    fieldnames = [
        "cohort", "audio_filename", "dataset_id", "reason", "norm_wer", "char_sim",
        "duration_s", "sample_rate_hz", "peak_dbfs", "overall_rms_dbfs",
        "speech_rms_dbfs", "noise_rms_dbfs", "snr_db_est", "speech_ratio",
        "dnsmos_p808", "dnsmos_sig", "dnsmos_bak", "dnsmos_ovr", "error", "gcs_uri",
    ]
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

    print(f"\nSaved per-recording metrics to: {args.out}")
    for m in ["snr_db_est", "speech_rms_dbfs", "noise_rms_dbfs", "dnsmos_sig", "dnsmos_bak", "dnsmos_ovr"]:
        print_distribution_summary(results, m)


if __name__ == "__main__":
    main()
