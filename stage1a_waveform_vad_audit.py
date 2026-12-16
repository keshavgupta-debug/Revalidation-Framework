#!/usr/bin/env python3
"""
Maasai Gate 1A: Waveform Physics & Librosa VAD Audit
===================================================
Performs physical signal and Voice Activity Detection (VAD) analysis
directly on audio streamed from GCS into memory.

Libraries used:
- librosa: Core audio forensics (RMS, dBFS, duration) + VAD (librosa.effects.split)
- soundfile / numpy: Fast I/O and vector math
- google-cloud-storage: In-memory GCS streaming (read-only)

Can be executed on any CPU-based VM (e.g. 16-64 vCPUs) or GPU VM.
"""

import argparse
import csv
import io
import math
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import soundfile as sf
import librosa
from google.cloud import storage

csv.field_size_limit(20 * 1024 * 1024)

DEFAULT_MANIFEST = "maasai_all_manifest.tsv"
DEFAULT_OUT = "maasai_gate1a_metrics.tsv"
DEFAULT_BUCKET = "karya-language-server-main"

EPS = 1e-12


def to_dbfs(linear_amp: float) -> float:
    if linear_amp <= EPS:
        return -120.0
    return round(20.0 * math.log10(max(linear_amp, EPS)), 2)


def analyze_audio_bytes(raw_bytes: bytes, top_db_vad: float = 30.0) -> dict:
    """Analyze raw WAV bytes using librosa & numpy for physical energy + VAD intervals."""
    if not raw_bytes or len(raw_bytes) < 44:
        return {
            "duration_s": 0.0,
            "sample_rate_hz": 0,
            "channels": 0,
            "peak_dbfs": -120.0,
            "rms_dbfs": -120.0,
            "clipping_ratio": 0.0,
            "active_speech_duration_s": 0.0,
            "speech_ratio": 0.0,
            "speech_segments_count": 0,
            "longest_pause_s": 0.0,
            "snr_db_est": 0.0,
            "is_blank_audio": True,
            "flags": "EMPTY_OR_CORRUPT_BYTES",
        }

    buf = io.BytesIO(raw_bytes)
    # Read via soundfile into float32 normalized [-1.0, 1.0]
    data, sr = sf.read(buf, dtype="float32", always_2d=True)
    num_frames, num_channels = data.shape
    duration_s = round(num_frames / float(sr), 4) if sr > 0 else 0.0

    if num_frames == 0 or sr <= 0:
        return {
            "duration_s": 0.0,
            "sample_rate_hz": int(sr),
            "channels": int(num_channels),
            "peak_dbfs": -120.0,
            "rms_dbfs": -120.0,
            "clipping_ratio": 0.0,
            "active_speech_duration_s": 0.0,
            "speech_ratio": 0.0,
            "speech_segments_count": 0,
            "longest_pause_s": 0.0,
            "snr_db_est": 0.0,
            "is_blank_audio": True,
            "flags": "ZERO_FRAMES",
        }

    # Mix to mono for energy, SNR, and VAD analysis
    mono = data.mean(axis=1) if num_channels > 1 else data[:, 0]

    # 1. Peak Amplitude (dBFS)
    peak_amp = float(np.max(np.abs(mono)))
    peak_dbfs = to_dbfs(peak_amp)

    # 2. RMS Energy (dBFS) using librosa
    frame_len = 1024
    hop_len = 256
    rms_frames = librosa.feature.rms(y=mono, frame_length=frame_len, hop_length=hop_len)[0]
    overall_rms = float(np.sqrt(np.mean(mono * mono)))
    rms_dbfs = to_dbfs(overall_rms)

    # 3. Clipping ratio (samples >= 0.999)
    clipped = int(np.sum(np.abs(data) >= 0.999))
    clipping_ratio = round(clipped / float(data.size), 6)

    # 4. Librosa VAD Analysis (librosa.effects.split)
    # Splits non-silent intervals where energy is within top_db of peak
    intervals = librosa.effects.split(y=mono, top_db=top_db_vad, frame_length=frame_len, hop_length=hop_len)
    speech_segments_count = len(intervals)

    active_speech_frames = 0
    longest_pause_frames = 0
    last_end = 0

    for start, end in intervals:
        active_speech_frames += (end - start)
        pause = start - last_end
        if pause > longest_pause_frames:
            longest_pause_frames = pause
        last_end = end
    # Check pause at end of clip
    if num_frames - last_end > longest_pause_frames:
        longest_pause_frames = num_frames - last_end

    active_speech_duration_s = round(active_speech_frames / float(sr), 4)
    speech_ratio = round(active_speech_duration_s / max(duration_s, EPS), 4)
    longest_pause_s = round(longest_pause_frames / float(sr), 4)

    # 5. Non-intrusive SNR estimate: frame power p95 (speech) vs p15 (noise floor)
    frame_power = np.maximum(rms_frames * rms_frames, EPS)
    p_speech = float(np.percentile(frame_power, 95))
    p_noise = float(np.percentile(frame_power, 15))
    snr_db_est = round(10.0 * math.log10(max(p_speech / max(p_noise, EPS), 1.0)), 2)

    # 6. Flagging Logic
    flags = []
    is_blank = False

    if peak_dbfs < -35.0 or rms_dbfs < -50.0:
        is_blank = True
        flags.append(f"BLANK_OR_MUTE(peak={peak_dbfs}dB,rms={rms_dbfs}dB)")

    if speech_ratio < 0.08 or active_speech_duration_s < 0.5:
        is_blank = True
        flags.append(f"DEAD_AIR(speech_ratio={speech_ratio*100:.1f}%,active={active_speech_duration_s:.2f}s)")
    elif speech_ratio < 0.25:
        flags.append(f"LOW_SPEECH_DENSITY({speech_ratio*100:.1f}%)")

    if clipping_ratio > 0.01:
        flags.append(f"CLIPPING({clipping_ratio*100:.2f}%)")

    if snr_db_est < 6.0 and not is_blank:
        flags.append(f"LOW_SNR({snr_db_est:.1f}dB)")

    if sr != 16000:
        flags.append(f"NON_STANDARD_SR({sr}Hz)")

    return {
        "duration_s": duration_s,
        "sample_rate_hz": int(sr),
        "channels": int(num_channels),
        "peak_dbfs": peak_dbfs,
        "rms_dbfs": rms_dbfs,
        "clipping_ratio": clipping_ratio,
        "active_speech_duration_s": active_speech_duration_s,
        "speech_ratio": speech_ratio,
        "speech_segments_count": speech_segments_count,
        "longest_pause_s": longest_pause_s,
        "snr_db_est": snr_db_est,
        "is_blank_audio": is_blank,
        "flags": ";".join(flags),
    }


def parse_gcs_uri(uri: str) -> tuple[str, str]:
    if uri.startswith("gs://"):
        parts = uri[5:].split("/", 1)
        return parts[0], parts[1]
    return DEFAULT_BUCKET, uri


def main():
    parser = argparse.ArgumentParser(description="Maasai Gate 1A Waveform & VAD Audit")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST, help="Path to input manifest TSV")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Path to output metrics TSV")
    parser.add_argument("--gcs-key", default=None, help="Service account JSON key (optional if ADC works on VM)")
    parser.add_argument("--workers", type=int, default=32, help="Number of parallel worker threads")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit of rows to process for testing")
    args = parser.parse_args()

    print("=" * 75)
    print("MAASAI GATE 1A: WAVEFORM PHYSICS & LIBROSA VAD AUDIT")
    print("=" * 75)
    print(f"  Manifest       : {args.manifest}")
    print(f"  Output TSV     : {args.out}")
    print(f"  Parallel Threads: {args.workers}")
    print(f"  Test Limit     : {args.limit or 'ALL'}")
    print("=" * 75, flush=True)

    t0 = time.time()
    client = storage.Client.from_service_account_json(args.gcs_key) if args.gcs_key else storage.Client()

    with open(args.manifest, "r", encoding="utf-8", errors="ignore") as f:
        reader = list(csv.DictReader(f, delimiter="\t"))

    if args.limit:
        reader = reader[:args.limit]

    total = len(reader)
    print(f"Loaded {total:,} audio entries from manifest. Starting analysis...\n", flush=True)

    out_fieldnames = [
        "audio_filename", "language", "dataset_id", "worker_id", "category",
        "audio_duration_s", "sample_rate_hz", "channels",
        "peak_dbfs", "rms_dbfs", "clipping_ratio",
        "active_speech_duration_s", "speech_ratio", "speech_segments_count", "longest_pause_s",
        "snr_db_est", "is_blank_audio", "audio_quality_flags", "gcs_uri"
    ]

    # Pre-instantiate bucket cache per thread/main
    buckets = {}

    def get_bucket(bname):
        if bname not in buckets:
            buckets[bname] = client.bucket(bname)
        return buckets[bname]

    def process_item(row):
        fn = row["audio_filename"]
        gcs_uri = row.get("gcs_uri", "")
        bname, blob_name = parse_gcs_uri(gcs_uri)
        try:
            b = get_bucket(bname)
            blob = b.blob(blob_name)
            raw = blob.download_as_bytes(timeout=30)
            res = analyze_audio_bytes(raw)
            return (fn, row, res, None)
        except Exception as e:
            return (fn, row, None, str(e))

    counts = Counter()
    blank_count = 0
    clipping_count = 0
    low_snr_count = 0
    total_audio_hours = 0.0
    total_speech_hours = 0.0

    with open(args.out, "w", encoding="utf-8", newline="") as out_fp:
        writer = csv.DictWriter(out_fp, fieldnames=out_fieldnames, delimiter="\t")
        writer.writeheader()

        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(process_item, r) for r in reader]
            done = 0

            for fut in as_completed(futures):
                fn, row, res, err = fut.result()
                done += 1

                if err or res is None:
                    counts["ERROR"] += 1
                    out_row = {
                        "audio_filename": fn,
                        "language": row.get("language", "Maasai"),
                        "dataset_id": row.get("dataset_id", ""),
                        "worker_id": row.get("worker_id", ""),
                        "category": row.get("category", ""),
                        "audio_duration_s": 0.0,
                        "sample_rate_hz": 0,
                        "channels": 0,
                        "peak_dbfs": -120.0,
                        "rms_dbfs": -120.0,
                        "clipping_ratio": 0.0,
                        "active_speech_duration_s": 0.0,
                        "speech_ratio": 0.0,
                        "speech_segments_count": 0,
                        "longest_pause_s": 0.0,
                        "snr_db_est": 0.0,
                        "is_blank_audio": "True",
                        "audio_quality_flags": f"GCS_DOWNLOAD_ERROR({err})",
                        "gcs_uri": row.get("gcs_uri", ""),
                    }
                    blank_count += 1
                else:
                    counts["SUCCESS"] += 1
                    dur = res["duration_s"]
                    speech_dur = res["active_speech_duration_s"]
                    total_audio_hours += dur / 3600.0
                    total_speech_hours += speech_dur / 3600.0

                    if res["is_blank_audio"]:
                        blank_count += 1
                    if res["clipping_ratio"] > 0.01:
                        clipping_count += 1
                    if res["snr_db_est"] < 6.0 and not res["is_blank_audio"]:
                        low_snr_count += 1

                    out_row = {
                        "audio_filename": fn,
                        "language": row.get("language", "Maasai"),
                        "dataset_id": row.get("dataset_id", ""),
                        "worker_id": row.get("worker_id", ""),
                        "category": row.get("category", ""),
                        "audio_duration_s": dur,
                        "sample_rate_hz": res["sample_rate_hz"],
                        "channels": res["channels"],
                        "peak_dbfs": res["peak_dbfs"],
                        "rms_dbfs": res["rms_dbfs"],
                        "clipping_ratio": res["clipping_ratio"],
                        "active_speech_duration_s": speech_dur,
                        "speech_ratio": res["speech_ratio"],
                        "speech_segments_count": res["speech_segments_count"],
                        "longest_pause_s": res["longest_pause_s"],
                        "snr_db_est": res["snr_db_est"],
                        "is_blank_audio": str(res["is_blank_audio"]),
                        "audio_quality_flags": res["flags"],
                        "gcs_uri": row.get("gcs_uri", ""),
                    }

                writer.writerow(out_row)

                if done % 500 == 0 or done == total:
                    out_fp.flush()
                    elapsed = max(time.time() - t0, 0.001)
                    rate = done / elapsed
                    print(
                        f"  [{done:,}/{total:,}] ({done*100.0/total:.1f}%) | "
                        f"blank={blank_count:,} clip={clipping_count:,} low_snr={low_snr_count:,} err={counts['ERROR']} | "
                        f"{rate:.1f} files/s | elapsed={elapsed:.1f}s",
                        flush=True
                    )

    elapsed = time.time() - t0
    print("\n" + "=" * 75)
    print("GATE 1A WAVEFORM & VAD AUDIT COMPLETE")
    print("=" * 75)
    print(f"  Total Clips Audited    : {done:,}")
    print(f"  Total Audio Time       : {total_audio_hours:.2f} hours")
    print(f"  Total Active Speech    : {total_speech_hours:.2f} hours (VAD Speech Efficiency: {total_speech_hours*100/max(total_audio_hours,0.001):.1f}%)")
    print(f"  Blank / Dead-Air Audio : {blank_count:,} ({blank_count*100.0/max(done,1):.2f}%)")
    print(f"  Severe Clipping (>1%)  : {clipping_count:,} ({clipping_count*100.0/max(done,1):.2f}%)")
    print(f"  Low SNR (<6dB)         : {low_snr_count:,} ({low_snr_count*100.0/max(done,1):.2f}%)")
    print(f"  Download Errors        : {counts['ERROR']:,}")
    print(f"  Elapsed Wall Time      : {elapsed:.1f}s ({elapsed/60.0:.2f} min)")
    print(f"  Results Saved To       : {args.out}")
    print("=" * 75)


if __name__ == "__main__":
    main()
