#!/usr/bin/env python3
"""
Sheng Gate 1B: Question-vs-Answer Prompt Check & Spoken Content Audit
====================================================================
Compares prompt question text against spoken human transcripts using RapidFuzz
and integrates Gate 1A waveform physics to categorize all 100,415 clips into:
1. GATE1_PASS_VALID_ANSWER (Clean declarative answers)
2. GATE1_REVIEW_QUESTION_PLUS_ANSWER (Question repeated + answer spoken)
3. GATE1_FAIL_PURE_QUESTION (Prompt question read verbatim)
4. GATE1_FAIL_BLANK_AUDIO (Blank / Mute audio from Gate 1A)
5. GATE1_PASS_UNLABELLED_COLLECTION (Unlabelled raw collection audio)
"""

import argparse
import csv
import os
import re
import string
import sys
import time
from collections import Counter
from rapidfuzz import fuzz

csv.field_size_limit(20 * 1024 * 1024)

PUNCT_TABLE = str.maketrans("", "", string.punctuation + "“”‘’…'")


def normalize_text(text: str) -> str:
    if not text:
        return ""
    t = text.lower().translate(PUNCT_TABLE)
    return re.sub(r"\s+", " ", t).strip()


def classify_question_answer_relationship(q_raw: str, tx_raw: str, asr_raw: str) -> dict:
    q_norm = normalize_text(q_raw)
    tx_norm = normalize_text(tx_raw)
    asr_norm = normalize_text(asr_raw)

    target_norm = tx_norm if tx_norm else asr_norm
    if not q_norm or not target_norm:
        return {
            "qa_status": "NO_PROMPT_OR_TEXT",
            "fuzz_ratio": 0.0,
            "fuzz_partial_ratio": 0.0,
            "fuzz_token_set_ratio": 0.0,
            "q_words_cnt": len(q_norm.split()) if q_norm else 0,
            "tx_words_cnt": len(target_norm.split()) if target_norm else 0,
            "new_words_cnt": 0,
            "qa_decision": "PASS" if target_norm else "UNLABELLED",
            "qa_reason": "No prompt question or no transcript to compare",
        }

    q_words = q_norm.split()
    target_words = target_norm.split()
    q_words_set = set(q_words)

    f_ratio = round(fuzz.ratio(q_norm, target_norm), 1)
    f_partial = round(fuzz.partial_ratio(q_norm, target_norm), 1)
    f_token_set = round(fuzz.token_set_ratio(q_norm, target_norm), 1)

    new_words = [w for w in target_words if w not in q_words_set]
    new_words_cnt = len(new_words)
    q_words_cnt = len(q_words)
    tx_words_cnt = len(target_words)

    has_question_mark = "?" in tx_raw

    # 1. PURE QUESTION ONLY (Read question verbatim, no answer)
    if (f_partial >= 78.0 or f_ratio >= 65.0) and new_words_cnt <= 3:
        qa_status = "PURE_QUESTION_ONLY"
        qa_decision = "RECOLLECTION_REQUIRED"
        qa_reason = f"Read prompt question verbatim ({f_partial}% partial match, only {new_words_cnt} new words)"

    # 2. QUESTION PLUS ANSWER (Question repeated, then answer spoken)
    elif (f_partial >= 78.0 or (has_question_mark and f_token_set >= 70.0)) and new_words_cnt >= 4:
        qa_status = "QUESTION_PLUS_ANSWER"
        qa_decision = "MANUAL_REVALIDATION"
        qa_reason = f"Question repeated sequentially ({f_partial}% partial match) followed by {new_words_cnt} answer words"

    # 3. KEYWORD OVERLAP ANSWER (Natural answer using question vocabulary)
    elif f_token_set >= 70.0 and f_partial < 68.0 and new_words_cnt >= 4:
        qa_status = "KEYWORD_OVERLAP_ANSWER"
        qa_decision = "PASS"
        qa_reason = f"Natural answer echoing prompt keywords (TokenSet={f_token_set}%, Partial={f_partial}%, {new_words_cnt} new words)"

    # 4. NORMAL ANSWER
    else:
        qa_status = "NORMAL_ANSWER"
        qa_decision = "PASS"
        qa_reason = f"Standard answer (TokenSet={f_token_set}%, Partial={f_partial}%, {new_words_cnt} new words)"

    return {
        "qa_status": qa_status,
        "fuzz_ratio": f_ratio,
        "fuzz_partial_ratio": f_partial,
        "fuzz_token_set_ratio": f_token_set,
        "q_words_cnt": q_words_cnt,
        "tx_words_cnt": tx_words_cnt,
        "new_words_cnt": new_words_cnt,
        "qa_decision": qa_decision,
        "qa_reason": qa_reason,
    }


def main():
    parser = argparse.ArgumentParser(description="Sheng Gate 1B Prompt Audit")
    parser.add_argument("--manifest", default="sheng_all_manifest.tsv", help="Path to Sheng master manifest")
    parser.add_argument("--gate1a", default="sheng_gate1a_metrics.tsv", help="Path to Gate 1A waveform metrics TSV")
    parser.add_argument("--out", default="sheng_gate1b_qa_metrics.tsv", help="Output path for Gate 1B metrics TSV")
    parser.add_argument("--out_dir", default=".", help="Directory to output split TSVs")
    args = parser.parse_args()

    print("=" * 80)
    print("SHENG GATE 1B: QUESTION-VS-ANSWER PROMPT CHECK & CONTENT AUDIT")
    print("=" * 80)
    print(f"Manifest    : {args.manifest}")
    print(f"Gate 1A TSV : {args.gate1a}")
    print(f"Output TSV  : {args.out}")
    print("=" * 80)

    t0 = time.time()

    # Load Gate 1A physics
    print(f"1. Loading Gate 1A waveform results from: {args.gate1a}...", flush=True)
    gate1a_data = {}
    if os.path.exists(args.gate1a):
        with open(args.gate1a, "r", encoding="utf-8", errors="ignore") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                gate1a_data[r["audio_filename"]] = r
        print(f"   Loaded Gate 1A results for {len(gate1a_data):,} clips.\n", flush=True)
    else:
        print(f"   WARNING: Gate 1A file '{args.gate1a}' not found! Blank audio filter will default to False.\n")

    out_fieldnames = [
        "audio_filename", "language", "dataset_id", "worker_id", "category",
        "is_blank_audio", "audio_duration_s", "peak_dbfs", "rms_dbfs", "speech_ratio",
        "question_text", "human_transcript", "asr_transcript",
        "qa_status", "qa_decision", "fuzz_ratio", "fuzz_partial_ratio", "fuzz_token_set_ratio",
        "q_words_cnt", "tx_words_cnt", "new_words_cnt", "qa_reason", "gate1_composite_status"
    ]

    status_counts = Counter()
    decision_counts = Counter()
    composite_counts = Counter()

    # 5 Output TSVs to create directly
    os.makedirs(args.out_dir, exist_ok=True)
    clean_valid_rows = []
    review_qa_rows = []
    recollect_question_rows = []
    recollect_blank_rows = []
    unlabelled_rows = []

    total_rows = 0
    with open(args.manifest, "r", encoding="utf-8", errors="ignore") as in_fp, \
         open(args.out, "w", encoding="utf-8", newline="") as out_fp:

        reader = csv.DictReader(in_fp, delimiter="\t")
        writer = csv.DictWriter(out_fp, fieldnames=out_fieldnames, delimiter="\t")
        writer.writeheader()

        for r in reader:
            total_rows += 1
            fn = r["audio_filename"]
            g1a = gate1a_data.get(fn, {})
            is_blank = g1a.get("is_blank_audio", "False").lower() == "true"

            q_raw = r.get("question_text", "")
            tx_raw = r.get("human_transcript", "")
            asr_raw = r.get("asr_transcript", "")
            cat = r.get("category", "")

            # Classify Q vs A
            qa_res = classify_question_answer_relationship(q_raw, tx_raw, asr_raw)

            # Determine composite status
            has_tx = bool(tx_raw.strip())
            if is_blank:
                composite_status = "GATE1_FAIL_BLANK_AUDIO"
            elif not has_tx or cat == "COLLECTION_ONLY_UNLABELLED" or cat == "TRANSCRIBED_STAGE_EMPTY_TX":
                composite_status = "GATE1_PASS_UNLABELLED_COLLECTION"
            elif qa_res["qa_decision"] == "RECOLLECTION_REQUIRED":
                composite_status = "GATE1_FAIL_PURE_QUESTION"
            elif qa_res["qa_decision"] == "MANUAL_REVALIDATION":
                composite_status = "GATE1_REVIEW_QUESTION_PLUS_ANSWER"
            else:
                composite_status = "GATE1_PASS_VALID_ANSWER"

            status_counts[qa_res["qa_status"]] += 1
            decision_counts[qa_res["qa_decision"]] += 1
            composite_counts[composite_status] += 1

            out_row = {
                "audio_filename": fn,
                "language": r.get("language", "Sheng"),
                "dataset_id": r.get("dataset_id", ""),
                "worker_id": r.get("worker_id", ""),
                "category": cat,
                "is_blank_audio": str(is_blank),
                "audio_duration_s": g1a.get("audio_duration_s", r.get("audio_duration_seconds", "")),
                "peak_dbfs": g1a.get("peak_dbfs", ""),
                "rms_dbfs": g1a.get("rms_dbfs", ""),
                "speech_ratio": g1a.get("speech_ratio", ""),
                "question_text": q_raw,
                "human_transcript": tx_raw,
                "asr_transcript": asr_raw,
                "qa_status": qa_res["qa_status"],
                "qa_decision": qa_res["qa_decision"],
                "fuzz_ratio": qa_res["fuzz_ratio"],
                "fuzz_partial_ratio": qa_res["fuzz_partial_ratio"],
                "fuzz_token_set_ratio": qa_res["fuzz_token_set_ratio"],
                "q_words_cnt": qa_res["q_words_cnt"],
                "tx_words_cnt": qa_res["tx_words_cnt"],
                "new_words_cnt": qa_res["new_words_cnt"],
                "qa_reason": qa_res["qa_reason"],
                "gate1_composite_status": composite_status
            }
            writer.writerow(out_row)

            # Route to 5 split buckets
            if composite_status == "GATE1_PASS_VALID_ANSWER":
                clean_valid_rows.append(out_row)
            elif composite_status == "GATE1_REVIEW_QUESTION_PLUS_ANSWER":
                review_qa_rows.append(out_row)
            elif composite_status == "GATE1_FAIL_PURE_QUESTION":
                recollect_question_rows.append(out_row)
            elif composite_status == "GATE1_FAIL_BLANK_AUDIO":
                recollect_blank_rows.append(out_row)
            elif composite_status == "GATE1_PASS_UNLABELLED_COLLECTION":
                unlabelled_rows.append(out_row)

            if total_rows % 20000 == 0:
                print(f"  Processed {total_rows:,}/100,415 clips...", flush=True)

    # Save 5 outcome files
    f_map = [
        ("sheng_gate1_clean_valid_answers.tsv", clean_valid_rows),
        ("sheng_gate1_manual_review_q_plus_a.tsv", review_qa_rows),
        ("sheng_gate1_recollect_pure_question_reads.tsv", recollect_question_rows),
        ("sheng_gate1_recollect_blank_dead_air_audio.tsv", recollect_blank_rows),
        ("sheng_gate1_unlabelled_collection_audio.tsv", unlabelled_rows),
    ]

    for fname, rows in f_map:
        fpath = os.path.join(args.out_dir, fname)
        with open(fpath, "w", encoding="utf-8", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=out_fieldnames, delimiter="\t")
            w.writeheader()
            w.writerows(rows)

    elapsed = time.time() - t0
    print("\n" + "=" * 80)
    print("SHENG GATE 1B COMPLETE (Execution Time: {:.1f}s)".format(elapsed))
    print("=" * 80)
    print(f"  1. Valid Clean Answers (Clean Eligible) : {len(clean_valid_rows):>7,} ({len(clean_valid_rows)*100.0/total_rows:.2f}%)")
    print(f"  2. Question + Answer (Manual Review)    : {len(review_qa_rows):>7,} ({len(review_qa_rows)*100.0/total_rows:.2f}%)")
    print(f"  3. Pure Question Reads (Recollect)     : {len(recollect_question_rows):>7,} ({len(recollect_question_rows)*100.0/total_rows:.2f}%)")
    print(f"  4. Blank / Dead-Air (Recollect)         : {len(recollect_blank_rows):>7,} ({len(recollect_blank_rows)*100.0/total_rows:.2f}%)")
    print(f"  5. Unlabelled Raw Collection Audio      : {len(unlabelled_rows):>7,} ({len(unlabelled_rows)*100.0/total_rows:.2f}%)")
    print("-" * 80)
    print(f"  Total Accounted Clips                   : {total_rows:>7,} (100.0% Exact)")
    print("=" * 80)


if __name__ == "__main__":
    main()
