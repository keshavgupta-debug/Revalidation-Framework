#!/usr/bin/env python3
"""
Sheng Phase 2: Transcript Hygiene, Privacy, Sync & Explicit Profanity Audit
===========================================================================
Targets:
1. sheng_gate1_clean_valid_answers.tsv (56,886 clips)
2. sheng_gate1_manual_review_q_plus_a.tsv (6,845 clips)

Audits executed:
- Gate 2A (Markup Stripping & Hygiene): Strip <LM> tags, evaluate [inaudible] density.
- Gate 2B (Audio-Transcript Sync & Rate): Measure words per active second (speech_rate_wps), WER/CER vs ASR.
- Gate 2C (Precision Kenyan PII): Regex check for mobile (+254, 07xx, 011x), National IDs (7-8 digits), emails.
- Gate 2D (Explicit Profanity & Swearwords): Dual-channel audit (Human & ASR) against Shujaaz Sheng + severe Kenyan vulgarity lexicon.

Outputs:
1. sheng_release_ready_clean.tsv (Final Open-Source Quality)
2. sheng_phase2_manual_review.tsv (Question + Answer review queue, sanitized)
3. sheng_phase2_quarantine.tsv (Severe transcriber failures, PII, Profanity violations)
"""

import argparse
import csv
import json
import os
import re
import string
import sys
import time
from collections import Counter
from rapidfuzz import fuzz
import jiwer

csv.field_size_limit(20 * 1024 * 1024)

# Regex Patterns for Gate 2A (Markup)
LM_PAIR_RE = re.compile(r'<[Ll][Mm]>(.*?)</[Ll][Mm]>', re.IGNORECASE)
LM_BRACE_PAIR_RE = re.compile(r'\{[Ll][Mm]\}(.*?)\{/[Ll][Mm]\}', re.IGNORECASE)
LM_STRAY_RE = re.compile(r'</?[Ll][Mm]>|\{/?[Ll][Mm]\}', re.IGNORECASE)
INAUDIBLE_RE = re.compile(r'\[(inaudible|unintelligible|noise|applause|laughter|screaming)\]|\((inaudible|unintelligible)\)', re.IGNORECASE)

# Regex Patterns for Gate 2C (Precision Kenyan PII)
PHONE_RE = re.compile(r'(?:\+?254|0)\s*([17]\d{2})\s*(\d{3})\s*(\d{3})\b')
ID_RE = re.compile(r'\b(?:id|kitambulisho|namba ya kitambulisho|national id|id number|id no)\s*[:#-]?\s*(\d{7,8})\b', re.IGNORECASE)
EMAIL_RE = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')

# Gate 2D (Compiled Sheng + Shujaaz + English Vulgarity Lexicon)
SHENG_SWEARWORDS_BASE = [
    'mbwa', "ng'ombe", 'chizi', 'deeki', 'tarimbo', 'paip', 'donje', 'fyat', 'ikus', 
    'kahaba', 'malaya', 'poko', 'kuro', 'kudinyana', 'kuma', 'kunyonga', 'kusosiana', 
    'kutomba', 'tomba', 'tombana', 'manyake', 'mavi', 'mafi', 'shonde', 'mboro', 
    'mchawi', 'mjulubeng', 'mkundu', 'mrazi', 'msororaji', 'msudi', 'mtiaji', 'mwere', 
    'noi', 'nyandua', 'shetani', 'uwaganis', 'waganis', 'fala', 'shenzi', 'zuzu', 
    'matako', 'dwanzi', 'umbwakni', 'bladifukin', 'kunya', 'dogi', 'firwa', 'shoga', 
    'msenge', 'ghasia', 'kihii', 'kipii', 'kapum', 'ngurue', 'fisi', 'danda', 'mnyonge', 
    'chokora', 'kumbaff'
]

ENGLISH_VULGARITIES = [
    'fuck', 'fucking', 'fucked', 'fucker', 'shit', 'bullshit', 'bitch', 'bastard', 
    'asshole', 'dick', 'pussy', 'cunt', 'whore', 'slut', 'cock', 'motherfucker'
]

SHU_PHRASES = [
    'bonga mavi', 'mbwa wewe', "ng'ombe wewe", 'kuma ya'
]

PUNCT_TABLE = str.maketrans("", "", string.punctuation + "“”‘’…'")

def normalize_text(text: str) -> str:
    if not text:
        return ""
    t = text.lower().translate(PUNCT_TABLE)
    return re.sub(r"\s+", " ", t).strip()

# Build profanity sets
SINGLE_SWEAR_WORDS = set([w.lower().translate(PUNCT_TABLE) for w in SHENG_SWEARWORDS_BASE + ENGLISH_VULGARITIES])
# Context exclusions: words like 'paip' (plumbing pipe) or 'ng'ombe' (cattle herding) must be evaluated with context
CONTEXT_ANIMALS = {"ng'ombe", "ngombe"}

MULTI_SWEAR_REGEX = [re.compile(r'\b' + re.escape(p) + r'\b', re.IGNORECASE) for p in SHU_PHRASES]

def check_profanity(text: str) -> list:
    if not text:
        return []
    found = []
    n_tx = normalize_text(text)
    words = n_tx.split()
    word_set = set(words)
    
    # Check single words
    for w in word_set:
        if w in SINGLE_SWEAR_WORDS:
            # If literal animal term 'ng'ombe', check if insult phrase 'ng'ombe wewe' or 'wewe ni ng'ombe'
            if w in CONTEXT_ANIMALS:
                if re.search(r'\b(wewe|yeye|mtu)\s+(ni\s+)?ng\'?ombe\b', n_tx) or re.search(r'\bng\'?ombe\s+wewe\b', n_tx):
                    found.append(f"INSULT:{w}")
            elif w == 'paip':
                # Avoid flagging literal plumbing pipe
                if not re.search(r'\b(maji|mifereji|chuma|mpira|plumbing|barafu)\b', n_tx):
                    found.append(w)
            else:
                found.append(w)
                
    # Check multi-word phrases
    for regex in MULTI_SWEAR_REGEX:
        m = regex.search(n_tx)
        if m:
            found.append(m.group(0))
            
    return list(set(found))

def sanitize_transcript(raw_text: str) -> dict:
    if not raw_text:
        return {
            "cleaned_transcript": "",
            "had_lm_tags": False,
            "inaudible_tags_cnt": 0,
            "word_cnt": 0,
            "inaudible_ratio": 0.0,
            "hygiene_status": "EMPTY"
        }
    
    had_lm = bool(LM_PAIR_RE.search(raw_text) or LM_BRACE_PAIR_RE.search(raw_text) or LM_STRAY_RE.search(raw_text))
    t = LM_PAIR_RE.sub(r" \1 ", raw_text)
    t = LM_BRACE_PAIR_RE.sub(r" \1 ", t)
    t = LM_STRAY_RE.sub(" ", t)
    
    inaudible_cnt = len(INAUDIBLE_RE.findall(t))
    clean_t = re.sub(r"\s+", " ", t).strip()
    words = clean_t.split()
    word_cnt = len(words)
    inaudible_ratio = round(inaudible_cnt / max(word_cnt, 1), 3)
    
    if inaudible_ratio >= 0.4 and word_cnt > 0:
        hygiene_status = "HIGH_INAUDIBLE_DENSITY"
    elif word_cnt <= 1 and (re.search(r'\[inaudible\]|\{audible\}|\baudio\b', raw_text, re.IGNORECASE)):
        hygiene_status = "TRANSCRIBER_FAILURE"
    elif had_lm:
        hygiene_status = "LM_TAGS_STRIPPED"
    else:
        hygiene_status = "CLEAN"
        
    return {
        "cleaned_transcript": clean_t,
        "had_lm_tags": had_lm,
        "inaudible_tags_cnt": inaudible_cnt,
        "word_cnt": word_cnt,
        "inaudible_ratio": inaudible_ratio,
        "hygiene_status": hygiene_status
    }

def detect_pii(text: str) -> dict:
    if not text:
        return {"has_pii": False, "pii_type": "NONE", "pii_matches": ""}
    found = []
    for m in PHONE_RE.finditer(text):
        found.append(f"PHONE:{m.group(0).strip()}")
    for m in ID_RE.finditer(text):
        found.append(f"NATIONAL_ID:{m.group(1).strip()}")
    for m in EMAIL_RE.finditer(text):
        found.append(f"EMAIL:{m.group(0).strip()}")
    if found:
        return {"has_pii": True, "pii_type": "|".join(found), "pii_matches": "; ".join(found)}
    return {"has_pii": False, "pii_type": "NONE", "pii_matches": ""}

def evaluate_sync(duration_s: float, speech_ratio: float, clean_text: str, asr_text: str) -> dict:
    word_cnt = len(clean_text.split())
    active_speech_s = duration_s * speech_ratio if speech_ratio > 0 else duration_s
    wps = round(word_cnt / max(active_speech_s, 0.1), 2)
    
    sync_status = "NORMAL_SYNC"
    if word_cnt > 0 and active_speech_s > 1.0:
        if wps > 6.5:
            sync_status = "SUSPICIOUS_FAST_OR_HALLUCINATION"
        elif wps < 0.2:
            sync_status = "SUSPICIOUS_SLOW_OR_UNDERTRANSCRIBED"
            
    wer = -1.0
    cer = -1.0
    char_sim = -1.0
    h_norm = normalize_text(clean_text)
    a_norm = normalize_text(asr_text)
    if h_norm and a_norm:
        try:
            wer = round(jiwer.wer(h_norm, a_norm), 3)
            cer = round(jiwer.cer(h_norm, a_norm), 3)
            char_sim = round(fuzz.ratio(h_norm, a_norm) / 100.0, 3)
        except Exception:
            pass
            
    return {
        "active_speech_s": round(active_speech_s, 2),
        "speech_rate_wps": wps,
        "sync_status": sync_status,
        "wer": wer,
        "cer": cer,
        "char_sim": char_sim
    }

def run_sheng_phase2(clean_tsv, review_tsv, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    print("=" * 80)
    print("SHENG PHASE 2: TRANSCRIPT HYGIENE, SYNC, PRIVACY & PROFANITY AUDIT")
    print("=" * 80)
    print(f"Clean Candidates TSV : {clean_tsv}")
    print(f"Manual Review TSV    : {review_tsv}")
    print(f"Output Directory     : {out_dir}")
    print("=" * 80)

    clean_ready_rows = []
    review_qa_rows = []
    quarantine_rows = []

    # 1. Process Clean Candidates (56,886 clips)
    print("\n1. Processing Clean Candidates...", flush=True)
    with open(clean_tsv, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f, delimiter="\t")
        total_clean_candidates = 0
        for r in reader:
            total_clean_candidates += 1
            fn = r["audio_filename"]
            raw_tx = r.get("human_transcript", "")
            raw_asr = r.get("asr_transcript", "")
            raw_q = r.get("question_text", "")
            dur = float(r.get("audio_duration_s") or 0.0)
            ratio = float(r.get("speech_ratio") or 0.0)

            # Gate 2A: Hygiene
            hyg = sanitize_transcript(raw_tx)
            clean_tx = hyg["cleaned_transcript"]

            # Gate 2C: PII
            pii = detect_pii(clean_tx)

            # Gate 2D: Profanity (Dual-channel)
            h_prof = check_profanity(clean_tx)
            a_prof = check_profanity(raw_asr)
            has_prof = bool(h_prof)

            # Gate 2B: Sync
            sync = evaluate_sync(dur, ratio, clean_tx, raw_asr)

            row_out = {
                "audio_filename": fn,
                "dataset_id": r.get("dataset_id", ""),
                "worker_id": r.get("worker_id", ""),
                "category": r.get("category", ""),
                "audio_duration_s": dur,
                "speech_ratio": ratio,
                "question_text": raw_q,
                "original_human_transcript": raw_tx,
                "cleaned_human_transcript": clean_tx,
                "had_lm_tags": hyg["had_lm_tags"],
                "inaudible_tags_cnt": hyg["inaudible_tags_cnt"],
                "hygiene_status": hyg["hygiene_status"],
                "has_pii": pii["has_pii"],
                "pii_type": pii["pii_type"],
                "has_profanity": has_prof,
                "profanity_terms": "|".join(h_prof),
                "asr_profanity_terms": "|".join(a_prof),
                "active_speech_s": sync["active_speech_s"],
                "speech_rate_wps": sync["speech_rate_wps"],
                "sync_status": sync["sync_status"],
                "wer": sync["wer"],
                "cer": sync["cer"],
                "char_sim": sync["char_sim"],
                "gcs_uri": r.get("gcs_uri", "")
            }

            # Decision Logic for Clean Candidate
            if pii["has_pii"] or has_prof or hyg["hygiene_status"] in ["HIGH_INAUDIBLE_DENSITY", "TRANSCRIBER_FAILURE"]:
                reasons = []
                if pii["has_pii"]: reasons.append(f"PII:{pii['pii_type']}")
                if has_prof: reasons.append(f"PROFANITY:{'|'.join(h_prof)}")
                if hyg["hygiene_status"] != "CLEAN": reasons.append(hyg["hygiene_status"])
                row_out["exclusion_reason"] = " | ".join(reasons)
                quarantine_rows.append(row_out)
            elif sync["sync_status"] != "NORMAL_SYNC":
                row_out["review_reason"] = sync["sync_status"]
                review_qa_rows.append(row_out)
            else:
                clean_ready_rows.append(row_out)

            if total_clean_candidates % 15000 == 0:
                print(f"   Audited {total_clean_candidates:,}/56,886 clean candidates...", flush=True)

    # 2. Process Question + Answer Review Queue (6,845 clips)
    print("\n2. Processing Question + Answer Review Queue...", flush=True)
    with open(review_tsv, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f, delimiter="\t")
        total_qa_candidates = 0
        for r in reader:
            total_qa_candidates += 1
            fn = r["audio_filename"]
            raw_tx = r.get("human_transcript", "")
            raw_asr = r.get("asr_transcript", "")
            raw_q = r.get("question_text", "")
            dur = float(r.get("audio_duration_s") or 0.0)
            ratio = float(r.get("speech_ratio") or 0.0)

            hyg = sanitize_transcript(raw_tx)
            clean_tx = hyg["cleaned_transcript"]
            pii = detect_pii(clean_tx)
            h_prof = check_profanity(clean_tx)
            has_prof = bool(h_prof)
            sync = evaluate_sync(dur, ratio, clean_tx, raw_asr)

            row_out = {
                "audio_filename": fn,
                "dataset_id": r.get("dataset_id", ""),
                "worker_id": r.get("worker_id", ""),
                "category": r.get("category", ""),
                "audio_duration_s": dur,
                "speech_ratio": ratio,
                "question_text": raw_q,
                "original_human_transcript": raw_tx,
                "cleaned_human_transcript": clean_tx,
                "had_lm_tags": hyg["had_lm_tags"],
                "inaudible_tags_cnt": hyg["inaudible_tags_cnt"],
                "hygiene_status": hyg["hygiene_status"],
                "has_pii": pii["has_pii"],
                "pii_type": pii["pii_type"],
                "has_profanity": has_prof,
                "profanity_terms": "|".join(h_prof),
                "active_speech_s": sync["active_speech_s"],
                "speech_rate_wps": sync["speech_rate_wps"],
                "sync_status": sync["sync_status"],
                "wer": sync["wer"],
                "cer": sync["cer"],
                "char_sim": sync["char_sim"],
                "gcs_uri": r.get("gcs_uri", "")
            }

            if pii["has_pii"] or has_prof or hyg["hygiene_status"] in ["HIGH_INAUDIBLE_DENSITY", "TRANSCRIBER_FAILURE"]:
                reasons = []
                if pii["has_pii"]: reasons.append(f"PII:{pii['pii_type']}")
                if has_prof: reasons.append(f"PROFANITY:{'|'.join(h_prof)}")
                if hyg["hygiene_status"] != "CLEAN": reasons.append(hyg["hygiene_status"])
                row_out["exclusion_reason"] = " | ".join(reasons)
                quarantine_rows.append(row_out)
            else:
                row_out["review_reason"] = "Question repeated + answer spoken"
                review_qa_rows.append(row_out)

    # 3. Save Deliverables
    clean_out_path = os.path.join(out_dir, "sheng_release_ready_clean.tsv")
    fieldnames_clean = [
        "audio_filename", "dataset_id", "worker_id", "category",
        "audio_duration_s", "speech_ratio", "cleaned_human_transcript",
        "had_lm_tags", "inaudible_tags_cnt", "speech_rate_wps", "wer", "cer", "char_sim",
        "gcs_uri"
    ]
    with open(clean_out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames_clean, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(clean_ready_rows)

    review_out_path = os.path.join(out_dir, "sheng_phase2_manual_review.tsv")
    fieldnames_review = [
        "audio_filename", "dataset_id", "worker_id", "category", "review_reason",
        "audio_duration_s", "speech_ratio", "question_text", "original_human_transcript", "cleaned_human_transcript",
        "has_pii", "pii_type", "speech_rate_wps", "sync_status", "wer", "cer", "char_sim", "gcs_uri"
    ]
    with open(review_out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames_review, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(review_qa_rows)

    quarantine_out_path = os.path.join(out_dir, "sheng_phase2_quarantine.tsv")
    fieldnames_quar = [
        "audio_filename", "dataset_id", "worker_id", "category", "exclusion_reason",
        "audio_duration_s", "speech_ratio", "question_text", "original_human_transcript", "cleaned_human_transcript",
        "has_pii", "pii_type", "has_profanity", "profanity_terms", "speech_rate_wps", "sync_status", "gcs_uri"
    ]
    with open(quarantine_out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames_quar, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(quarantine_rows)

    elapsed = time.time() - t0
    total_processed = total_clean_candidates + total_qa_candidates
    print("\n" + "=" * 80)
    print("SHENG PHASE 2 COMPLETE (Elapsed: {:.1f}s)".format(elapsed))
    print("=" * 80)
    print(f"  Total Clips Audited in Phase 2 : {total_processed:,}")
    print(f"  1. RELEASE_READY_CLEAN          : {len(clean_ready_rows):>7,} ({len(clean_ready_rows)*100.0/total_processed:.2f}%)")
    print(f"  2. MANUAL_REVIEW_QUEUE          : {len(review_qa_rows):>7,} ({len(review_qa_rows)*100.0/total_processed:.2f}%)")
    print(f"  3. PHASE 2 QUARANTINE           : {len(quarantine_rows):>7,} ({len(quarantine_rows)*100.0/total_processed:.2f}%)")
    print("-" * 80)
    print(f"  Balance Check                  : {len(clean_ready_rows) + len(review_qa_rows) + len(quarantine_rows):,} / {total_processed:,}")
    print("=" * 80)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sheng Phase 2 Audit")
    parser.add_argument("--clean", default="sheng_gate1_clean_valid_answers.tsv")
    parser.add_argument("--review", default="sheng_gate1_manual_review_q_plus_a.tsv")
    parser.add_argument("--out_dir", default=".")
    args = parser.parse_args()
    run_sheng_phase2(args.clean, args.review, args.out_dir)
