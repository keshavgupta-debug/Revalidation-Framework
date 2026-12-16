# Centralized Audio + Transcript Revalidation Pipeline

This folder contains the centralized scripts for the Two-Phase Gated Revalidation Pipeline:

## Pipeline Steps

1. **Gate 1A — Waveform Physics & VAD (`stage1a_waveform_vad_audit.py`)**
   * Streams `.wav` files read-only from GCS and computes `duration_s`, `peak_dbfs`, `rms_dbfs`, `speech_ratio`, and `snr_db_est`.
   * Run: `python stage1a_waveform_vad_audit.py --manifest <manifest.tsv> --out <gate1a_metrics.tsv>`

2. **Gate 1B — Question-vs-Answer Prompt Check (`stage1b_question_answer_audit.py`)**
   * Compares `question_text` against `human_transcript` (and `asr_transcript`) using RapidFuzz (`ratio`, `partial_ratio`, `token_set_ratio`, `new_words_cnt`).
   * Run: `python stage1b_question_answer_audit.py --manifest <manifest.tsv> --gate1a <gate1a_metrics.tsv> --out_dir <output_dir>`

3. **Phase 2 — Hygiene, Sync, PII & Profanity (`stage2_transcript_privacy_sync_profanity_audit.py`)**
   * Strips `<LM>` tags, checks `[inaudible]` density, evaluates `speech_rate_wps` (`0.2–6.5` WPS), detects PII, and screens localized profanity lexicons.
   * Run: `python stage2_transcript_privacy_sync_profanity_audit.py`

4. **Spot-Check & Acoustic Profiling**
   * `generate_8bucket_validation_samples.py` — Stratified random sampling across all 8 deliverable buckets.
   * `sheng_acoustic_dnsmos_profiler.py` — Computes Speech RMS, Noise RMS, SNR, and TorchMetrics DNSMOS (`SIG`, `BAK`, `OVR`).
