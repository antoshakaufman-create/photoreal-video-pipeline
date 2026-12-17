#!/usr/bin/env bash
# ============================================================================
# Photoreal photoreal pipeline - master render
# ----------------------------------------------------------------------------
# Renders 4 deliverables (1080p/4K x H.264/HEVC-10bit) from a single source,
# applying: deband x2, manual chromatic aberration, contrast-adaptive sharpen,
# vignette, then a calibrated luma-film-grain layer per resolution.
#
# One base pass (no grain) is rendered once into work/photoreal_base.mkv and
# reused for every resolution - this saves ~3x filtering time.
#
# Usage:
#   pipeline/render.sh                    # render everything (base reused)
#   FORCE_BASE=1 pipeline/render.sh       # re-render base too
#   ONLY=1080h264 pipeline/render.sh      # single deliverable
#   ONLY=base pipeline/render.sh          # base pass only
#
# Env knobs (all optional):
#   SRC ROOT DELIVER WORK FILTERS LOG
#   FORCE_BASE=0|1  SKIP_BASE=0|1  ONLY=base,1080h264,1080hev,4kh264,4khev
#   BASE_CRF=10 BASE_PRESET=fast
#   CRF_H264=18 PRESET_H264=medium TUNE_H264=grain
#   CRF_HEVC=15 PRESET_HEVC=medium X265_EXTRA=psy-rd=0.6:psy-rdoq=1.2:deblock=-2:sao=0
# ============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"

SRC="${SRC:-$ROOT/input/source.mp4}"
DELIVER="${DELIVER:-$ROOT/deliver}"
WORK="${WORK:-$ROOT/work}"
FILTERS="${FILTERS:-$SCRIPT_DIR/filters}"
LOG="${LOG:-$WORK/photoreal.log}"

BASE_MKV="$WORK/photoreal_base.mkv"
FORCE_BASE="${FORCE_BASE:-0}"
SKIP_BASE="${SKIP_BASE:-0}"
ONLY="${ONLY:-}"
DRY_RUN="${DRY_RUN:-0}"

BASE_CRF="${BASE_CRF:-10}"
BASE_PRESET="${BASE_PRESET:-fast}"
CRF_H264="${CRF_H264:-18}"
PRESET_H264="${PRESET_H264:-medium}"
TUNE_H264="${TUNE_H264:-grain}"
CRF_HEVC="${CRF_HEVC:-15}"
PRESET_HEVC="${PRESET_HEVC:-medium}"
X265_EXTRA="${X265_EXTRA:-psy-rd=0.6:psy-rdoq=1.2:deblock=-2:sao=0}"

PKG="${PKG:-photoreal}"
MIN_FFMPEG_MAJOR=8
FAILED=0

# ------------------------------- helpers ------------------------------------
log()  { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" | tee -a "$LOG" >&2; }

die()  { log "FATAL: $*"; exit 2; }

# want <phase> -> true when ONLY is empty or contains the phase
want() {
  [ -z "$ONLY" ] && return 0
  case ",$ONLY," in *",$1,"*) return 0 ;; esac
  return 1
}

# any_grain_wanted -> at least one deliverable phase is selected
any_grain_wanted() {
  want 1080h264 || want 1080hev || want 4kh264 || want 4khev
}

# base_is_needed -> the base pass must run.
# The base is a PREREQUISITE of every grain phase, not a peer of them: asking for
# ONLY=1080h264 on a clean work dir must still build the base first, otherwise
# each ffmpeg call dies on a missing input.
base_is_needed() {
  want base && return 0
  any_grain_wanted || return 1
  [ "$SKIP_BASE" = "1" ] && return 1
  [ -f "$BASE_MKV" ] && return 1
  return 0
}

# step <label> <cmd...> : run, log DONE/FAIL, never abort the whole run
step() {
  local label="$1"; shift
  log "--- $label"
  if [ "$DRY_RUN" = "1" ]; then
    log "DRY_RUN: $*"
    return 0
  fi
  if "$@"; then
    log "$label: DONE"
  else
    log "$label: FAIL (exit $?)"
    FAILED=1
  fi
}

# ------------------------------ preflight -----------------------------------
preflight() {
  command -v ffmpeg  >/dev/null || die "ffmpeg not found in PATH"
  command -v ffprobe >/dev/null || die "ffprobe not found in PATH"

  local ver major
  ver="$(ffmpeg -version 2>/dev/null | head -1)"
  major="$(printf '%s' "$ver" | sed -n 's/.*version \([0-9][0-9]*\).*/\1/p')"
  log "ffmpeg: $ver"
  if [ -n "$major" ] && [ "$major" -lt "$MIN_FFMPEG_MAJOR" ]; then
    log "WARNING: ffmpeg major < $MIN_FFMPEG_MAJOR."
    log "         mergeplanes syntax differs on older builds."
    log "         This pipeline uses: mergeplanes=mapping=0x001020"
    log "         On ffmpeg < 6 use:  mergeplanes=0x001020:format=..."
  fi

  [ -f "$SRC" ] || die "source not found: $SRC"

  # Fail fast on a contradictory configuration instead of letting every grain
  # phase die on a missing input file.
  if any_grain_wanted && [ ! -f "$BASE_MKV" ] && [ "$SKIP_BASE" = "1" ]; then
    die "grain phases need $BASE_MKV, but it does not exist and SKIP_BASE=1. Unset SKIP_BASE, or build it first with ONLY=base."
  fi

  for f in base.txt grain_1080p.txt grain_4k.txt; do
    [ -f "$FILTERS/$f" ] || die "filter missing: $FILTERS/$f"
  done

  # Catch the classic bug: unescaped commas inside lut/lut2 break the graph.
  local g
  for g in grain_1080p.txt grain_4k.txt; do
    local n
    n="$(grep -o '\\,' "$FILTERS/$g" | wc -l | tr -d ' ')"
    if [ "$n" -lt 5 ]; then
      die "$FILTERS/$g has $n escaped commas, expected >= 5.
       Commas inside lut/lut2 MUST be written as \\, (single backslash)."
    fi
  done

  mkdir -p "$WORK" "$DELIVER" || die "cannot create work/deliver dirs"
  log "ROOT    = $ROOT"
  log "SRC     = $SRC"
  log "WORK    = $WORK"
  log "DELIVER = $DELIVER"
  log "FILTERS = $FILTERS"
  log "LOG     = $LOG"
  [ -n "$ONLY" ] && log "ONLY    = $ONLY"
}

# ------------------------------ phase 1: base -------------------------------
# deband x2 -> manual CA -> cas -> vignette, no grain. yuv444p10le intermediate.
phase_base() {
  if [ "$SKIP_BASE" = "1" ]; then
    log "--- base: SKIPPED (SKIP_BASE=1)"
    return 0
  fi
  if [ -f "$BASE_MKV" ] && [ "$FORCE_BASE" != "1" ]; then
    log "--- base: reused $BASE_MKV ($(du -h "$BASE_MKV" | cut -f1))"
    log "    (set FORCE_BASE=1 to re-render)"
    return 0
  fi
  step "base" ffmpeg -y -v error -i "$SRC" \
    -filter_complex_script "$FILTERS/base.txt" \
    -map "[base]" -map "0:a?" -c:a copy \
    -c:v libx265 -preset "$BASE_PRESET" -crf "$BASE_CRF" \
    -pix_fmt yuv444p10le \
    "$BASE_MKV"
}

# --------------------------- phases 2-3: deliverables -----------------------
# 1080p H.264 (8-bit, maximally compatible)
grain_1080_h264() {
  step "1080p_h264" ffmpeg -y -v error -i "$BASE_MKV" \
    -filter_complex_script "$FILTERS/grain_1080p.txt" \
    -map "[grain]" -map "0:a?" -c:a copy \
    -c:v libx264 -preset "$PRESET_H264" -crf "$CRF_H264" -tune "$TUNE_H264" \
    -pix_fmt yuv420p \
    "$DELIVER/${PKG}_1080p24_h264_aac.mp4"
}

# 1080p HEVC 10-bit (grading-friendly)
grain_1080_hevc() {
  step "1080p_10bit" ffmpeg -y -v error -i "$BASE_MKV" \
    -filter_complex_script "$FILTERS/grain_1080p.txt" \
    -map "[grain]" -map "0:a?" -c:a copy \
    -c:v libx265 -preset "$PRESET_HEVC" -crf "$CRF_HEVC" \
    -x265-params "$X265_EXTRA" \
    -pix_fmt yuv420p10le \
    "$DELIVER/${PKG}_1080p24_10bit.mp4"
}

# 4K H.264 (lanczos upscale + cas, then grain)
grain_4k_h264() {
  step "4K_h264" ffmpeg -y -v error -i "$BASE_MKV" \
    -filter_complex_script "$FILTERS/grain_4k.txt" \
    -map "[grain]" -map "0:a?" -c:a copy \
    -c:v libx264 -preset "$PRESET_H264" -crf "$CRF_H264" -tune "$TUNE_H264" \
    -pix_fmt yuv420p \
    "$DELIVER/${PKG}_2160p24_h264_aac.mp4"
}

# 4K HEVC 10-bit
grain_4k_hevc() {
  step "4K_10bit" ffmpeg -y -v error -i "$BASE_MKV" \
    -filter_complex_script "$FILTERS/grain_4k.txt" \
    -map "[grain]" -map "0:a?" -c:a copy \
    -c:v libx265 -preset "$PRESET_HEVC" -crf "$CRF_HEVC" \
    -x265-params "$X265_EXTRA" \
    -pix_fmt yuv420p10le \
    "$DELIVER/${PKG}_2160p24_10bit.mp4"
}

# ------------------------------ phase 4: report -----------------------------
phase_report() {
  log "--- report"
  local f
  for f in "$DELIVER"/${PKG}_*.mp4; do
    [ -f "$f" ] || continue
    local v a sz
    sz="$(du -h "$f" | cut -f1)"
    v="$(ffprobe -v error -select_streams v -show_entries stream=codec_name,pix_fmt,width,height -of csv=p=0 "$f" 2>/dev/null | head -1)"
    a="$(ffprobe -v error -select_streams a -show_entries stream=codec_name -of csv=p=0 "$f" 2>/dev/null | head -1)"
    log "    $(basename "$f"): ${sz}B  v=[$v]  a=[$a]"
  done
}

# ---------------------------------- main ------------------------------------
main() {
  [ "$DRY_RUN" = "1" ] || : > "$LOG" 2>/dev/null || true
  preflight

  base_is_needed && phase_base
  want 1080h264  && grain_1080_h264
  want 1080hev   && grain_1080_hevc
  want 4kh264    && grain_4k_h264
  want 4khev     && grain_4k_hevc
  phase_report

  if [ "$FAILED" -ne 0 ]; then
    log "=== RENDER_FINISHED_WITH_FAILURES ==="
    exit 1
  fi
  log "=== RENDER_DONE ==="
}

main "$@"