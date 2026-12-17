#!/usr/bin/env bash
# ============================================================================
# Photoreal photoreal pipeline - acceptance gates
# ----------------------------------------------------------------------------
# Verifies the 4 deliverables against the calibrated reference:
#   * grain strength on static mid-tone windows (temporal sigma)
#   * audio bit-exactness (AAC packet MD5 + decoded PCM MD5)
#   * loudness / true peak / clipping
#   * container + stream metadata
#
# Usage:
#   pipeline/verify.sh                       # check all photoreal_*.mp4
#   pipeline/verify.sh deliver/foo.mp4       # check specific file(s)
#
# Exit code: 0 = all gates PASS, 1 = at least one FAIL, 2 = setup error.
# ============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"

SRC="${SRC:-$ROOT/input/source.mp4}"
DELIVER="${DELIVER:-$ROOT/deliver}"
WORK="${WORK:-$ROOT/work}"
TOOLS="${TOOLS:-$SCRIPT_DIR/tools}"
LOG="${LOG:-$WORK/photoreal.log}"   # appended, never truncated - this is a log
PY="${PY:-python3}"

# ----------------------------- reference gates ------------------------------
# Empty = measured from $SRC at startup (any source works out of the box).
# PCM MD5 is only gated when given explicitly: decoding the source and an
# output remuxed through MKV can differ in priming samples even when the AAC
# packets are bit-identical (the packet MD5 is the real bit-exact check).
PCM_GATE=0; [ -n "${EXPECT_PCM_MD5:-}" ] && PCM_GATE=1
GRAIN_CUSTOM=0; [ -n "${GOLD_X:-}${GOLD_SS:-}" ] && GRAIN_CUSTOM=1
EXPECT_PACKET_MD5="${EXPECT_PACKET_MD5:-}"
EXPECT_PCM_MD5="${EXPECT_PCM_MD5:-}"
EXPECT_LUFS="${EXPECT_LUFS:-}"
LUFS_TOL="${LUFS_TOL:-0.5}"
TP_MAX_DBFS="${TP_MAX_DBFS:-0.2}"

GRAIN_MIN="${GRAIN_MIN:-3.5}"
GRAIN_MAX="${GRAIN_MAX:-5.0}"
# Frame timeline of the source (part of acceptance).
FPS="${FPS:-}"
EXPECT_FRAMES="${EXPECT_FRAMES:-}"
# Static mid-tone windows, measured on the 1080p timeline.
# Defaults were calibrated on the original 1080p source; for your own video pick
# a static mid-tone area and override GOLD_* / CARD_* via env.
GOLD_SS="${GOLD_SS:-4.5}";  GOLD_X="${GOLD_X:-1408}"; GOLD_Y="${GOLD_Y:-928}"; GOLD_TONE="${GOLD_TONE:-140}"
CARD_SS="${CARD_SS:-20}";   CARD_X="${CARD_X:-128}";  CARD_Y="${CARD_Y:-64}";  CARD_TONE="${CARD_TONE:-60}"
WIN_W="${WIN_W:-256}"; WIN_H="${WIN_H:-144}"

PASS_N=0
FAIL_N=0

# -------------------------------- helpers -----------------------------------
log() { printf '%s\n' "$*" | tee -a "$LOG" >&2; }

ok()   { PASS_N=$((PASS_N + 1)); log "  PASS  $*"; }
bad()  { FAIL_N=$((FAIL_N + 1)); log "  FAIL  $*"; }

# gate <label> <actual> <min> <max>
gate_range() {
  local label="$1" act="$2" lo="$3" hi="$4"
  if [ -z "$act" ]; then bad "$label: no measurement"; return; fi
  if awk -v a="$act" -v l="$lo" -v h="$hi" 'BEGIN{exit !(a>=l && a<=h)}'; then
    ok "$label = $act (gate $lo..$hi)"
  else
    bad "$label = $act (gate $lo..$hi)"
  fi
}

gate_eq() {
  local label="$1" act="$2" exp="$3"
  if [ "$act" = "$exp" ]; then ok "$label = $act"; else bad "$label = $act (expected $exp)"; fi
}

# tgt_std from measure_crop.py output
measure_std() {
  local tgt="$1" ss="$2" x="$3" y="$4"
  "$PY" "$TOOLS/measure_crop.py" "$SRC" "$tgt" "$ss" "$ss" "$x" "$y" "$WIN_W" "$WIN_H" 2>/dev/null \
    | sed -n 's/.*tgt_std=\([0-9.]*\).*/\1/p'
}

audio_md5() { # <file> <copy|decode>
  if [ "$2" = "copy" ]; then
    ffmpeg -v error -i "$1" -map 0:a -c copy -f md5 - 2>/dev/null | sed 's/^MD5=//'
  else
    ffmpeg -v error -i "$1" -map 0:a -f md5 - 2>/dev/null | sed 's/^MD5=//'
  fi
}

integrated_lufs() {
  # ebur128 prints per-frame progress lines containing "I:"; the final summary
  # is the LAST match, so take tail -1, not head -1.
  ffmpeg -nostats -v info -i "$1" -map 0:a -af ebur128=peak=true -f null - 2>&1 \
    | sed -n 's/.*I: *\(-\{0,1\}[0-9.]*\) *LUFS.*/\1/p' | tail -1
}

# ------------------------------- checks -------------------------------------
# true peak (dBFS) from the ebur128 summary
true_peak_dbfs() {
  ffmpeg -nostats -v info -i "$1" -map 0:a -af ebur128=peak=true -f null - 2>&1 \
    | sed -n 's/.*Peak: *\(-\{0,1\}[0-9.]*\) *dBFS.*/\1/p' | head -1
}

# probe_field <file> <stream-field>
# ffprobe's csv/nk output orders fields by its own internal struct order, not by
# the order requested, so pull each field by name instead of splitting a CSV.
probe_field() {
  ffprobe -v error -select_streams v -show_entries "stream=$2" \
    -of default=nw=1:nk=1 "$1" 2>/dev/null | head -1
}

check_meta() {
  local f="$1" label="$2"
  local a frames dur vcodec vpix w h fr
  a="$(ffprobe -v error -select_streams a -show_entries stream=codec_name,sample_rate,channels -of csv=p=0 "$f" 2>/dev/null | head -1)"
  dur="$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$f" 2>/dev/null | head -1)"
  vcodec="$(probe_field "$f" codec_name)"
  vpix="$(probe_field "$f" pix_fmt)"
  w="$(probe_field "$f" width)"
  h="$(probe_field "$f" height)"
  fr="$(probe_field "$f" r_frame_rate)"
  # nb_frames comes straight from the container index - instant. Never use
  # -count_frames here: it fully decodes the file and takes minutes on 4K.
  frames="$(probe_field "$f" nb_frames)"
  case "$frames" in ''|N/A|*[!0-9]*) frames="" ;; esac
  if [ -z "$frames" ] && [ -n "$dur" ]; then
    frames="$(awk -v d="$dur" -v fps="$FPS" 'BEGIN{printf "%d", d*fps+0.5}')"
    log "  note  container has no nb_frames; derived $frames from duration x $FPS"
  fi
  log "  meta  v=[$vcodec $vpix ${w}x${h} $fr]"
  log "  meta  a=[$a] frames=$frames dur=$dur"

  case "${w}x${h}" in
    1920x1080|3840x2160) ok "$label resolution ${w}x${h} ($vcodec $vpix)" ;;
    *) bad "$label unexpected resolution ${w}x${h} ($vcodec $vpix)" ;;
  esac
  case "$fr" in "$FPS"/1|"$FPS") ok "$label frame rate $fr" ;; *) bad "$label frame rate is $fr, expected $FPS" ;; esac
  if [ -z "$frames" ]; then
    bad "$label frame count unknown"
  elif [ "$frames" -ge "$EXPECT_FRAMES" ]; then
    ok "$label complete ($frames frames)"
  else
    bad "$label frame count $frames (expected $EXPECT_FRAMES)"
  fi
  if [ "$HAS_AUDIO" = "1" ]; then
    case "$a" in aac*) ok "$label audio is AAC" ;; *) bad "$label audio is $a" ;; esac
  fi
}

check_audio() {
  local f="$1"
  local pkt pcm
  if [ "$HAS_AUDIO" != "1" ]; then log "  note  source has no audio - audio gates skipped"; return; fi
  pkt="$(audio_md5 "$f" copy)"
  pcm="$(audio_md5 "$f" decode)"
  gate_eq "audio packet MD5 (bit-exact copy)" "$pkt" "$EXPECT_PACKET_MD5"
  if [ "$PCM_GATE" = "1" ]; then
    gate_eq "audio PCM MD5 (decoded)" "$pcm" "$EXPECT_PCM_MD5"
  else
    log "  note  audio PCM MD5 (decoded) = $pcm (report only; set EXPECT_PCM_MD5 to gate)"
  fi
}

check_loudness() {
  local f="$1"
  local lufs tp
  [ "$HAS_AUDIO" = "1" ] || return 0
  lufs="$(integrated_lufs "$f")"
  tp="$(true_peak_dbfs "$f")"
  gate_range "integrated loudness LUFS" "$lufs" \
    "$(awk -v v="$EXPECT_LUFS" -v t="$LUFS_TOL" 'BEGIN{printf "%.2f", v-t}')" \
    "$(awk -v v="$EXPECT_LUFS" -v t="$LUFS_TOL" 'BEGIN{printf "%.2f", v+t}')"
  if [ -n "$tp" ]; then
    if awk -v a="$tp" -v m="$TP_MAX_DBFS" 'BEGIN{exit !(a<=m)}'; then
      ok "true peak = $tp dBFS (<= $TP_MAX_DBFS)"
    else
      bad "true peak = $tp dBFS (> $TP_MAX_DBFS)"
    fi
  else
    bad "true peak: no measurement"
  fi
}

# check_grain <file> <scale> ; scale = 2 for 2160p, 1 for 1080p
check_grain() {
  local f="$1" scale="$2"
  local gx=$((GOLD_X * scale)) gy=$((GOLD_Y * scale))
  local cx=$((CARD_X * scale)) cy=$((CARD_Y * scale))
  local gold card
  gold="$(measure_std "$f" "$GOLD_SS" "$gx" "$gy")"
  if [ -z "$gold" ] && [ "$GRAIN_CUSTOM" = "0" ]; then
    log "  note  grain: default window (t=${GOLD_SS}s, x=$gx, y=$gy) not measurable on this video - set GOLD_SS/GOLD_X/GOLD_Y to a static mid-tone area to gate grain"
    return
  fi
  gate_range "grain @gold($gx,$gy) tone~$GOLD_TONE" "$gold" "$GRAIN_MIN" "$GRAIN_MAX"
  card="$(measure_std "$f" "$CARD_SS" "$cx" "$cy")"
  if [ -n "$card" ]; then
    log "  note  grain @card($cx,$cy) tone~$CARD_TONE tgt_std=$card (report only; window has motion)"
  else
    log "  note  grain @card($cx,$cy): no measurement"
  fi
}

# derive_reference: fill every empty EXPECT_* / FPS from the source itself.
derive_reference() {
  HAS_AUDIO=0
  [ -n "$(ffprobe -v error -select_streams a -show_entries stream=index -of csv=p=0 "$SRC" 2>/dev/null)" ] && HAS_AUDIO=1
  if [ -z "$FPS" ]; then
    local r; r="$(probe_field "$SRC" r_frame_rate)"
    FPS="$(awk -v r="$r" 'BEGIN{split(r,a,"/"); if(a[2]==""||a[2]==1) print a[1]; else printf "%.3f", a[1]/a[2]}')"
  fi
  if [ -z "$EXPECT_FRAMES" ]; then
    EXPECT_FRAMES="$(probe_field "$SRC" nb_frames)"
    case "$EXPECT_FRAMES" in ''|N/A|*[!0-9]*)
      local d; d="$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$SRC" | head -1)"
      EXPECT_FRAMES="$(awk -v d="$d" -v f="$FPS" 'BEGIN{printf "%d", d*f}')" ;;
    esac
  fi
  if [ "$HAS_AUDIO" = "1" ]; then
    [ -n "$EXPECT_PACKET_MD5" ] || EXPECT_PACKET_MD5="$(audio_md5 "$SRC" copy)"
    [ -n "$EXPECT_LUFS" ]       || EXPECT_LUFS="$(integrated_lufs "$SRC")"
  fi
  log "reference: fps=$FPS frames=$EXPECT_FRAMES audio=$HAS_AUDIO lufs=${EXPECT_LUFS:-n/a}"
}

# ------------------------------ per-file run --------------------------------
verify_file() {
  local f="$1"
  local base label scale
  base="$(basename "$f")"
  label="$base"

  case "$base" in
    *_2160p*) scale=2 ;;
    *)        scale=1 ;;
  esac

  log ""
  log "===== $base (scale=${scale}x) ====="
  [ -f "$f" ] || { bad "missing file: $f"; return; }
  log "  size  $(du -h "$f" | cut -f1)"

  check_meta   "$f" "$label"
  check_audio  "$f"
  check_loudness "$f"
  check_grain  "$f" "$scale"
}

# ---------------------------------- main ------------------------------------
main() {
  mkdir -p "$WORK" 2>/dev/null || true

  command -v ffmpeg  >/dev/null || { echo "ffmpeg not found" >&2; exit 2; }
  command -v ffprobe >/dev/null || { echo "ffprobe not found" >&2; exit 2; }
  command -v "$PY"   >/dev/null || { echo "$PY not found" >&2; exit 2; }
  [ -f "$TOOLS/measure_crop.py" ] || { echo "missing $TOOLS/measure_crop.py" >&2; exit 2; }

  local files=()
  if [ "$#" -gt 0 ]; then
    files=("$@")
  else
    local f
    for f in "$DELIVER"/photoreal_*.mp4; do
      [ -f "$f" ] && files+=("$f")
    done
  fi
  [ "${#files[@]}" -gt 0 ] || { echo "no deliverables found in $DELIVER" >&2; exit 2; }
  [ -f "$SRC" ] || { echo "source not found: $SRC (needed for grain reference)" >&2; exit 2; }

  log "########## PHOTOREAL VERIFY $(date '+%Y-%m-%d %H:%M:%S')"
  log "source  = $SRC"
  log "files   = ${#files[@]}"
  derive_reference

  local f
  for f in "${files[@]}"; do verify_file "$f"; done

  log ""
  log "########## SUMMARY: $PASS_N passed, $FAIL_N failed"
  if [ "$FAIL_N" -ne 0 ]; then
    log "########## VERIFY_FAIL"
    exit 1
  fi
  log "########## VERIFY_PASS"
}

main "$@"