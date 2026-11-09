#!/usr/bin/env bash
# Downloads the raw datasets named in the proposal into data/raw/.
# Re-runnable: curl -C - resumes partial files.
#   usage: [RAW_DIR=/path] download_raw_data.sh
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW="${RAW_DIR:-$ROOT/data/raw}"   # override with RAW_DIR=/data/raw on the workstation
SEC_UA="CS230 research acalata@stanford.edu"   # SEC requires a contact User-Agent
HF="https://huggingface.co"
mkdir -p "$RAW"/{fnspid,finbert,edgar,fred}

fetch() {  # fetch <url> <dest> [extra curl args...]
  local url="$1" dest="$2"; shift 2
  echo "[$(date +%T)] start  $dest"
  if curl -fL --retry 10 --retry-delay 5 -C - -sS -o "$dest" "$@" "$url"; then
    echo "[$(date +%T)] done   $dest ($(du -h "$dest" | cut -f1))"
  else
    echo "[$(date +%T)] FAILED $dest"
  fi
}

# FRED: market-wide indicators (volatility, rates, policy uncertainty, credit spread)
for s in VIXCLS DGS3MO DGS2 DGS10 T10Y2Y DFF USEPUINDXD BAMLH0A0HYM2; do
  fetch "https://fred.stlouisfed.org/graph/fredgraph.csv?id=$s" "$RAW/fred/$s.csv"
done

# FinBERT (ProsusAI/finbert, Araci 2019)
for f in config.json vocab.txt tokenizer_config.json special_tokens_map.json model.safetensors; do
  fetch "$HF/ProsusAI/finbert/resolve/main/$f" "$RAW/finbert/$f"
done

# SEC EDGAR bulk: XBRL company facts + filing metadata
fetch "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip" "$RAW/edgar/companyfacts.zip" -A "$SEC_UA"
fetch "https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip" "$RAW/edgar/submissions.zip" -A "$SEC_UA"

# FNSPID: prices + news
fetch "$HF/datasets/Zihan1004/FNSPID/resolve/main/Stock_price/full_history.zip" "$RAW/fnspid/full_history.zip"
fetch "$HF/datasets/Zihan1004/FNSPID/resolve/main/Stock_news/All_external.csv" "$RAW/fnspid/All_external.csv"
fetch "$HF/datasets/Zihan1004/FNSPID/resolve/main/Stock_news/nasdaq_exteral_data.csv" "$RAW/fnspid/nasdaq_exteral_data.csv"

echo "[$(date +%T)] ALL DONE"
