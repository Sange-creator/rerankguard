#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
fetch() {
  local url=$1 target=$2
  if [[ -s "$target" ]]; then return; fi
  mkdir -p "$(dirname "$target")"
  curl --fail --location --silent --show-error --retry 2 --max-time 600 --output "$target.part" "$url"
  mv "$target.part" "$target"
}
for dataset in scifact nfcorpus fiqa; do
  fetch "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/$dataset.zip" "data/$dataset/source.zip"
done
fetch_model() {
  local model=$1 revision=$2 directory="cache/models/${1##*/}/$2" file
  for file in config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt; do
    fetch "https://huggingface.co/$model/resolve/$revision/$file" "$directory/$file"
  done
}
fetch_model BAAI/bge-small-en-v1.5 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a
fetch_model cross-encoder/ms-marco-MiniLM-L6-v2 233902d25c440f23af6f7d6e94d2946bac0bee0a
printf '%s\n' 'Archives and weights are checked by the preparation and scoring commands.'
