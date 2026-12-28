#!/usr/bin/env bash
# Скачивает вручную размеченную часть Sen1Floods11. Нужен gsutil (Google Cloud SDK).
set -euo pipefail
ROOT="${1:-data/sen1floods11}"
BUCKET="gs://sen1floods11/v1.1"
mkdir -p "$ROOT"/{S1Hand,S2Hand,LabelHand,splits}
for d in S1Hand S2Hand LabelHand; do
  gsutil -m rsync -r "$BUCKET/data/flood_events/HandLabeled/$d" "$ROOT/$d"
done
gsutil -m rsync -r "$BUCKET/splits/flood_handlabeled" "$ROOT/splits"
echo "Готово: $ROOT"
