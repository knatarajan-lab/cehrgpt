#!/usr/bin/env bash
# Moves feature_processor{suffix}.pickle into logistic{suffix}/feature_processor.pickle.
# Usage: move_feature_processors.sh <results folder> [--apply]   (lists only without --apply)
[ -d "$1" ] || { echo "Usage: $0 <results folder> [--apply]"; exit 1; }
root=$1; apply=$2
find "$root" -name 'feature_processor*.pickle' -not -path '*/logistic*/*' | while read -r f; do
  suffix=$(basename "$f" .pickle); suffix=${suffix#feature_processor}
  target="$(dirname "$f")/logistic$suffix/feature_processor.pickle"
  if [ ! -d "$(dirname "$target")" ]; then echo "SKIP no probe folder: $f"
  elif [ -e "$target" ]; then echo "SKIP target exists: $f"
  elif [ "$apply" = "--apply" ]; then mv -n "$f" "$target" && echo "moved: $f"
  else echo "would move: $f -> $target"; fi
done
