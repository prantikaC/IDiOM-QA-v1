#!/usr/bin/env bash
# Run the RAG systems for one reader model on one batch, against a vLLM server already serving MODEL.
#   bash run_model.sh Qwen/Qwen3.5-2B batch1 [http://localhost:8000/v1]
#   LIMIT=5 bash run_model.sh ...   -> smoke test on the first 5 questions
#   CONC=8 bash run_model.sh ...    -> fewer concurrent requests per system (default 16)
#   SYSTEMS="naive hybrid search_r1 vrag" bash run_model.sh ...   -> only these systems
#       (default: naive hybrid graph search_r1 vrag = all 8 runs; naive/hybrid/graph run text + vision twins,
#        search_r1 = T4, vrag = V4). graph is skipped while work/graph/graph.pkl does not exist yet.
# Every step resumes from its output file, so re-running only fills in what is missing or errored.
set -u
MODEL=$1; BATCH=${2:-batch1}; URL=${3:-http://localhost:8000/v1}
PY=${PY:-python}
SYSTEMS=${SYSTEMS:-"naive hybrid graph search_r1 vrag"}
LIM=""; [ -n "${LIMIT:-}" ] && LIM="--limit $LIMIT"
[ -n "${CONC:-}" ] && LIM="$LIM --concurrency $CONC"
cd "$(dirname "$0")"
for SYS in $SYSTEMS; do
  case $SYS in
    naive|hybrid|graph)
      if [ "$SYS" = graph ] && [ ! -f work/graph/graph.pkl ]; then
        echo "skipping graph: work/graph/graph.pkl not found (build it, or copy work/graph/ from the other machine)"
        continue
      fi
      for MOD in text vision; do
        $PY s06_answer.py --system $SYS --modality $MOD --model "$MODEL" --batch $BATCH --base-url $URL $LIM
      done ;;
    search_r1|vrag)
      $PY s07_agents.py --system $SYS --model "$MODEL" --batch $BATCH --base-url $URL $LIM ;;
    *) echo "unknown system: $SYS" ;;
  esac
done
