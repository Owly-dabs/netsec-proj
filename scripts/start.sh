#!/usr/bin/env bash
# Run the detector and the 3D simulation together.
# Press r to restart both, q or Ctrl-C to quit.
set -u
cd "$(dirname "$0")/.."

# Job control puts each background job in its own process group,
# so one kill takes down npm, node and anything they spawn.
set -m

pids=()

start() {
  .venv/bin/python -m swatad.serve </dev/null &
  pids=($!)
  until curl -sf http://127.0.0.1:8000/health >/dev/null; do
    if ! kill -0 "${pids[0]}" 2>/dev/null; then
      echo "== detector exited during startup; press r to retry, q to quit =="
      return 1
    fi
    sleep 1
  done
  (cd simulation && DETECTOR_URL=http://127.0.0.1:8000 exec npm start) </dev/null &
  pids+=($!)
  echo "== running: press r to restart, q to quit =="
}

stop() {
  local p
  for p in "${pids[@]+"${pids[@]}"}"; do
    kill -TERM -- "-$p" 2>/dev/null
  done
  wait 2>/dev/null
  pids=()
}

trap 'stop; exit 0' INT TERM
trap stop EXIT

start

if [ ! -t 0 ]; then
  # No terminal to read keys from: just run until the servers exit.
  wait
  exit
fi

while IFS= read -rsn1 key; do
  # If the terminal goes away, read can keep returning empty instead of
  # failing: stop rather than spin.
  if [ -z "$key" ]; then
    [ -t 0 ] && kill -0 "$PPID" 2>/dev/null || break
    sleep 0.1
    continue
  fi
  case "$key" in
    r|R) echo "== restarting =="; stop; start ;;
    q|Q) break ;;
  esac
done
