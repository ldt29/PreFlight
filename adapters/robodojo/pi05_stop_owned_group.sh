#!/usr/bin/env bash
# Only call on a child launched with setsid, never on a shared process group.
stop_owned_group() {
 local leader="$1" grace="${2:-15}" pgid own i
 [[ "$leader" =~ ^[1-9][0-9]*$ && "$grace" =~ ^[0-9]+$ ]] || return 2
 pgid=$(ps -o pgid= -p "$leader" 2>/dev/null | tr -d " ")
 [[ -n "$pgid" ]] || { wait "$leader" 2>/dev/null || true; return 0; }
 own=$(ps -o pgid= -p "$$" | tr -d " ")
 [[ "$pgid" = "$leader" && "$pgid" != "$own" ]] || return 2
 kill -TERM -- "-$pgid" 2>/dev/null || true
 for ((i=0; i<grace; i++)); do
  kill -0 -- "-$pgid" 2>/dev/null || break
  sleep 1
 done
 kill -KILL -- "-$pgid" 2>/dev/null || true
 wait "$leader" 2>/dev/null || true
}
