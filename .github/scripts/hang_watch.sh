#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run a command; if it is still running after MINUTES, print the Python and native stacks of it and of every
# process under it (forked pool workers included) with py-spy, then keep waiting. A hung test then shows
# where each process waits, which pytest's faulthandler (parent process only) cannot.
#   .github/scripts/hang_watch.sh MINUTES command [args...]
# Linux only; elsewhere the command runs as is.
set -u
minutes=$1; shift
if [ "$(uname -s)" != "Linux" ] || ! command -v py-spy >/dev/null 2>&1; then
  exec "$@"
fi
"$@" &
main=$!
# the watcher waits with the shell's own read timeout on a private FIFO, so it starts no child process: killing
# it leaves nothing behind that keeps the step's output open, however early the command exits
(
  fifo=$(mktemp -u); mkfifo -m 600 "$fifo"; exec 3<>"$fifo"; rm -f "$fifo"
  read -r -t "$((minutes * 60))" -u 3 _ || true
  if kill -0 "$main" 2>/dev/null; then
    echo "::warning::still running after ${minutes} min: stacks of every process follow"
    sudo -n "$(command -v py-spy)" dump --native --subprocesses --pid "$main" 2>&1 || true
  fi
) &
watcher=$!
wait "$main"
status=$?
kill "$watcher" 2>/dev/null
wait "$watcher" 2>/dev/null
exit "$status"
