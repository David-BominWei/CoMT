#!/bin/bash
# Stop eval policy servers. With args <base_port> <n>, only the servers on ports base_port..base_port+n-1
# (so parallel eval queues on different GPUs do not kill each other); without args, all of them.
# The [v] bracket keeps the pattern from matching this script's own command line. Nothing to stop is not an error
# (the launchers run under set -e and call this before serving).
if [ -n "$1" ]; then
  ports=$(seq -s'|' $1 $(($1 + ${2:-4} - 1)))
  pkill -f "[v]llm serve .*--port ($ports) .*--served-model-name policy"
else
  pkill -f "[v]llm serve .*--served-model-name policy"
fi
exit 0
