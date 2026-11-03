#!/bin/bash
# torch.distributed.run --no-python target: per-rank Kit cache / home (two Kit instances sharing one cache stall on
# its lock files), then exec the command.
R=${LOCAL_RANK:-0}
export TMPDIR=/tmp/isaaclab_cache/rank$R HOME=/root/rank$R
mkdir -p "$TMPDIR" "$HOME"
[ -f /root/.netrc ] && [ ! -f "$HOME/.netrc" ] && cp /root/.netrc "$HOME/.netrc" && chmod 600 "$HOME/.netrc"
exec "$@"
