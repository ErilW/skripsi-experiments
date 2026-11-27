#!/bin/bash
# Wrapper: ensures forwarder is up and env is correct for Modal CLI
FW=/home/hatch/workspace/sr-app/forwarder.log
# Save original upstream proxy before overriding
if [ -z "$MODAL_UPSTREAM_PROXY" ]; then
  export MODAL_UPSTREAM_PROXY="${https_proxy:-$HTTPS_PROXY}"
fi
if ! ss -tln 2>/dev/null | grep -q "127.0.0.1:3128"; then
  # kill old forwarder if any
  OLDPID=$(ss -tlnp 2>/dev/null | grep "127.0.0.1:443" | grep -o "pid=[0-9]*" | head -1 | cut -d= -f2)
  [ -n "$OLDPID" ] && kill $OLDPID 2>/dev/null
  sleep 1
  nohup /home/hatch/workspace/sr-app/.venv/bin/python /home/hatch/workspace/sr-app/modal_forwarder.py > $FW 2>&1 &
  sleep 3
fi
export MODAL_DISABLE_API_PROXY=1
# Route all other HTTPS (e.g. R2 uploads) through local forwarder -> IPv6 upstream
export HTTPS_PROXY="http://127.0.0.1:3128"
export https_proxy="http://127.0.0.1:3128"
export HTTP_PROXY="http://127.0.0.1:3128"
export http_proxy="http://127.0.0.1:3128"
unset no_proxy NO_PROXY
exec /home/hatch/workspace/sr-app/.venv/bin/modal "$@"
