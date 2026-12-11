#!/usr/bin/env bash
# run-pi-sandbox.sh HOST_WORKTREE PI_ARGS...
# Qwen must be a dedicated HTTP server on this host's loopback interface.
set -euo pipefail

if [[ "$(uname -s)" != Linux ]]; then
  echo "The Pi sandbox requires Linux and Apptainer" >&2
  exit 2
fi
workspace="$(realpath -- "$1")"
shift
image="$(realpath -- "${RPOD_PI_IMAGE:?Set RPOD_PI_IMAGE to the trusted SIF}")"
port="${RPOD_PI_ENDPOINT_PORT:?Set RPOD_PI_ENDPOINT_PORT to the host loopback port for Qwen}"
[[ "$port" =~ ^[1-9][0-9]{0,4}$ ]] && ((port <= 65535)) || exit 2
[[ -d "$workspace" && "$workspace" != / && -f "$image" && "$image" == *.sif ]] || exit 2
[[ "$workspace" != *:* && "$workspace" != *,* && "$workspace" != *$'\n'* ]] || exit 2
apptainer="$(command -v apptainer)"
socat="$(command -v socat)"

scratch="$(mktemp -d /tmp/rpod-pi.XXXXXXXX)"
relay=""
cleanup() {
  if [[ -n "$relay" ]]; then kill "$relay" 2>/dev/null || true; wait "$relay" 2>/dev/null || true; fi
  rm -f -- "$scratch/qwen.sock" "$scratch/models.json" "$scratch/empty-git" "$scratch/server-output-budget.js"
  rmdir -- "$scratch"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Python serializes provider/model strings instead of interpolating them as JSON.
output_tokens="${RPOD_PI_OUTPUT_TOKENS:-4096}"
python3 - "${RPOD_PI_PROVIDER:?}" "${RPOD_PI_MODEL:-${MODEL:?Set MODEL}}" \
  "${RPOD_PI_CONTEXT_TOKENS:?Set the same context limit as the serving process}" \
  "$output_tokens" > "$scratch/models.json" <<'PY'
import json, sys
provider, model, context, output = sys.argv[1:]
context = int(context)
if context <= 0 or (output != "auto" and not 0 < int(output) < context):
    raise ValueError("Pi output allowance must be smaller than the server context")
model_config = {"id": model, "contextWindow": context}
if output != "auto":
    model_config["maxTokens"] = int(output)
print(json.dumps({"providers": {provider: {
    "baseUrl": "http://127.0.0.1:18080/v1", "api": "openai-completions",
    "apiKey": "EMPTY", "models": [model_config],
}}}))
PY

# In auto mode, let the server determine the output budget from remaining context.
if [[ "$output_tokens" == auto ]]; then
  cat > "$scratch/server-output-budget.js" <<'JS'
export default function (pi) {
  pi.on("before_provider_request", ({ payload }) => {
    const request = { ...payload };
    delete request.max_tokens;
    delete request.max_completion_tokens;
    return request;
  });
}
JS
  set -- --extension /rpod-input/server-output-budget.js "$@"
fi

mode=rw
if [[ "${RPOD_PI_READONLY:-0}" == 1 ]]; then mode=ro; fi
mounts=(--bind "$workspace:/workspace:$mode" --bind "$scratch:/rpod-input:ro")
if [[ -e "$workspace/.git" || -L "$workspace/.git" ]]; then
  [[ -f "$workspace/.git" && ! -L "$workspace/.git" ]] || exit 2
  : > "$scratch/empty-git"
  mounts+=(--bind "$scratch/empty-git:/workspace/.git:ro")
fi

# The Unix socket is the sole bridge between network namespaces.
"$socat" -T 120 "UNIX-LISTEN:$scratch/qwen.sock,fork,max-children=8" "TCP:127.0.0.1:$port" &
relay=$!
for ((i=0; i<50; i++)); do
  [[ ! -S "$scratch/qwen.sock" ]] || break
  kill -0 "$relay"
  sleep 0.1
done
[[ -S "$scratch/qwen.sock" ]] || exit 2

# Scrub Apptainer environment overrides and default host binds.
cd /
env -i PATH=/usr/bin:/bin HOME="$HOME" "$apptainer" exec \
  --userns --containall --cleanenv --no-eval --no-privs --net --network none \
  --no-mount home,cwd,hostfs,bind-paths "${mounts[@]}" --pwd /workspace "$image" \
  /bin/bash -euc '
    test "$PWD" = /workspace
    ! command -v git || exit 2
    python -c "import socket; assert {name for _,name in socket.if_nameindex()} == {\"lo\"}"
    export HOME="$(mktemp -d /tmp/rpod-home.XXXXXXXX)"
    export PI_CODING_AGENT_DIR="$HOME/agent" PI_OFFLINE=1
    mkdir "$PI_CODING_AGENT_DIR"
    cp /rpod-input/models.json "$PI_CODING_AGENT_DIR/"
    socat TCP-LISTEN:18080,bind=127.0.0.1,reuseaddr,fork UNIX-CONNECT:/rpod-input/qwen.sock &
    # Confirm the listener is up before the CLI issues its first request.
    python -c "import socket,time
for _ in range(50):
    try:
        socket.create_connection((\"127.0.0.1\",18080),0.1).close()
        break
    except OSError:
        time.sleep(0.1)
else:
    raise SystemExit(\"Qwen relay failed to listen\")"
    exec pi "$@"
  ' rpod-pi "$@"
