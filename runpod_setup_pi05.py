#!/usr/bin/env python3
"""Run RoboDojo / XPolicyLab / pi0.5 setup steps on the RunPod via SSH."""

from __future__ import annotations

import sys
import time

import paramiko

# Prefer TCP (supports PTY / SCP). Proxy user is for Host runpod.
HOST = "195.26.233.95"
PORT = 44618
USER = "root"
KEY = r"C:\Users\harsh\.ssh\runpod_ed25519"


def connect() -> tuple[paramiko.SSHClient, paramiko.Channel]:
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(
        HOST,
        port=PORT,
        username=USER,
        pkey=paramiko.Ed25519Key.from_private_key_file(KEY),
        timeout=30,
        allow_agent=False,
        look_for_keys=False,
    )
    chan = client.invoke_shell(term="xterm", width=180, height=50)
    time.sleep(2)
    while chan.recv_ready():
        chan.recv(65535)
    return client, chan


def run(chan: paramiko.Channel, cmd: str, idle_limit: int = 30, label: str = "") -> str:
    if label:
        print(f"\n=== {label} ===", flush=True)
    print(f"$ {cmd[:200]}{'...' if len(cmd) > 200 else ''}", flush=True)
    chan.send(cmd + "\n")
    data = b""
    idle = 0
    while idle < idle_limit:
        if chan.recv_ready():
            chunk = chan.recv(65535)
            data += chunk
            idle = 0
            sys.stdout.write(chunk.decode("utf-8", "replace"))
            sys.stdout.flush()
            time.sleep(0.15)
        else:
            idle += 1
            time.sleep(1)
    return data.decode("utf-8", "replace")


def main() -> int:
    step = sys.argv[1] if len(sys.argv) > 1 else "gpu"
    client, chan = connect()
    try:
        if step == "gpu":
            run(
                chan,
                r"""bash -lc '
set -x
grep -E "nvidia|uvm" /proc/devices || true
NV=$(awk "/nvidia-frontend|^[0-9]+ nvidia$/{print \$1; exit}" /proc/devices)
echo NV_MAJOR=$NV
if [ -n "$NV" ]; then
  mknod -m 666 /dev/nvidiactl c $NV 255 2>/dev/null || true
  for i in 0 1 2 3 4 5 6 7; do mknod -m 666 /dev/nvidia$i c $NV $i 2>/dev/null || true; done
fi
UVM=$(awk "/nvidia-uvm$/{print \$1; exit}" /proc/devices)
echo UVM_MAJOR=$UVM
if [ -n "$UVM" ]; then
  mknod -m 666 /dev/nvidia-uvm c $UVM 0 2>/dev/null || true
  mknod -m 666 /dev/nvidia-uvm-tools c $UVM 1 2>/dev/null || true
fi
ls -la /dev/nvidia* 2>&1 || true
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq nvidia-utils-595 || apt-get install -y -qq nvidia-utils-550 || apt-get install -y -qq nvidia-utils || true
which nvidia-smi || true
nvidia-smi -L 2>&1 | head -20 || true
nvidia-smi 2>&1 | head -40 || true
'""",
                idle_limit=180,
                label="fix GPU / install nvidia-smi",
            )
        elif step == "conda":
            run(
                chan,
                r"""bash -lc '
set -e
if ! command -v conda >/dev/null 2>&1; then
  echo "Installing Miniconda..."
  cd /tmp
  curl -fsSL https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -o miniconda.sh
  bash miniconda.sh -b -p /workspace/miniconda3
fi
# Prefer workspace conda so it persists
if [ -x /workspace/miniconda3/bin/conda ]; then
  echo "export PATH=/workspace/miniconda3/bin:\$PATH" > /etc/profile.d/conda_workspace.sh
  export PATH=/workspace/miniconda3/bin:$PATH
fi
conda --version
which conda
'""",
                idle_limit=300,
                label="install conda on /workspace",
            )
        elif step == "install_robodojo":
            run(
                chan,
                r"""bash -lc '
set -e
export PATH=/root/miniconda3/bin:$PATH
source /root/miniconda3/etc/profile.d/conda.sh || true
cd /root/RoboDojo
nvidia-smi -L | head -5 || true
# Global network volumes block git chmod / editable installs — work from /root/RoboDojo
bash scripts/install.sh --from isaacsim
'""",
                idle_limit=7200,
                label="RoboDojo install.sh --from isaacsim",
            )
        elif step == "assets":
            run(
                chan,
                r"""bash -lc '
set -e
export PATH=/root/miniconda3/bin:$PATH
export HF_TOKEN=$(cat /root/.cache/huggingface/token)
source /root/miniconda3/etc/profile.d/conda.sh
conda activate RoboDojo
mkdir -p /root/hf_dl/assets
huggingface-cli download RoboDojo-Benchmark/RoboDojo \
  --repo-type dataset --include "Assets/**" \
  --local-dir /root/hf_dl/assets --max-workers 1
ln -sfn /root/hf_dl/assets/Assets /root/RoboDojo/Assets
cd /root/RoboDojo
bash scripts/robodojo.sh doctor
'""",
                idle_limit=7200,
                label="download assets + doctor",
            )
        elif step == "pi05":
            run(
                chan,
                r"""bash -lc '
set -e
export PATH="$HOME/.local/bin:/usr/bin:$PATH"
cd /root/RoboDojo/XPolicyLab/policy/Pi_05
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv --version
bash install.sh
source openpi/.venv/bin/activate
python -c "from openpi.training import config; print(\"OpenPI import OK\")"
'""",
                idle_limit=7200,
                label="Pi_05 / OpenPI install",
            )
        elif step == "ckpt":
            run(
                chan,
                r"""bash -lc '
set -e
export PATH=/root/miniconda3/bin:$HOME/.local/bin:$PATH
export HF_TOKEN=$(cat /root/.cache/huggingface/token)
source /root/miniconda3/etc/profile.d/conda.sh
conda activate RoboDojo
mkdir -p /root/hf_dl/ckpt
huggingface-cli download RoboDojo-Benchmark/RoboDojo \
  --repo-type dataset \
  --include "ckpt/RoboDojo/Pi_05/RoboDojo-sim-arx_x5-joint-0/59999/**" \
  --local-dir /root/hf_dl/ckpt --max-workers 2
ln -sfn /root/hf_dl/ckpt /root/RoboDojo/checkpoints_download
test -d /root/RoboDojo/checkpoints_download/ckpt/RoboDojo/Pi_05/RoboDojo-sim-arx_x5-joint-0/59999/params && echo Weights found
test -f /root/RoboDojo/checkpoints_download/ckpt/RoboDojo/Pi_05/RoboDojo-sim-arx_x5-joint-0/59999/assets/arx_x5_sim/norm_stats.json && echo Norm stats found
'""",
                idle_limit=7200,
                label="download pi0.5 checkpoint",
            )
        elif step == "eval_dry":
            run(
                chan,
                r"""bash -lc '
set -e
export PATH=/root/miniconda3/bin:$HOME/.local/bin:$PATH
source /root/miniconda3/etc/profile.d/conda.sh
conda activate RoboDojo
cd /root/RoboDojo
export PI05_CKPT="$(pwd)/checkpoints_download/ckpt/RoboDojo/Pi_05/RoboDojo-sim-arx_x5-joint-0/59999"
test -d "$PI05_CKPT/params" && echo Weights found
test -f "$PI05_CKPT/assets/arx_x5_sim/norm_stats.json" && echo Norm stats found
bash scripts/robodojo.sh eval \
  --policy-dir XPolicyLab/policy/Pi_05 \
  --task stack_bowls \
  --ckpt "$PI05_CKPT" \
  --policy-env uv \
  --eval-env RoboDojo \
  --env-cfg arx_x5 \
  --action-type joint \
  --eval-num 1 \
  --seed 0 \
  --dry-run
'""",
                idle_limit=600,
                label="dry-run stack_bowls eval",
            )
        elif step == "eval":
            run(
                chan,
                r"""bash -lc '
set -e
export PATH=/root/miniconda3/bin:$HOME/.local/bin:$PATH
source /root/miniconda3/etc/profile.d/conda.sh
conda activate RoboDojo
cd /root/RoboDojo
export PI05_CKPT="$(pwd)/checkpoints_download/ckpt/RoboDojo/Pi_05/RoboDojo-sim-arx_x5-joint-0/59999"
bash scripts/robodojo.sh eval \
  --policy-dir XPolicyLab/policy/Pi_05 \
  --task stack_bowls \
  --ckpt "$PI05_CKPT" \
  --policy-env uv \
  --eval-env RoboDojo \
  --env-cfg arx_x5 \
  --action-type joint \
  --eval-num 1 \
  --seed 0
'""",
                idle_limit=7200,
                label="run stack_bowls eval",
            )
        else:
            print(f"Unknown step: {step}")
            return 2
    finally:
        try:
            chan.send("exit\n")
            time.sleep(1)
        except Exception:
            pass
        client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
