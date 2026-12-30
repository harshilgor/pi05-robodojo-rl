"""Copy files from the VM in small checked pieces, so one stalled connection cannot lose the whole copy. Keeps this PC awake meanwhile.
Usage: python vm_copy.py REMOTE LOCAL [REMOTE LOCAL ...]   Finished pieces are kept, so running it again continues."""
import base64, ctypes, hashlib, subprocess, sys, time
from pathlib import Path
from vm_config import vm_args
PIECE = 6*1024*1024


def ssh(command, seconds):
    cmd = ['gcloud.cmd', 'compute', 'ssh', *vm_args(), '--command', command]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
    try:
        return p.communicate(timeout=seconds)[0]
    except subprocess.TimeoutExpired:
        subprocess.run(['taskkill', '/T', '/F', '/PID', str(p.pid)], capture_output=True)       # only the process started above
        return b''


def copy(remote, local, run=ssh):
    local = Path(local)
    info = b''
    for _ in range(4):
        info = run(f'stat -c %s {remote}; sha256sum {remote}', 40).split()
        if len(info) >= 2:
            break
    if len(info) < 2:
        raise RuntimeError(f'Cannot read {remote}')
    size, digest = int(info[0]), info[1].decode()
    pieces = local.with_name(local.name+'.pieces')
    pieces.mkdir(parents=True, exist_ok=True)
    for n in range((size+PIECE-1)//PIECE):
        want, part = min(PIECE, size-n*PIECE), pieces/f'{digest[:12]}_{n}'
        for attempt in range(5):
            if part.exists() and part.stat().st_size == want:
                break
            text = run(f'dd if={remote} bs={PIECE} skip={n} count=1 2>/dev/null | base64 -w0', 60)
            try:
                data = base64.b64decode(text, validate=False)
            except ValueError:
                data = b''
            if len(data) == want:
                part.write_bytes(data)
        else:
            raise RuntimeError(f'Piece {n} of {remote} failed')
    data = b''.join((pieces/f'{digest[:12]}_{n}').read_bytes() for n in range((size+PIECE-1)//PIECE))
    if hashlib.sha256(data).hexdigest() != digest:
        raise RuntimeError(f'{remote} changed or was damaged')
    local.write_bytes(data)
    print('COPIED', remote, size, flush=True)


if __name__ == '__main__':
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    begin = time.time()
    for a, b in zip(sys.argv[1::2], sys.argv[2::2]):
        copy(a, b)
    print(round(time.time()-begin), 's')
