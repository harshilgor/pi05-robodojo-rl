"""Which Google Cloud VM to use. Copy vm.example.json to vm.local.json and fill it in; git ignores the local file."""
import json
from pathlib import Path


def vm_args():
    local = Path(__file__).with_name('vm.local.json')
    v = json.loads((local if local.exists() else local.with_name('vm.example.json')).read_text(encoding='utf-8'))
    return [v['name'], '--project', v['project'], '--zone', v['zone'], '--quiet']
