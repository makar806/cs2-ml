"""Named Windows virtual keys for the three configurable panel controls."""
import json
from string import ascii_uppercase, digits


DEFAULT_HOTKEYS = {'arm': 'F8', 'fire': 'F9', 'spray': 'Mouse 4 / Mouse 5'}
KEYS = {'Mouse 4': 5, 'Mouse 5': 6,
        **{f'F{i}': 0x6F+i for i in range(1,25) if i not in (6,7)},
        **{k: ord(k) for k in ascii_uppercase+digits},
        'Space': 0x20, 'Page Up': 0x21, 'Page Down': 0x22,
        'End': 0x23, 'Home': 0x24, 'Insert': 0x2D, 'Delete': 0x2E,
        **{f'Num {i}': 0x60+i for i in range(10)}}


def resolve_hotkeys(bindings, spray_enabled):
    names = dict(DEFAULT_HOTKEYS)
    names.update(bindings or {})
    used = set()
    codes = {}
    for action in ('arm','fire','spray'):
        if action == 'spray' and not spray_enabled:
            continue
        name = names[action]
        if action == 'spray' and name == DEFAULT_HOTKEYS['spray']:
            sequence = (5,6)
        elif name in KEYS:
            sequence = (KEYS[name],)
        else:
            raise ValueError(f'Недопустимая клавиша: {name}')
        if used.intersection(sequence):
            raise ValueError(f'Назначь разные клавиши: {name} уже занята')
        used.update(sequence)
        codes[action] = sequence
    return names, codes


def load_hotkeys(path, spray_enabled):
    try:
        bindings = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(bindings, dict) or not all(isinstance(v,str) for v in bindings.values()):
            return dict(DEFAULT_HOTKEYS)
        return resolve_hotkeys({k:v for k,v in bindings.items() if k in DEFAULT_HOTKEYS}, spray_enabled)[0]
    except (OSError, ValueError):
        return dict(DEFAULT_HOTKEYS)


def save_hotkeys(path, names):
    path.parent.mkdir(parents=True,exist_ok=True)
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(names,indent=2)+'\n',encoding='utf-8')
    pending.replace(path)
