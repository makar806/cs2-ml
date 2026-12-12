from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from mvp_hotkeys import load_hotkeys, resolve_hotkeys, save_hotkeys


def test_persisted_hotkey_choices_are_loaded_and_resolved(tmp_path):
    path=tmp_path/'work/panel-hotkeys.json'
    chosen={'arm':'Mouse 4','fire':'K','spray':'F12'}
    save_hotkeys(path,chosen)
    assert load_hotkeys(path,True)==chosen
    assert resolve_hotkeys(chosen,True)[1]=={'arm':(5,),'fire':(ord('K'),),'spray':(0x7B,)}


@pytest.mark.parametrize('given',[{'arm':'F6'}, {'fire':'F8'}, {'arm':'Mouse 4'}])
def test_hotkeys_cannot_duplicate_a_binding_or_overwrite_a_fixed_key(given):
    with pytest.raises(ValueError):
        resolve_hotkeys(given,True)
