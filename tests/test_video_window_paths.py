"""Window-cache file names keep every dot of the clip name (a first version let dotted names overwrite each other)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))


def test_dotted_names_stay_distinct(tmp_path):
    import pytest
    pytest.importorskip("transformers")
    from video_finetune import _paths

    a = _paths(tmp_path / "Subject.10__Fall backwards")
    b = _paths(tmp_path / "Subject.11__Fall forward")
    c = _paths(tmp_path / "2018-03-07.10-55-00.11-00-00.bus.G331.r13")
    assert len({*a, *b, *c}) == 6
    assert a[0].name == "Subject.10__Fall backwards.t.npy"
