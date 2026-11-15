"""The clean final MEVA test set must stay clean: no clip and no day shared with any split that has been used."""

import yaml

from homeguard.config import CONFIG_DIR


def test_final_set_shares_nothing_with_the_used_splits():
    used = yaml.safe_load((CONFIG_DIR / "eval" / "meva_splits.yaml").read_text())
    final = yaml.safe_load((CONFIG_DIR / "eval" / "meva_final_split.yaml").read_text())["final"]
    used_stems = {c["stem"] for clips in used.values() for c in clips}
    used_days = {s[:10] for s in used_stems}
    assert "final" not in used, "the final set lives in its own file so that no script reaches it by a split name"
    assert len(final) >= 50 and len({c["stem"] for c in final}) == len(final)
    assert not {c["stem"] for c in final} & used_stems
    assert not {c["stem"][:10] for c in final} & used_days
    assert {c["stem"][:10] for c in final} <= {"2018-03-05", "2018-03-14"}


def test_final_set_only_uses_cameras_that_already_have_zones():
    zoned = set(yaml.safe_load((CONFIG_DIR / "eval" / "meva_zones.yaml").read_text())["cameras"])
    final = yaml.safe_load((CONFIG_DIR / "eval" / "meva_final_split.yaml").read_text())["final"]
    assert {c["stem"].split(".")[-1] for c in final} <= zoned
