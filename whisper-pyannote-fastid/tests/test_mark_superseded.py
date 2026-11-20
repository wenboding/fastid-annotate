"""CPU tests for scripts/mark_superseded.py (status + provenance only, idempotent, exact suffix match)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import mark_superseded as ms  # noqa: E402


def _folder(root: Path, name: str, status="done", meta=True):
    p = root / name
    (p / "sdr").mkdir(parents=True)
    (p / "scores.json").write_text('{"pooled": {"cer": 1.0}}', encoding="utf-8")
    (p / "log.txt").write_text("", encoding="utf-8")
    if meta:
        (p / "meta.json").write_text(json.dumps({"status": status, "x": 1}), encoding="utf-8")
    return p


def test_mark_superseded(tmp_path):
    root = tmp_path / "exps"
    a = _folder(root, "20261003-2241_p10_ours-wordassign_alimeeting-eval_no-regist_clips")
    b = _folder(root, "20261003-2322_p10_diarizen-v2_alimeeting-eval_clips_diar", status=None)
    c = _folder(root, "20261003-2352_p10_diarizen-large-para_aishell4-test_no-regist_clips", status="failed")
    v2 = _folder(root, "20261005-0100_p10_ours-wordassign_alimeeting-eval_no-regist_clips2")
    whole = _folder(root, "20261001-0233_p10_ours-wordassign_alimeeting-eval_no-regist")
    d3 = _folder(root, "20261003-2338_p10_ours-wordassign_alimeeting-test_over-regist-n1-farfield_clips")
    old = _folder(root, "20261003-2339_p10_ours-wordassign_alimeeting-test_over-regist-n5-farfield_clips", status="superseded")
    nometa = _folder(root, "20261003-2340_p10_ours-wordassign_alimeeting-test_over-regist-n10-farfield_clips", meta=False)
    scores_before = (a / "scores.json").read_bytes()
    dry = ms.mark(root, ["_clips", "_clips_diar"], "superseded_by_clips_v2", "v2", dry_run=True)
    assert [r["folder"] for r in dry["marked"]] == sorted(p.name for p in (a, b, c, d3))
    assert json.loads((a / "meta.json").read_text(encoding="utf-8"))["status"] == "done"  # dry run changes nothing
    assert not (root / "_superseded_by_clips_v2.json").exists()
    assert ms.main(["--suffix", "_clips", "--suffix", "_clips_diar", "--status", "superseded_by_clips_v2", "--by", "v2",
                    "--note", "n", "--experiments-root", str(root)]) == 0
    for p, prev in ((a, "done"), (b, None), (c, "failed"), (d3, "done")):
        meta = json.loads((p / "meta.json").read_text(encoding="utf-8"))
        assert meta["status"] == "superseded_by_clips_v2" and meta["x"] == 1
        assert meta["superseded"]["previous_status"] == prev and meta["superseded"]["by"] == "v2"
        assert "superseded_by_clips_v2" in (p / "log.txt").read_text(encoding="utf-8")
    assert (a / "scores.json").read_bytes() == scores_before
    for p, st in ((v2, "done"), (whole, "done"), (old, "superseded")):
        assert json.loads((p / "meta.json").read_text(encoding="utf-8"))["status"] == st
    assert not (nometa / "meta.json").exists()
    runs = json.loads((root / "_superseded_by_clips_v2.json").read_text(encoding="utf-8"))
    assert len(runs) == 1 and len(runs[0]["marked"]) == 4 and runs[0]["no_meta"] == [nometa.name]
    again = ms.mark(root, ["_clips", "_clips_diar"], "superseded_by_clips_v2", "v2")  # idempotent
    assert again["marked"] == [] and len(again["already"]) == 5
    import pytest

    with pytest.raises(SystemExit):  # a status that run_grid.py would not skip is refused
        ms.main(["--suffix", "_clips", "--status", "done", "--by", "x", "--experiments-root", str(root)])
