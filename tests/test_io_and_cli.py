import hashlib
import json
import sys
import zipfile

import numpy as np
import pytest
import tifffile
import torch
from synthetic import write_sequence

import build_ctc_bundle
import download_weights
from cellroi import inference, pipeline, weights
from cellroi.unet import UNet
from cellroi.validate import validate


def test_frames_are_ordered_numerically_and_gaps_are_rejected(tmp_path):
    for i in (2, 0, 1):
        tifffile.imwrite(tmp_path / f"t{i:03d}.tif", np.zeros((4, 4), np.uint16))
    assert [f[0] for f in pipeline.list_frames(tmp_path)] == [0, 1, 2]
    (tmp_path / "t001.tif").unlink()
    with pytest.raises(ValueError):
        pipeline.list_frames(tmp_path)


def test_export_format_and_validator(tmp_path):
    source = write_sequence(tmp_path / "in", n=2, shape=(160, 160))
    mask = np.zeros((160, 160), np.int32)
    mask[60:100, 60:100] = 1
    out = tmp_path / "out"
    pipeline.export(out, {0: mask, 1: mask}, {1: (0, 1, 0)}, 3)
    assert sorted(p.name for p in out.iterdir()) == ["mask000.tif", "mask001.tif", "res_track.txt"]
    assert tifffile.imread(out / "mask000.tif").dtype == np.uint16
    assert (out / "res_track.txt").read_text() == "1 0 1 0\n"
    assert validate(source, out)["ok"]
    (out / "res_track.txt").write_text("1 0 0 0\n")  # lineage no longer matches the masks
    assert not validate(source, out)["ok"]


def test_cli_arguments_and_errors(tmp_path, capsys):
    args = inference.build_parser().parse_args(["--input", "a", "--output", "b"])
    assert args.weights == "weights" and args.device is None
    with pytest.raises(SystemExit):
        inference.build_parser().parse_args(["--input", "a"])
    assert inference.main(["--input", str(tmp_path / "none"), "--output", str(tmp_path / "o")]) == 2
    source = write_sequence(tmp_path / "in", n=1)
    assert inference.main(["--input", str(source), "--output", str(tmp_path / "o"),
                           "--weights", str(tmp_path / "w")]) == 3
    assert "missing weight file" in capsys.readouterr().err


def random_weights(directory):
    directory.mkdir()
    for seed, name in enumerate(weights.KEYS.values()):
        torch.manual_seed(seed)
        torch.save(UNet(1, 24, 4, {"fg": 1}).state_dict(), directory / name)
    return directory


def test_end_to_end_on_cpu_with_random_weights(tmp_path, monkeypatch):
    """Plumbing test only: random weights say nothing about segmentation quality."""
    monkeypatch.chdir(tmp_path)  # relative paths
    write_sequence(tmp_path / "in", n=2)
    random_weights(tmp_path / "weights")
    assert inference.main(["--input", "in", "--output", "out1", "--device", "cpu"]) == 0
    assert inference.main(["--input", "in", "--output", "out2", "--device", "cpu"]) == 0
    result = validate("in", "out1")
    assert result["ok"], result["errors"]
    for path in (tmp_path / "out1").iterdir():
        assert path.read_bytes() == (tmp_path / "out2" / path.name).read_bytes()


def test_weight_archive_verification(tmp_path):
    payload = {name: name.encode() for name in weights.KEYS.values()}
    digests = {n: hashlib.sha256(d).hexdigest() for n, d in payload.items()}
    archive = tmp_path / "w.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for name, data in payload.items():
            z.writestr(name, data)
        z.writestr("../evil.txt", "x")
    good = hashlib.sha256(archive.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        download_weights.install_from_zip(archive, tmp_path / "a", "0" * 64, digests)
    with pytest.raises(ValueError):
        download_weights.install_from_zip(archive, tmp_path / "b", good, dict(digests, **{"u24_full.pt": "0" * 64}))
    assert not (tmp_path / "b").exists()
    download_weights.install_from_zip(archive, tmp_path / "c", good, digests)
    assert sorted(p.name for p in (tmp_path / "c").iterdir()) == sorted(payload)
    assert not (tmp_path / "evil.txt").exists()


def test_ctc_bundle_layout(tmp_path):
    out = build_ctc_bundle.build(tmp_path / "SW")
    for name in ("inference.py", "Fluo-C2DL-MSC-01.bat", "Fluo-C2DL-MSC-02.sh", "cellroi/pipeline.py",
                 "config/release.json", "requirements.txt"):
        assert (out / name).is_file(), name


def test_training_modules_import_without_data():
    import common
    import gold_guided

    model = common.make_model()
    assert sum(p.numel() for p in model.parameters()) == 4367641
    assert common.init_hash(model) == common.init_hash(common.make_model())  # seeded initialisation is repeatable
    if sys.platform == "win32":  # the released training ran on Windows; Linux builds draw other initial values
        assert common.init_hash(model) == common.INIT_HASH
    assert (common.STEPS, common.BS, common.P, gold_guided.N_GUIDED) == (6000, 8, 320, 2)
    assert json.loads((inference.PACKAGE_DIR.parents[1] / "configs" / "training.json").read_text())["common"]["steps"] == 6000
