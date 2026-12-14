from io import BytesIO
from pathlib import Path
import tarfile
from zipfile import ZipFile

from PIL import Image
import pytest

from datasets.registry import DATASETS, Samples, open_manifest, read_batch
from scripts.prepare_data import check_splits, install

ROOT = Path(__file__).resolve().parents[1] / "datasets"


@pytest.mark.parametrize("dataset", DATASETS)
def test_published_splits(dataset):
    doc = check_splits(ROOT, dataset)
    assert doc["dataset_name"] == dataset
    assert doc["stage"] == "final"
    assert len(doc["stream_sample_ids"]) == len(set(doc["query_sample_ids"]))
    assert set(doc["stream_sample_ids"]) == set(doc["query_sample_ids"])


def test_modified_and_unpublished_split_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unknown split"):
        open_manifest(ROOT, "cifar10", "validation", 1029)
    (tmp_path / "splits").mkdir()
    with ZipFile(tmp_path / "splits" / "cifar10.zip", "w") as archive:
        archive.writestr("final-1028.json", b"{}")
    with pytest.raises(ValueError, match="published manifest"):
        open_manifest(tmp_path, "cifar10", "final", 1028)


def test_unlabelled_view_has_no_targets(tmp_path):
    folder = tmp_path / "food101"
    folder.mkdir()
    Image.new("RGB", (7, 6)).save(folder / "img.jpg")
    doc = {"dataset_name": "food101", "samples": {"key": ("img.jpg", 8), "other": ("x.jpg", 1)}}
    query = Samples(tmp_path, doc, ["key"], lambda img: img.size, False)
    assert query.records == {"key": ("img.jpg", None)}
    assert query[0] == (7, 6)


def test_cifar_rejects_unknown_batch_before_unpickling(tmp_path):
    name = "cifar-100-python/train"
    (tmp_path / name).parent.mkdir()
    (tmp_path / name).write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Unexpected CIFAR"):
        read_batch(tmp_path, name)


def test_extract_only_pinned_regular_files(tmp_path):
    archive = tmp_path / "test.tar.gz"
    base = tmp_path / "data"
    with tarfile.open(archive, "w:gz") as tar:
        for name in ("../outside", "images/file.jpg"):
            info = tarfile.TarInfo(name)
            info.size = 1
            tar.addfile(info, BytesIO(b"x"))
    install(archive, base, {"images/file.jpg"})
    assert (base / "images/file.jpg").read_bytes() == b"x"
    assert not (tmp_path / "outside").exists()
    with pytest.raises(FileExistsError):
        install(archive, base, {"images/file.jpg"})


def test_extract_rejects_link(tmp_path):
    archive = tmp_path / "test.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        info = tarfile.TarInfo("train/file")
        info.type = tarfile.SYMTYPE
        info.linkname = "../../outside"
        tar.addfile(info)
    with pytest.raises(ValueError, match="Invalid archive"):
        install(archive, tmp_path / "data", {"train/file"})


def test_cifar_mirror_continues_verified_transfer(tmp_path, monkeypatch):
    from hashlib import sha256
    from types import SimpleNamespace
    from scripts import prepare_data

    name = "cifar-10-python.tar.gz"
    part = tmp_path / (name + ".part")
    attempts = []

    def download(cmd, **kwargs):
        attempts.append(cmd[-1])
        assert "--continue-at" in cmd and str(part) in cmd
        if len(attempts) == 1:
            part.write_bytes(b"part")
            return SimpleNamespace(returncode=28)
        assert part.read_bytes() == b"part"
        with part.open("ab") as out:
            out.write(b"two")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(prepare_data.subprocess, "run", download)
    url = prepare_data.ARCHIVES["cifar10"][0]
    path = prepare_data.fetch(url, sha256(b"parttwo").hexdigest(), tmp_path)
    assert len(attempts) == 2 and path.read_bytes() == b"parttwo"
    with pytest.raises(ValueError, match="checksum"):
        prepare_data.fetch(url, sha256(b"unexpected").hexdigest(), tmp_path)
    assert len(attempts) == 2
