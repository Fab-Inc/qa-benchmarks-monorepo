from pathlib import Path

import pytest
from fab_benchmark_publisher import publisher


class FakeGenerationBlob:
    """A blob with a generation, recording downloads and uploads."""

    def __init__(self, name: str) -> None:
        self.name, self.generation, self.crc32c = name, 7, "abc="
        self.calls: list[tuple] = []

    def reload(self) -> None:
        self.calls.append(("reload",))

    def download_to_filename(self, path, **kwargs) -> None:
        self.calls.append(("download", path, kwargs))
        Path(path).write_text("data", encoding="utf-8")

    def upload_from_filename(self, path, **kwargs) -> None:
        self.calls.append(("upload", path, kwargs))


class FakeGenerationClient:
    """Stands in for storage.Client and its anonymous variant."""

    anonymous = False

    def __init__(self) -> None:
        self.blobs: dict[str, FakeGenerationBlob] = {}

    @classmethod
    def create_anonymous_client(cls):
        client = cls()
        client.anonymous = True
        return client

    def bucket(self, _name):
        return self

    def blob(self, name):
        return self.blobs.setdefault(name, FakeGenerationBlob(name))

    def list_blobs(self, _bucket, prefix):
        return [FakeGenerationBlob(f"{prefix}b"), FakeGenerationBlob(f"{prefix}a")]


@pytest.fixture
def gcs(monkeypatch):
    """Replace storage.Client with FakeGenerationClient; returns the clients made."""
    import google.cloud.storage

    made = []

    class Client(FakeGenerationClient):
        def __init__(self) -> None:
            super().__init__()
            made.append(self)

    monkeypatch.setattr(google.cloud.storage, "Client", Client)
    return made


def test_generation_helpers_build_a_client_when_none_is_given(gcs, tmp_path) -> None:
    """list, download and upload with generations make their own client by default."""
    objects = publisher.list_gcs_objects(bucket_name="b", prefix="run/")
    assert [o.name for o in objects] == ["run/a", "run/b"]

    target = tmp_path / "nested" / "file.txt"
    generation = publisher.download_file_with_generation(
        bucket_name="b", file_name="f", write_path=target
    )
    assert generation == 7 and target.read_text(encoding="utf-8") == "data"

    generation = publisher.upload_file_with_generation(
        source_path=target, bucket_name="b", file_name="f", if_generation_match=7
    )
    assert generation == 7
    assert gcs[-1].blobs["f"].calls[-1] == (
        "upload",
        str(target),
        {"if_generation_match": 7},
    )


@pytest.mark.parametrize("require_auth", [True, False])
def test_download_file_uses_an_anonymous_client_when_asked(
    gcs, tmp_path, monkeypatch, require_auth
) -> None:
    """download_file reads BUCKET_NAME by default, and needs no credentials for a
    public bucket."""
    monkeypatch.setenv("BUCKET_NAME", "env-bucket")
    target = tmp_path / "file.txt"
    publisher.download_file(file_name="f", write_path=target, require_auth=require_auth)
    assert target.read_text(encoding="utf-8") == "data"
    assert gcs[-1].anonymous is not require_auth
