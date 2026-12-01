"""Download or verify the 16-frame TuSimple RMLDNet pilot subset."""

import argparse
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile, is_zipfile

KAGGLE = "https://api.kaggle.com/v1/datasets/download/manideep1108/tusimple/"
SOURCE = "https://github.com/TuSimple/tusimple-benchmark/issues/3"
SELECTION = (
    "First 8 March 13 labels for training, first 4 June 1 labels for validation, "
    "first 4 official test labels for testing"
)
MANIFEST_LIMIT = 8 * 1024**2
IMAGE_LIMIT = 1024**2
LOCAL_METADATA_LIMIT = 128 * 1024


@dataclass(frozen=True)
class Split:
    archive: str
    labels: str
    clip_date: str
    labels_sha256: str
    subset_sha256: str
    frames: tuple[tuple[str, str], ...]

    @property
    def labels_url(self):
        return KAGGLE + quote(f"TUSimple/{self.labels}", safe="")

    def images(self):
        for clip, digest in self.frames:
            native_path = f"clips/{self.clip_date}/{clip}/20.jpg"
            resource = quote(f"TUSimple/{self.archive}/{native_path}", safe="")
            yield {"image": native_path, "url": KAGGLE + resource, "sha256": digest}


SPLITS = {
    "train": Split(
        "train_set",
        "train_set/label_data_0313.json",
        "0313-1",
        "e2303153417da4d6dc40b71877294b01770f27377ef8a7881bfc01ecac303e05",
        "739228e4f6be0dd126abed2ff15f0458125b375c87cfe794735bd0b713bd5c42",
        (
            ("6040", "56675543d579c933ea87578096e0daffb148b91c8251b95f1ba46902779dba14"),
            ("5320", "fe5224050f31eaa2202b691603b3d7855d97a120776cb5e9b2ee4d5c922e5616"),
            ("23700", "25ab900ad53ee30a34fb8e5609ce86e84f0d1625c5d200c488b1cf753a6ff2c5"),
            ("51660", "5d1b9ddb4f63b4e8369d71a66af032e42b0bee64f669e01b6cf7c08a8d66c88a"),
            ("25680", "5adce83ee166aaaea02a0a4cb6aa2c9c8dcdad037471f43218e653c2e507cfe0"),
            ("36000", "0a3105c8062fbb511047a8e63269c17c0a5c64716f44fa29f5e4d1c80468d6fd"),
            ("9460", "76d07e8ee7534c83cd4a1b88fac12dbc34554a98760113c14cbe45abe83611f0"),
            ("6180", "4443f40f7394d4891b8c85a5ac4a727c4f8f41ea5cceb9f0ee433535cac67398"),
        ),
    ),
    "val": Split(
        "train_set",
        "train_set/label_data_0601.json",
        "0601",
        "e03125d632cb4bf230335e3a61076d23412210f91d097c7514bb0e2d96e0cc52",
        "ad708e99ca9ee26aa4aa0ad8ae04dc20ae24be07c07da2dea7f84e7677574639",
        (
            (
                "1494453497604532231",
                "f25821ef3e1c2859eeafb0ebc5048b342623c237127037101e71c7341fb9988e",
            ),
            (
                "1494453503601902751",
                "eeb394845c24695f45d7ec437bc80dd5a7b94021c6ad8cfbed8bfa0139ec7ad8",
            ),
            (
                "1494453509599288720",
                "838afd0e4b7f31c86893f67bd0751410abebd9a8abc56551b2dd1a1f2515c95e",
            ),
            (
                "1494453515596795530",
                "84ed438c8a1ace531d021d4914f43dd9aa858fa74938492dbbed976065a4438f",
            ),
        ),
    ),
    "test": Split(
        "test_set",
        "test_label.json",
        "0530",
        "1a28ce30011e9e52b7ed738bf720c4171049b2fcc3655a141acd65a1ae60b957",
        "c93c95b64346af903f21dbe7d60de83c9efc6fd051994e9dda20d1fa5f36bf7e",
        (
            (
                "1492626760788443246_0",
                "7023e2d9767856a24c0e97951cde2563aef808cd742dbcfbdc2edab47dfc2dca",
            ),
            (
                "1492627171538356342_0",
                "5e2f4378a584e67c61d7233e9ca2a3792160eb8fedf8bba992ff4f1bc6ea4904",
            ),
            (
                "1492627288467128445_0",
                "e2ac07ce0fd8148c2b7fb0535642ff51935fe255520908ee4a4a838e09256fd9",
            ),
            (
                "1492626397007603377_0",
                "f7c5c8d4846595a0ce75fc280eb4d17d8b8f0f8f445382ec92e9c065dac3740f",
            ),
        ),
    ),
}


def read_limited(stream, limit):
    data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"Input exceeds the {limit:,}-byte limit")
    return data


def download(url, limit):
    with urlopen(url, timeout=30) as response:
        return read_limited(response, limit)


def read_file(path, limit):
    if path.exists():
        if not path.is_file():
            raise ValueError(f"Expected a regular file at {path}")
        with path.open("rb") as handle:
            return read_limited(handle, limit)
    return None


def require_digest(data, expected, source):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {source}")


def checked_path(root, relative):
    path = root.joinpath(*PurePosixPath(relative).parts)
    if not path.is_relative_to(root) or path.resolve() != path:
        raise ValueError(f"Dataset path escapes the output directory or follows a link: {path}")
    return path


def write_new(root, relative, data):
    path = checked_path(root, relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(data)


def selected_manifest(split, data, source, *, complete=False):
    lines = data.splitlines()
    if complete:
        lines = lines[: len(split.frames)]
    records = [json.loads(line) for line in lines]
    expected = [item["image"] for item in split.images()]
    if any(not isinstance(row, dict) for row in records):
        raise ValueError(f"Expected TuSimple annotation objects in {source}")
    if [row.get("raw_file") for row in records] != expected:
        raise ValueError(f"Native frame paths or order differ from the pilot in {source}")
    canonical = "".join(
        json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in records
    ).encode()
    require_digest(canonical, split.subset_sha256, source)
    return canonical


def download_manifest(split):
    payload = download(split.labels_url, MANIFEST_LIMIT)
    stream = io.BytesIO(payload)
    if is_zipfile(stream):
        with ZipFile(stream) as archive:
            files = [member for member in archive.infolist() if not member.is_dir()]
            if (
                len(files) != 1
                or PurePosixPath(files[0].filename).name != PurePosixPath(split.labels).name
                or files[0].file_size > MANIFEST_LIMIT
            ):
                raise ValueError(f"Unexpected label ZIP contents for {split.labels_url}")
            with archive.open(files[0]) as member:
                payload = read_limited(member, MANIFEST_LIMIT)
    require_digest(payload, split.labels_sha256, split.labels_url)
    return selected_manifest(split, payload, split.labels_url, complete=True)


def expected_provenance():
    return {
        "source_reference": SOURCE,
        "selection": SELECTION,
        **{
            name: {
                "labels_url": split.labels_url,
                "labels_sha256": split.labels_sha256,
                "canonical_manifest_sha256": split.subset_sha256,
                "frames": list(split.images()),
            }
            for name, split in SPLITS.items()
        },
    }


def check_provenance(existing, expected):
    actual = json.loads(existing)
    if not isinstance(actual, dict) or actual.get("source_reference") != SOURCE:
        raise ValueError("Existing provenance.json does not describe the pinned TuSimple pilot")
    for name, split in SPLITS.items():
        block = actual.get(name)
        if not isinstance(block, dict):
            raise ValueError(f"Missing provenance metadata for the {name} split")
        wanted = expected[name]
        for field in ("labels_url", "labels_sha256", "canonical_manifest_sha256"):
            if (
                block.get(field, wanted[field] if field == "canonical_manifest_sha256" else None)
                != wanted[field]
            ):
                raise ValueError(f"Mismatched {name} provenance {field}")
        frames = block.get("frames")
        if not isinstance(frames, list) or len(frames) != len(split.frames):
            raise ValueError(f"Mismatched {name} provenance frame count")
        for frame, target in zip(frames, wanted["frames"]):
            if not isinstance(frame, dict) or any(frame.get(k) != v for k, v in target.items()):
                raise ValueError(f"Mismatched {name} provenance frame {target['image']}")


def prepare(root, *, verify_only):
    root = root.expanduser().resolve()
    provenance_path = checked_path(root, "provenance.json")
    provenance = read_file(provenance_path, LOCAL_METADATA_LIMIT)
    reference = expected_provenance()
    if provenance is not None:
        check_provenance(provenance, reference)

    missing_manifests = []
    missing_images = []
    for name, split in SPLITS.items():
        relative = f"{name}.jsonl"
        path = checked_path(root, relative)
        manifest = read_file(path, LOCAL_METADATA_LIMIT)
        if manifest is None:
            missing_manifests.append((relative, split))
        else:
            selected_manifest(split, manifest, path)
        for frame in split.images():
            path = checked_path(root, frame["image"])
            image = read_file(path, IMAGE_LIMIT)
            if image is None:
                missing_images.append(frame)
            else:
                require_digest(image, frame["sha256"], path)

    if verify_only:
        if missing_manifests or missing_images or provenance is None:
            raise ValueError(
                f"Incomplete pilot at {root}. Missing {len(missing_manifests)} manifests, "
                f"{len(missing_images)} images and {int(provenance is None)} provenance files."
            )
        return

    for relative, split in missing_manifests:
        write_new(root, relative, download_manifest(split))
    for frame in missing_images:
        image = download(frame["url"], IMAGE_LIMIT)
        require_digest(image, frame["sha256"], frame["url"])
        write_new(root, frame["image"], image)
    if provenance is None:
        write_new(root, "provenance.json", (json.dumps(reference, indent=2) + "\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Pilot dataset directory")
    parser.add_argument(
        "--verify-only", action="store_true", help="Check existing bytes without network or writes"
    )
    args = parser.parse_args()
    try:
        prepare(args.output, verify_only=args.verify_only)
    except (OSError, ValueError, RuntimeError, BadZipFile) as error:
        parser.exit(1, f"TuSimple pilot: {error}\n")
    print(f"Verified 8 training, 4 validation and 4 test frames in {args.output.resolve()}")


if __name__ == "__main__":
    main()
