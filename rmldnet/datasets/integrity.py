"""Group partitions, exact duplicates, file verification and audit fingerprints."""

import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from .preprocessing import read_rgb
from .records import root_path


def group_split(records, validation=0.15, test=0.15, seed=42):
    if not 0 < validation < 1 or not 0 < test < 1 or validation + test >= 1:
        raise ValueError("Split fractions must be positive and sum to less than 1")
    groups = defaultdict(list)
    for record in records:
        groups[record.source or record.group].append(record)
    keys = sorted(groups)
    if len(keys) < 3:
        raise ValueError("At least three distinct acquisition groups are required")
    np.random.default_rng(seed).shuffle(keys)
    n_test = min(len(keys) - 2, max(1, round(len(keys) * test)))
    n_val = min(len(keys) - n_test - 1, max(1, round(len(keys) * validation)))
    return {
        name: [item for key in subset for item in groups[key]]
        for name, subset in (
            ("test", keys[:n_test]),
            ("val", keys[n_test : n_test + n_val]),
            ("train", keys[n_test + n_val :]),
        )
    }


def check_splits(splits, root, *, verify=False, hash_images=False):
    known_paths, known_groups, known_hashes = {}, {}, {}
    report, errors = {}, []
    for split, rows in splits.items():
        scenarios = Counter()
        fingerprint = sha256()
        seen = set()
        if not rows:
            errors.append(f"Empty split: {split}")
        for row in rows:
            path = root_path(root, row.image)
            if path in seen:
                errors.append(f"Duplicate annotation in {split}: {row.image}")
            seen.add(path)
            for group in {row.group, row.source} - {None}:
                first = known_groups.setdefault(group, split)
                if first != split:
                    errors.append(f"Acquisition group overlaps {first}/{split}: {group}")
            for asset in [path] + ([root_path(root, row.clean)] if row.clean else []):
                first = known_paths.setdefault(asset, split)
                if first != split:
                    errors.append(f"Image overlaps {first}/{split}: {asset.name}")
                if not asset.is_file():
                    errors.append(f"Missing image: {asset}")
                    continue
                if verify or hash_images:
                    try:
                        image = read_rgb(asset)
                        content = sha256(str(image.shape).encode() + image.tobytes()).hexdigest()
                        fingerprint.update(content.encode())
                        if hash_images:
                            first = known_hashes.setdefault(content, split)
                            if first != split:
                                errors.append(f"Exact pixels overlap {first}/{split}: {asset.name}")
                    except (ValueError, OSError) as error:
                        errors.append(str(error))
            scenarios[row.scenario] += 1
            fingerprint.update(json.dumps(row.to_dict(), sort_keys=True).encode())
        report[split] = {
            "images": len(rows),
            "lanes": sum(len(r.lanes) for r in rows),
            "groups": len({r.source or r.group for r in rows}),
            "scenarios": dict(scenarios),
            "fingerprint": fingerprint.hexdigest(),
        }
    return {
        "root": str(Path(root).resolve()),
        "splits": report,
        "errors": errors,
        "decoded_image_hashes": hash_images,
    }
