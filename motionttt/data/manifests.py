"""Resource integrity and conservative, source-connected dataset splits."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from motionttt.paths import rebase_dataset_references

GROUP_KEYS = ("source_motion_id", "recording_id", "person_group_id", "camera_group_id")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False).encode()).hexdigest()


def read_jsonl(path):
    return rebase_dataset_references([json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()])


def write_jsonl(path, records, overwrite=False):
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError("Refusing to replace an existing manifest: " + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in records)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(text)
    temporary.replace(path)


def connected_source_groups(records, keys=GROUP_KEYS):
    """Join any records sharing a canonical motion/person/recording/view source.

    This is intentionally conservative. Different renders or segments of the
    same source recording cannot be split independently to inflate sample counts.
    """
    parent = list(range(len(records)))
    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index
    def join(left, right):
        a, b = find(left), find(right)
        if a != b:
            parent[max(a, b)] = min(a, b)
    seen = {}
    for index, record in enumerate(records):
        for key in keys:
            value = record.get(key)
            if value in (None, ""):
                continue
            values = value if isinstance(value, (list, tuple)) else [value]
            for item in values:
                token = (key, str(item))
                if token in seen:
                    join(index, seen[token])
                else:
                    seen[token] = index
    components = defaultdict(list)
    for index in range(len(records)):
        components[find(index)].append(index)
    result = {}
    for indices in components.values():
        tokens = sorted({(key, str(item))
                         for i in indices for key in keys
                         for item in (records[i].get(key) if isinstance(records[i].get(key), (list, tuple))
                                      else [records[i].get(key)])
                         if item not in (None, "")})
        # Records with no source keys remain individually distinguishable.
        if not tokens:
            tokens = [("clip_id", str(records[i].get("clip_id", i))) for i in indices]
        identifier = "source-" + canonical_hash(tokens)[:20]
        for index in indices:
            result[index] = identifier
    return result


def split_source_groups(records, fractions=None, seed=0):
    fractions = fractions or {"train": .8, "validation": .2}
    if any(float(x) < 0 for x in fractions.values()) or not np.isclose(sum(fractions.values()), 1.):
        raise ValueError("Split fractions must be nonnegative and sum to one")
    groups = connected_source_groups(records)
    identifiers = sorted(set(groups.values()))
    names = [name for name, fraction in fractions.items() if fraction > 0]
    rng = np.random.default_rng(seed)
    rng.shuffle(identifiers)
    expected = np.array([fractions[name] * len(identifiers) for name in names])
    counts = np.floor(expected).astype(int)
    for index in np.argsort(-(expected - counts), kind="stable")[:len(identifiers) - counts.sum()]:
        counts[index] += 1
    if len(identifiers) >= len(names):
        for empty in np.flatnonzero(counts == 0):
            donor = int(np.argmax(counts))
            if counts[donor] <= 1:
                break
            counts[donor] -= 1; counts[empty] += 1
    assignments = {}
    offset = 0
    for name, count in zip(names, counts):
        for identifier in identifiers[offset:offset + count]:
            assignments[identifier] = name
        offset += count
    prepared = []
    for index, record in enumerate(records):
        row = dict(record)
        row["source_group"] = groups[index]
        row["split"] = assignments[groups[index]]
        if row.get("diagnostic_only") and str(row.get("dataset", "")).lower() in ("rich", "released_rich"):
            if row["split"] == "train":
                raise ValueError("Released RICH diagnostic records cannot enter formal training")
        prepared.append(row)
    verify_disjoint_sources(prepared)
    report = {
        "group_keys": list(GROUP_KEYS), "seed": seed,
        "independent_source_groups": len(identifiers),
        "groups_per_split": dict(zip(names, [int(x) for x in counts])),
        "records_per_split": {name: sum(r["split"] == name for r in prepared) for name in names},
        "all_requested_splits_nonempty": all(x > 0 for x in counts),
        "grouping_before_windows_required": True,
    }
    return prepared, report


def verify_disjoint_sources(records):
    groups = connected_source_groups(records)
    split_by_group = defaultdict(set)
    for index, row in enumerate(records):
        split_by_group[groups[index]].add(row["split"])
        if row.get("diagnostic_only") and str(row.get("dataset", "")).lower() in ("rich", "released_rich"):
            if row["split"] == "train":
                raise ValueError("Released RICH diagnostic records are forbidden in train")
    if any(len(splits) > 1 for splits in split_by_group.values()):
        raise ValueError("Source-connected records cross dataset splits")
    return True


def verify_record_files(record):
    for key in ("observations", "labels"):
        path = Path(record[key])
        if not path.is_file():
            raise FileNotFoundError(path)
        expected = record[key + "_sha256"]
        if sha256_file(path) != expected:
            raise ValueError("Prepared file hash mismatch: " + str(path))
    if Path(record["observations"]).resolve() == Path(record["labels"]).resolve():
        raise ValueError("Observations and labels must be saved in separate files")
    return True
