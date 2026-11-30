"""Freeze an explicit set of kit inputs and record worktree source provenance."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def freeze(recipe_path, destination):
    recipe = json.loads(recipe_path.read_text(encoding="utf-8-sig"))
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    # Expand paths only in declarative metadata, never rewrite scripts or fixtures.
    def expand(value):
        if isinstance(value, str):
            return value.replace("{kit}", destination.as_posix())
        if isinstance(value, dict):
            return {k: expand(v) for k, v in value.items()}
        if isinstance(value, list):
            return [expand(v) for v in value]
        return value

    manifest = expand(recipe["manifest"])
    project = (recipe_path.parent / manifest["project_root"]).resolve(strict=True)
    if destination.is_relative_to(project):
        raise ValueError("Freeze outside the editable project")
    manifest["project_root"] = str(project)
    pins = {}
    for name, expected in recipe.get("external_sha256", {}).items():
        path = (project / name).resolve(strict=True)
        if digest(path) != expected:
            raise ValueError(f"Protected input changed: {path}")
        pins[path.as_posix()] = expected
    files = dict(recipe["files"])
    provenance = {}
    for name in recipe.get("sources", []):
        source = (project / name).resolve(strict=True)
        relative = source.relative_to(project).as_posix()
        member = "provenance/source/" + relative
        if member in files:
            raise ValueError(f"Duplicate source snapshot: {member}")
        files[member] = source
        provenance[relative] = member
    manifest["source_snapshots"] = provenance
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        staged = Path(scratch) / "kit"
        staged.mkdir()
        for name, source in files.items():
            rel = Path(name)
            if rel.anchor or ".." in rel.parts or rel.name in {"manifest.json", "manifest.sha256"}:
                raise ValueError(f"Invalid kit member: {name}")
            target = staged / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as out, (recipe_path.parent / source).open("rb") as src:
                shutil.copyfileobj(src, out)
            pins[rel.as_posix()] = digest(target)
        manifest["handoff_file"] = Path(manifest["handoff_file"]).as_posix()
        if not (staged / manifest["handoff_file"]).resolve().is_relative_to(staged) or not (staged / manifest["handoff_file"]).is_file():
            raise ValueError("The explicit file list must include the handoff")
        manifest["sha256"] = pins
        path = staged / "manifest.json"
        path.write_bytes((json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode())
        (staged / "manifest.sha256").write_bytes((digest(path) + "\n").encode())
        staged.rename(destination)
    return destination / "manifest.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(freeze(args.recipe.resolve(), args.destination))
