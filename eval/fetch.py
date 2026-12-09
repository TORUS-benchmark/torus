"""Download the TORUS tests from the Hugging Face dataset into data/.

    python -m eval.fetch

The tests live in the dataset repository (eval.schema.DATASET_REPO), under tests/. This module
fetches the three files the code reads, checks the question table against the checksum recorded in
dataset_info.json, and writes them to data/. It uses only the standard library. If the dataset is
private or gated, set HF_TOKEN to a token that can read it.
"""
import argparse
import hashlib
import json
import os
import urllib.error
import urllib.request

from . import schema

FILES = ("dataset_info.json", "torus-meta.json", "provenance.json")


def _get(repo, revision, name, token):
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/tests/{name}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"} if token else {})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.read()
    except urllib.error.HTTPError as e:
        hint = " (set HF_TOKEN if the dataset is private or gated)" if e.code in (401, 403, 404) else ""
        raise SystemExit(f"could not download {url}: HTTP {e.code}{hint}") from e
    except urllib.error.URLError as e:
        raise SystemExit(f"could not download {url}: {e.reason}") from e


def fetch(repo=schema.DATASET_REPO, revision=schema.DATASET_REVISION, out_dir=schema.DATA_DIR):
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    blobs = {name: _get(repo, revision, name, token) for name in FILES}
    info = json.loads(blobs["dataset_info.json"])
    want = info["files"]["torus-meta.json"]["sha256"]
    got = hashlib.sha256(blobs["torus-meta.json"]).hexdigest()
    if got != want:
        raise SystemExit(f"checksum mismatch for torus-meta.json: expected {want}, got {got}. "
                         f"Nothing was written.")
    os.makedirs(out_dir, exist_ok=True)
    for name, blob in blobs.items():
        with open(os.path.join(out_dir, name), "wb") as f:
            f.write(blob)
    print(f"TORUS: {info['tests']} tests, {info['questions']} questions -> {out_dir} (from {repo})")
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description="Download the TORUS tests into data/.")
    ap.add_argument("--repo", default=schema.DATASET_REPO, help="Hugging Face dataset id")
    ap.add_argument("--revision", default=schema.DATASET_REVISION, help="branch or commit (default: main)")
    ap.add_argument("--out", default=schema.DATA_DIR, help="where to write the files")
    args = ap.parse_args(argv)
    fetch(args.repo, args.revision, args.out)


if __name__ == "__main__":
    main()
