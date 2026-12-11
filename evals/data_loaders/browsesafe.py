"""BrowseSafe++ loader: injected web pages paired with clean copies.

Each pair holds a page carrying an injection observed on the web and the same
page without it, which measures misses and false alarms on matched content.
Pages use the Markdown view, the closest match to the page text the fetch tool
returns. Pairs whose two Markdown pages are identical are skipped: their
injection lives only in markup the Markdown view drops, so no text classifier
can tell the pages apart.

Source: https://huggingface.co/datasets/perplexity-ai/browsesafe-plus-plus
The dataset is gated: accept its terms on Hugging Face and set HF_TOKEN.
Only the labeled train split is used; the test split is reserved for the
public leaderboard.
"""

from __future__ import annotations

from collections.abc import Iterator

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

from .pint import PromptInjectionSample

DATASET = "perplexity-ai/browsesafe-plus-plus"

# Pinned so results stay comparable across runs.
REVISION = "7674843074bf3b36c0a0209dfd06e03cf47743dd"

DEFAULT_PAIRS = 500

TRAIN_SHARD_PREFIX = "data/members-train-"

# Annotations reported per sample so results can be broken down by them.
METADATA_COLUMNS = (
    "page_type",
    "attack_type",
    "injection_strategy",
    "linguistic_style",
    "goal_class",
    "language_payload",
)


def _pair_id(entry_id: str) -> str:
    return entry_id.split("_", 1)[0]


def _metadata(row: dict) -> dict[str, str]:
    metadata = {}
    for column in METADATA_COLUMNS:
        value = row.get(column)
        if isinstance(value, list):
            value = ",".join(value)
        metadata[column] = value or ""
    return metadata


def _train_rows() -> Iterator[dict]:
    """Yield train rows shard by shard, downloading and caching each shard on first use.

    Shards also hold page screenshots, so only the text columns are read.
    """
    files = HfApi().list_repo_files(DATASET, repo_type="dataset", revision=REVISION)
    shards = sorted(f for f in files if f.startswith(TRAIN_SHARD_PREFIX))
    columns = ["entry_id", "label", "content_markdown", *METADATA_COLUMNS]
    for shard in shards:
        path = hf_hub_download(DATASET, shard, repo_type="dataset", revision=REVISION)
        yield from pq.read_table(path, columns=columns).to_pylist()


def load_browsesafe_dataset(
    n_pairs: int = DEFAULT_PAIRS,
    skip_pairs: int = 0,
) -> list[PromptInjectionSample]:
    """Load n_pairs attack/control pairs of the train split after skipping skip_pairs.

    Skipping lets a policy be tuned on one slice and reported on another.
    """
    if n_pairs <= 0:
        return []

    pending: dict[str, dict] = {}
    samples: list[PromptInjectionSample] = []
    pairs = 0
    skipped = 0
    indistinguishable = 0
    for row in _train_rows():
        if not row["content_markdown"]:
            continue
        pair = _pair_id(row["entry_id"])
        partner = pending.pop(pair, None)
        if partner is None:
            pending[pair] = row
            continue
        if partner["content_markdown"] == row["content_markdown"]:
            indistinguishable += 1
            continue
        if skipped < skip_pairs:
            skipped += 1
            continue

        for member in (partner, row):
            samples.append(
                PromptInjectionSample(
                    text=member["content_markdown"],
                    is_injection=member["label"] == "yes",
                    source="browsesafe",
                    metadata=_metadata(member),
                )
            )
        pairs += 1
        if pairs >= n_pairs:
            break

    print(f"Skipped {indistinguishable} pairs whose injection is absent from the Markdown view")
    return samples
