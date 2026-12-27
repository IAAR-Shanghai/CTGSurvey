#!/usr/bin/env python3
"""Validate catalog.csv and render the literature pages using only the standard library."""

import argparse
import csv
import re
import sys
import unicodedata
from datetime import date
from itertools import groupby
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urlsplit


ROOT = Path(__file__).resolve().parent
START = "<!-- PAPER_INDEX_START -->"
END = "<!-- PAPER_INDEX_END -->"
CATEGORIES = {
    "training/retraining": (
        "Training", "Retraining and Model Redesign", "training/retraining.md",
        "Control-oriented model training and architectural changes, following the survey taxonomy.",
    ),
    "training/fine-tuning": (
        "Training", "Fine-Tuning", "training/fine-tuning.md",
        "Adapting pretrained models through auxiliary modules, instruction data, or other control objectives.",
    ),
    "training/reinforcement-learning": (
        "Training", "Reinforcement Learning and Preference Optimization",
        "training/reinforcement-learning.md",
        "Control through rewards, human feedback, token-level feedback, and preference objectives.",
    ),
    "inference/prompt-engineering": (
        "Inference", "Prompt Engineering", "inference/prompt-engineering.md",
        "Control through discrete prompts or learned continuous prompts. Prompt learning can require training.",
    ),
    "inference/latent-space": (
        "Inference", "Latent Space Manipulation", "inference/latent-space.md",
        "Control through hidden representations, steering vectors, or latent-space transformations and sampling.",
    ),
    "inference/decoding-time": (
        "Inference", "Decoding-time Intervention", "inference/decoding-time.md",
        "Control through scoring, distribution adjustments, constrained search, energy functions, or retrieval during generation.",
    ),
    "evaluation": (
        "Evaluation", "Evaluation and Benchmarks", "evaluation/README.md",
        "Evaluation-focused studies and benchmarks, maintained separately from method papers.",
    ),
    "metrics": (
        "Evaluation", "Evaluation Metrics", "evaluation/metrics.md",
        "Measures of quality, similarity, diversity, and repetition used in the survey.",
    ),
    "datasets": (
        "Evaluation", "Datasets", "evaluation/datasets.md",
        "Data sources for control tasks and evaluation.",
    ),
    "surveys": (
        "Surveys", "Related Surveys", "surveys.md",
        "Surveys of controllable generation, language models, and evaluation.",
    ),
    "background": (
        "Background", "Foundations and Background", "background.md",
        "Models, learning algorithms, and other background cited by the survey.",
    ),
}
GROUPS = {
    "Training": ("Training Stage", "训练阶段"),
    "Inference": ("Inference Stage", "推理阶段"),
    "Evaluation": ("Evaluation", "评估"),
    "Surveys": ("Surveys", "综述"),
    "Background": ("Background", "背景文献"),
}
CHINESE = {
    "training/retraining": "重新训练与模型架构改造",
    "training/fine-tuning": "微调",
    "training/reinforcement-learning": "强化学习与偏好优化",
    "inference/prompt-engineering": "提示工程",
    "inference/latent-space": "潜空间操控",
    "inference/decoding-time": "解码时干预",
    "evaluation": "评估方法与基准",
    "metrics": "评估指标",
    "datasets": "数据集",
    "surveys": "相关综述",
    "background": "基础研究与背景文献",
}
FIELDS = [
    "title", "authors", "year", "venue", "category", "affiliation", "paper_url",
    "bibtex_key", "tags", "verification_status", "verified_on",
    "authors_source", "affiliation_source", "notes",
]


def normalized_title(value):
    return "".join(c for c in unicodedata.normalize("NFKC", value).casefold() if c.isalnum())


def canonical_url(value):
    parts = urlsplit(value)
    path = unquote(parts.path).rstrip("/")
    if parts.hostname == "arxiv.org":
        path = path.replace("/pdf/", "/abs/").removesuffix(".pdf")
        path = re.sub(r"v\d+$", "", path)
    return (parts.hostname, path, tuple(sorted(parse_qsl(parts.query, keep_blank_values=True))))


def load_catalog():
    with (ROOT / "catalog.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError("catalog.csv columns must match the documented schema")
        records = list(reader)
    if not records:
        raise ValueError("catalog.csv is empty")
    titles, urls = set(), set()
    for row in records:
        if None in row or any(value is None for value in row.values()):
            raise ValueError("Malformed CSV row: check quoting and column counts")
        label = row["title"].strip() or row["paper_url"].strip() or "Untitled record"
        for key in ("title", "authors", "year", "venue", "paper_url"):
            if not row[key].strip():
                raise ValueError(f"{label}: missing {key}")
        if row["category"] not in CATEGORIES:
            raise ValueError(f"{label}: unknown category {row['category']}")
        if not re.fullmatch(r"\d{4}", row["year"]) or not 1900 <= int(row["year"]) <= 2100:
            raise ValueError(f"{label}: invalid year")
        parts = urlsplit(row["paper_url"])
        if parts.scheme not in {"http", "https"} or not parts.hostname or re.search(r"[\s<>]", row["paper_url"]):
            raise ValueError(f"{label}: invalid paper URL")
        title = normalized_title(row["title"])
        url = canonical_url(row["paper_url"])
        if title in titles or url in urls:
            raise ValueError(f"{label}: duplicate title or paper URL; review before merging")
        titles.add(title)
        urls.add(url)
        if row["verification_status"] not in {"imported", "checked"}:
            raise ValueError(f"{label}: invalid verification status")
        if row["verification_status"] == "checked" and not row["verified_on"]:
            raise ValueError(f"{label}: checked records need a verification date")
        if row["verified_on"]:
            date.fromisoformat(row["verified_on"])
    return records


def markdown_text(value):
    value = " ".join(value.split())
    for character in ("\\", "`", "*", "_", "[", "]"):
        value = value.replace(character, "\\" + character)
    return value


def author_line(value):
    names = [name.strip() for name in value.split(";") if name.strip()]
    displayed = ", ".join(names[:3])
    if len(names) > 3:
        displayed += ", et al."
    return markdown_text(displayed)


def bibliography_keys(path):
    pattern = r"^@(?!string|comment|preamble)\w+[{(]\s*([^,\s]+),"
    return re.findall(pattern, path.read_text(encoding="utf-8"), re.I | re.M)


def check_coverage(records):
    """Match the manuscript and the original reading list, including renamed papers."""
    keys = [row["bibtex_key"] for row in records if row["bibtex_key"]]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate citation key in catalog.csv")
    catalog = {r["bibtex_key"]: r for r in records if r["bibtex_key"]}
    with (ROOT / "searches/reference_audit.csv").open(encoding="utf-8-sig", newline="") as stream:
        cited = list(csv.DictReader(stream))
    sources = [ROOT / "references.bib", *(ROOT.parent / "latex/bib").glob("*.bib")]
    archived = {key for source in sources for key in bibliography_keys(source)}
    if archived != catalog.keys():
        missing = ", ".join(sorted(archived - catalog.keys()))
        unknown = ", ".join(sorted(catalog.keys() - archived))
        raise ValueError(f"Keys missing in catalog [{missing}] or bibliography [{unknown}]")
    printed = bibliography_keys(ROOT / "searches/references.bib")
    if printed != [row["key"] for row in cited]:
        raise ValueError("Manuscript BibTeX and reference audit keys differ")
    for ref in cited:
        key = ref["key"]
        if key not in catalog:
            raise ValueError(f"Manuscript reference missing from catalog: {key}")
        item = catalog[key]
        if normalized_title(ref["title"]) != normalized_title(item["title"]):
            raise ValueError(f"Check manuscript title or version for {key}")

    titles = {normalized_title(r["title"]) for r in records}
    urls = {canonical_url(r["paper_url"]) for r in records}
    for r in records:
        for url in re.findall(r"Previously listed at (https?://\S+)", r["notes"]):
            urls.add(canonical_url(url))
    for file in ("baseline.csv", "screening.csv"):
        with (ROOT / "searches/2026-11-04" / file).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row.get("decision", "include") != "include":
                    continue
                if normalized_title(row["title"]) not in titles and canonical_url(row["paper_url"]) not in urls:
                    raise ValueError(f"Reading list entry missing: {row['title']}")
    for file in ("2026-11-04-followup/screening.csv", "survey_reference_additions.csv"):
        with (ROOT / "searches" / file).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row.get("decision", "include") == "include" and row["key"] not in catalog:
                    raise ValueError(f"Follow-up entry missing: {row['key']}")


def category_navigation():
    lines = []
    for group, (heading, _) in GROUPS.items():
        lines.extend([f"## {heading}", ""])
        for stage, title, path, _ in CATEGORIES.values():
            if stage == group:
                lines.append(f"- [{title}]({path})")
        lines.append("")
    return "\n".join(lines).rstrip()


def homepage(sections, zh):
    names = {group: labels[int(zh)] for group, labels in GROUPS.items()}
    jumps = [f"[{name}](#{name.lower().replace(' ', '-')})" for name in names.values()]
    lines = [" · ".join(jumps)]
    for group, name in names.items():
        lines.extend(["", f"### {name}"])
        categories = [key for key, meta in CATEGORIES.items() if meta[0] == group]
        for key in categories:
            if len(categories) > 1:
                title = CHINESE[key] if zh else CATEGORIES[key][1]
                lines.extend(["", f"#### {title}"])
            lines.append("")
            for row in sections[key]:
                title = markdown_text(row["title"])
                venue = markdown_text(row["venue"])
                authors = author_line(row["authors"])
                affiliation = row["affiliation"].split(";")[0].strip()
                metadata = [f"*{venue} {row['year']}*", authors]
                if affiliation:
                    metadata.append(markdown_text(affiliation))
                lines.extend([
                    f"- **[{title}]({row['paper_url']})**\\",
                    "  " + " · ".join(metadata),
                ])
    return "\n".join(lines)


def render(records):
    outputs = {}
    sections = {}
    banner = "<!-- Generated by papers/build_index.py from papers/catalog.csv. -->\n"
    for key, (_, title, relative, _) in CATEGORIES.items():
        rows = sorted(
            (row for row in records if row["category"] == key),
            key=lambda row: (-int(row["year"]), row["title"].casefold()),
        )
        sections[key] = rows
        back = "../README.md" if "/" in relative else "README.md"
        lines = [
            banner.rstrip(), f"# {title}", "",
            f"[← Literature index]({back})", "",
        ]
        for year, entries in groupby(rows, key=lambda row: row["year"]):
            lines.extend([f"## {year}", ""])
            for row in entries:
                publication = " · ".join(
                    markdown_text(value) for value in (row["affiliation"], row["venue"]) if value.strip()
                )
                lines.extend([
                    f"- **[{markdown_text(row['title'])}]({row['paper_url']})**\\",
                    f"  {author_line(row['authors'])}\\",
                    f"  *{publication}*",
                    "",
                ])
        outputs[ROOT / relative] = "\n".join(lines)

    outputs[ROOT / "README.md"] = (
        banner + "# Controllable Text Generation Literature\n\n"
        "[← Survey repository](../README.md)\n\n"
        + category_navigation() + "\n\n"
        "## Resources\n\n"
        "[Catalog](catalog.csv) · [Manuscript BibTeX](searches/references.bib) · [Framework](FRAMEWORK.md)\n\n"
        "[Search record](searches/README.md) · [Maintenance](MAINTENANCE.md) · [Corrections](CHANGELOG.md)\n"
    )
    for name in ("README.md", "README_zh.md"):
        readme = ROOT.parent / name
        original = readme.read_text(encoding="utf-8")
        if original.count(START) != 1 or original.count(END) != 1 or original.index(START) >= original.index(END):
            raise ValueError(f"{name} needs one ordered PAPER_INDEX_START/END block")
        before, after_start = original.split(START)
        _, after = after_start.split(END)
        block = "\n\n" + homepage(sections, zh=name == "README_zh.md") + "\n\n"
        outputs[readme] = before + START + block + END + after
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate without writing; fail if generated pages are stale")
    args = parser.parse_args()
    try:
        records = load_catalog()
        check_coverage(records)
        outputs = render(records)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Catalog error: {error}\n")
    changed = []
    for path, content in outputs.items():
        if path.is_file() and path.read_text(encoding="utf-8") == content:
            continue
        changed.append(str(path.relative_to(ROOT.parent)))
        if not args.check:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
    if args.check and changed:
        print("Generated pages are stale: " + ", ".join(changed), file=sys.stderr)
        return 1
    action = "Checked" if args.check else "Built"
    print(f"{action} {len(records)} records across {len(CATEGORIES)} categories; {len(changed)} pages {'stale' if args.check else 'updated'}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
