"""Maintain the forward MHA course index and learning progress."""
import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "curriculum.json"
LEARNING = ROOT / "LEARNING.md"
SECTIONS = ("basic", "flash-attn-v1", "flash-attn-v2", "flash-attn-v3", "cutlass-cute")
GROUPS = {"basic": "基础导学", "flash-attn-v1": "FlashAttention V1", "flash-attn-v2": "FlashAttention V2",
          "flash-attn-v3": "FlashAttention V3", "cutlass-cute": "CUTLASS / CuTe"}


def load():
    return json.loads(MANIFEST.read_text())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def progress_text(lessons):
    lines = ["# 学习进度", "", f"已学习 {sum(x['learned'] for x in lessons)} / {len(lessons)}.", "",
             "修改课程勾选后执行 `python3 tools/handbook.py progress` 同步状态.", ""]
    for group in SECTIONS:
        entries = [x for x in lessons if x["path"].split("/")[0] == group]
        if not entries:
            continue
        lines.extend([f"<details><summary>{GROUPS[group]} ({sum(x['learned'] for x in entries)}/{len(entries)})</summary>", ""])
        for lesson in entries:
            mark = "x" if lesson["learned"] else " "
            lines.append(f"- [{mark}] [{lesson['title']}]({lesson['path']}) <!-- lesson: {lesson['id']} -->")
        lines.extend(["", "</details>", ""])
    return "\n".join(lines)


def order_text(lessons):
    ids = {x["id"]: x for x in lessons}
    lines = ["# 学习顺序", "", "先完成代码中的先修知识, 再进入相应版本.", ""]
    for i, lesson in enumerate(lessons, 1):
        pre = ", ".join(f"[{ids[key]['title']}]({ids[key]['path']})" for key in lesson["prerequisites"])
        lines.append(f"{i}. [{lesson['title']}]({lesson['path']}) - `{lesson['target']}`")
        lines.append(f"   - {'; '.join(lesson['knowledge_points'])}")
        if pre:
            lines.append(f"   - 先修 {pre}")
    return "\n".join(lines) + "\n"


def generate(data):
    lessons = data["lessons"]
    write_json(ROOT / "index.json", {x["id"]: x for x in lessons})
    (ROOT / "LEARNING_ORDER.md").write_text(order_text(lessons))
    LEARNING.write_text(progress_text(lessons))


def check(data):
    lessons = data["lessons"]
    ids, paths = set(), set()
    for lesson in lessons:
        id, path = lesson["id"], lesson["path"]
        assert id not in ids and path not in paths, f"duplicate lesson: {id}"
        assert set(lesson["prerequisites"]) <= ids, f"missing or unordered prerequisites: {id}"
        assert path.split("/")[0] in SECTIONS and (ROOT / path).is_file(), f"invalid path: {path}"
        assert lesson["target"] in {"sm_80", "sm_90", "sm_90a"}, f"invalid architecture: {id}"
        assert isinstance(lesson["learned"], bool) and lesson["knowledge_points"], f"invalid metadata: {id}"
        for dep in lesson.get("dependencies", []):
            assert dep.split("/")[0] in SECTIONS and (ROOT / dep).is_file(), f"invalid dependency: {dep}"
        ids.add(id)
        paths.add(path)
        if path.startswith("basic/"):
            assert len((ROOT / path).read_text().splitlines()) <= 200, f"basic lesson too long: {id}"
    actual = {str(p.relative_to(ROOT)) for group in SECTIONS for p in (ROOT / group).rglob("*.cu")}
    industrial_inventory = ROOT / "surveys/industrial/source_inventory.json"
    if industrial_inventory.is_file():
        inventory = json.loads(industrial_inventory.read_text())["repositories"]
        industrial_cuda = set()
        for repo in inventory:
            for entry in repo["files"]:
                source = ROOT / "cutlass-cute/industrial" / repo["repo"] / entry["path"]
                assert source.is_file(), f"missing upstream source: {source}"
                assert hashlib.sha256(source.read_bytes()).hexdigest() == entry["styled_sha256"], f"source hash drift: {source}"
                if source.suffix == ".cu":
                    industrial_cuda.add(str(source.relative_to(ROOT)))
        assert industrial_cuda <= actual, "missing registered industrial CUDA source"
        actual -= industrial_cuda
        dispatch = json.loads((ROOT / "surveys/industrial/dispatch_inventory.json").read_text())["entries"]
        cases = json.loads((ROOT / "surveys/industrial/dispatch_cases.json").read_text())["routes"]
        planned = {(route["repo"], path) for route in cases for path in route["spec"]["files"]}
        required = {(entry["repo"], entry["file"]) for entry in dispatch
                    if not entry["aggregate_includes"] and (entry["version"] == "fa2" or entry["arch"] == "sm90")}
        assert required <= planned, f"missing Hopper forward dispatch cases: {required - planned}"
    assert paths == actual, f"course and CUDA file mismatch: {paths ^ actual}"
    assert (ROOT / "LEARNING_ORDER.md").read_text() == order_text(lessons), "regenerate with index"
    assert LEARNING.read_text() == progress_text(lessons), "sync with progress"
    assert json.loads((ROOT / "index.json").read_text()) == {x["id"]: x for x in lessons}, "regenerate index"
    print(f"{len(lessons)} lessons verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["index", "check", "progress", "reset", "find"])
    parser.add_argument("query", nargs="*")
    args = parser.parse_args()
    data = load()
    lessons = data["lessons"]
    if args.command == "check":
        check(data)
    elif args.command == "find":
        term = " ".join(args.query).lower()
        for lesson in lessons:
            if term in json.dumps(lesson, ensure_ascii=False).lower():
                print(lesson["id"], lesson["path"], lesson["title"])
    elif args.command == "index":
        generate(data)
    else:
        if args.command == "progress":
            marks = dict((id, mark == "x") for mark, id in
                         re.findall(r"(?m)^- \[([x ])\].*<!-- lesson: ([^ ]+) -->", LEARNING.read_text()))
            for lesson in lessons:
                lesson["learned"] |= marks.get(lesson["id"], False)
        else:
            unknown = set(args.query) - {lesson["id"] for lesson in lessons}
            if unknown or not args.query:
                parser.error(f"reset requires valid lesson IDs; unknown: {unknown}")
            for lesson in lessons:
                if lesson["id"] in args.query:
                    lesson["learned"] = False
        write_json(MANIFEST, data)
        generate(data)


if __name__ == "__main__":
    main()
