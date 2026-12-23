"""Generate durable benchmark and source coverage tables from collected H20 logs."""

from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
SURVEY = ROOT / "surveys/industrial"
RAW = ROOT / "codex-output/industrial"
OUT = ROOT / "results/industrial"


def read_json(name):
    return json.loads((SURVEY / name).read_text())


def read_log(name):
    file = RAW / name
    return [json.loads(line) for line in file.read_text().splitlines()] if file.exists() else []


def write_csv(name, rows, fields):
    with (OUT / name).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def object_name(entry):
    return f"{entry['version']}/" + entry["file"].replace("/", "_").removesuffix(".cu") + ".o"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    shapes = {x["id"]: x for x in read_json("shape_cases.json")["cases"]}
    routes = read_json("dispatch_cases.json")["routes"]
    inventory = read_json("dispatch_inventory.json")["entries"]
    status = {(r["repo"], r["key"], r["side"]): r for r in read_log("build_status.jsonl")}
    benchmarks = {(r["repo"], r["key"], r["case_id"]): r for r in read_log("benchmark_results.jsonl")}
    audits = {(r["repo"], r["object"]): r for r in read_log("sass_results.jsonl")}
    native = {(r["repo"], r["source"], r["target"]): r for r in read_log("native_results.jsonl")}
    route_keys = {(r["repo"], r["key"]) for r in routes}
    case_identities = {(r["repo"], r["key"], r["case_id"]) for r in routes}
    superseded_failures = [
        r for identity, r in benchmarks.items() if identity not in case_identities and not r.get("correct")
    ]
    (OUT / "full_profile_failures.json").write_text(json.dumps(superseded_failures, indent=2) + "\n")
    selected_sources = {(r["repo"], r["spec"]["source"]) for r in routes if r["spec"].get("selected_mha")}
    planned_audits = set()
    for r in routes:
        spec = r["spec"]
        profile = f"fa{spec['version']}"
        if spec.get("v_colmajor"):
            profile += "-vcolmajor"
        if spec.get("package_profile"):
            profile += "-vllm-package"
        if spec.get("selected_mha"):
            profile += "-selected-mha"
        for name in spec["files"]:
            planned_audits.add((r["repo"], profile + "/" + name.replace("/", "_").removesuffix(".cu") + ".o"))
    passed_routes = {
        (repo, key)
        for repo, key in route_keys
        if all(status.get((repo, key, side), {}).get("status") == "pass" for side in ("baseline", "styled"))
    }
    sources = defaultdict(set)
    tested = defaultdict(int)
    performance = []
    traces = {}
    timed = []
    for r in routes:
        repo, key, case_id = r["repo"], r["key"], r["case_id"]
        for name in r["spec"]["files"]:
            sources[repo, name].add((repo, key))
        case = shapes[case_id]
        result = benchmarks.get((repo, key, case_id), {})
        if result.get("correct"):
            timed.append(result)
            tested[repo, r["spec"]["source"]] += 1
            # Each FA2 split-align TU is linked alongside the generic split TU;
            # the num_splits=1 forced split case exercises the aligned entry.
            if case.get("force_split") and case.get("num_splits") == 1:
                for name in r["spec"]["files"]:
                    if "split_align" in name:
                        tested[repo, name] += 1
        if "kernels" in result:
            traces[f"{repo}/{key}/{case_id}"] = {
                "baseline": result["kernels"][0],
                "styled": result["kernels"][1],
            }
        performance.append(
            {
                "repo": repo,
                "version": r["spec"]["version"],
                "case_id": case_id,
                "source": r["spec"]["source"],
                "dtype": case["dtype"],
                "batch": case["batch"],
                "q": case["seqlen_q"],
                "k": case["seqlen_k"],
                "heads": case["heads"],
                "d": case["head_dim"],
                "dv": case["head_dim_v"],
                "causal": case["causal"],
                "page_size": case.get("page_size", 0),
                "splits": case.get("num_splits", 1),
                "varlen": case.get("varlen", False),
                "softcap": case.get("softcap", 0),
                "pack": r["spec"]["pack"],
                "append_kv": case.get("append_kv", 0),
                "cache_equal": all(result["cache_equal"]) if "cache_equal" in result else "",
                "v_colmajor": case.get("v_colmajor", False),
                "profile": "vllm-package"
                if r["spec"].get("package_profile")
                else "vcolmajor-compat"
                if r["spec"].get("v_colmajor")
                else "selected-mha"
                if r["spec"].get("selected_mha")
                else "full-source",
                "status": "pass" if result.get("correct") else "fail" if result else "pending",
                "bit_equal": result.get("bit_equal", ""),
                "max_ab_abs": result.get("max_ab_abs", ""),
                "reference_max_abs": max((x["max_abs"] for x in result.get("references", [])), default=""),
                "baseline_us": result.get("baseline_us", ""),
                "styled_us": result.get("styled_us", ""),
                "time_change_percent": result.get("time_change_percent", ""),
                "graph_reps": result.get("graph_reps", 20) if result.get("correct") else "",
                "timing_same_buffers": result.get("timing_same_buffers", False)
                if result.get("correct")
                else "",
                "same_kernel_trace": bool(
                    all(result["kernels"]) and result["kernels"][0] == result["kernels"][1]
                )
                if "kernels" in result
                else "",
                "trace_backend": result.get("trace_backend", "torch-profiler" if "kernels" in result else ""),
                "error": result.get("error", ""),
            }
        )
    write_csv("performance.csv", performance, list(performance[0]))
    (OUT / "kernel_traces.json").write_text(json.dumps(traces, indent=2) + "\n")
    coverage = []
    for entry in inventory:
        repo, name = entry["repo"], entry["file"]
        aggregate = entry["aggregate_includes"]
        constituents = [str(Path(name).parent / child) for child in aggregate] if aggregate else [name]
        planned = [bool(sources[repo, child]) for child in constituents]
        compiled = [any(key in passed_routes for key in sources[repo, child]) for child in constituents]
        full_object = object_name(entry)
        runtime_object = (
            full_object.replace("fa2/", "fa2-selected-mha/")
            if (repo, name) in selected_sources
            else full_object
        )
        audit = audits.get((repo, runtime_object), {})
        native_target = "sm_80" if entry["arch"] == "sm80" else "sm_100a" if entry["arch"] == "sm100" else ""
        native_audit = native.get((repo, name, native_target), {})
        native_equal = (
            native_audit.get("same_symbols")
            and native_audit.get("identical_sass") == native_audit.get("functions_original")
            and native_audit.get("identical_resources") == native_audit.get("functions_original")
        )
        same_sass = (
            audit.get("same_symbols")
            and audit.get("identical_sass") == audit.get("functions_original")
            and audit.get("identical_resources") == audit.get("functions_original")
        )
        coverage.append(
            {
                "repo": repo,
                "version": entry["version"],
                "arch": entry["arch"],
                "source": name,
                "aggregate": bool(aggregate),
                "constituents": len(constituents),
                "planned": all(planned),
                "compiled": all(compiled),
                "runtime_cases": sum(tested[repo, child] for child in constituents),
                "runtime_audit_object": runtime_object,
                "sass_functions": audit.get("functions_original", ""),
                "sass_and_resources_equal": bool(same_sass) if audit else "",
                "native_target": native_target,
                "native_sass_and_resources_equal": bool(native_equal)
                if native_audit and not native_audit.get("error")
                else "",
                "native_compile_error": native_audit.get("error", ""),
                "status": "aggregate"
                if aggregate
                else "verified"
                if all(compiled) and tested[repo, name] and same_sass
                else "runtime_verified_sass_changed"
                if all(compiled) and tested[repo, name] and audit and not same_sass
                else "pending"
                if all(planned)
                else "native_verified"
                if native_equal
                else "native_sass_changed"
                if native_audit and not native_audit.get("error")
                else "other_architecture"
                if entry["version"] == "fa3" and entry["arch"] != "sm90"
                else "unplanned",
            }
        )
    write_csv("coverage.csv", coverage, list(coverage[0]))
    audit_rows = [
        {
            **r,
            "changed_symbols": len(r.get("changed_symbols", [])),
            "missing_symbols": len(r.get("missing_symbols", [])),
            "new_symbols": len(r.get("new_symbols", [])),
        }
        for r in audits.values()
    ]
    if audit_rows:
        fields = sorted({k for row in audit_rows for k in row})
        write_csv("sass.csv", sorted(audit_rows, key=lambda row: (row["repo"], row["object"])), fields)
    native_rows = [
        {
            **r,
            "changed_symbols": len(r.get("changed_symbols", [])),
            "missing_symbols": len(r.get("missing_symbols", [])),
            "new_symbols": len(r.get("new_symbols", [])),
        }
        for r in native.values()
    ]
    if native_rows:
        write_csv(
            "native_sass.csv",
            sorted(native_rows, key=lambda row: (row["repo"], row["source"])),
            sorted({k for row in native_rows for k in row}),
        )
    changes = [r["time_change_percent"] for r in timed if "time_change_percent" in r]
    summary = {
        "source_files": sum(len(x["files"]) for x in read_json("source_inventory.json")["repositories"]),
        "explicit_instantiation_files": len(inventory),
        "workloads": len(shapes),
        "case_routes": len(routes),
        "distinct_library_pairs": len(route_keys),
        "compiled_library_pairs": len(passed_routes),
        "failed_build_sides": sum(
            r["status"] == "fail" for (repo, key, _), r in status.items() if (repo, key) in route_keys
        ),
        "correct_case_routes": len(timed),
        "failed_case_routes": sum(
            not x.get("correct") for identity, x in benchmarks.items() if identity in case_identities
        ),
        "full_profile_failed_cases_replaced": len(superseded_failures),
        "bit_equal_case_routes": sum(x.get("bit_equal", False) for x in timed),
        "append_cache_verified": sum(bool(x.get("cache_equal")) and all(x["cache_equal"]) for x in timed),
        "vllm_package_case_routes": sum(x["key"].endswith("-vllm-package") for x in timed),
        "vcolmajor_compat_case_routes": sum(x["key"].endswith("-vcolmajor") for x in timed),
        "selected_mha_case_routes": sum(x["key"].endswith("-selected-mha") for x in timed),
        "identical_kernel_traces": sum(
            bool(x["baseline"] and x["styled"] and x["baseline"] == x["styled"]) for x in traces.values()
        ),
        "sass_objects": len(audits),
        "sass_functions": sum(x.get("functions_original", 0) for x in audits.values()),
        "identical_sass_functions": sum(x.get("identical_sass", 0) for x in audits.values()),
        "identical_resource_functions": sum(x.get("identical_resources", 0) for x in audits.values()),
        "planned_sass_objects": len(planned_audits),
        "audited_planned_sass_objects": sum(key in audits for key in planned_audits),
        "planned_sass_functions": sum(
            audits.get(key, {}).get("functions_original", 0) for key in planned_audits
        ),
        "planned_identical_sass_functions": sum(
            audits.get(key, {}).get("identical_sass", 0) for key in planned_audits
        ),
        "planned_identical_resource_functions": sum(
            audits.get(key, {}).get("identical_resources", 0) for key in planned_audits
        ),
        "native_compile_pairs": len(native),
        "native_compile_failures": sum(bool(r.get("error")) for r in native.values()),
        "native_sass_functions": sum(x.get("functions_original", 0) for x in native.values()),
        "native_identical_sass_functions": sum(x.get("identical_sass", 0) for x in native.values()),
        "native_identical_resource_functions": sum(x.get("identical_resources", 0) for x in native.values()),
        "concrete_hopper_sources": sum(
            not row["aggregate"] and row["version"] == "fa3" and row["arch"] == "sm90" for row in coverage
        ),
        "verified_concrete_hopper_sources": sum(
            row["status"] in ("verified", "runtime_verified_sass_changed")
            and row["version"] == "fa3"
            and row["arch"] == "sm90"
            for row in coverage
        ),
        "concrete_fa2_sources": sum(not row["aggregate"] and row["version"] == "fa2" for row in coverage),
        "verified_concrete_fa2_sources": sum(
            row["status"] in ("verified", "runtime_verified_sass_changed") and row["version"] == "fa2"
            for row in coverage
        ),
        "runtime_verified_sources_with_sass_changes": sum(
            row["status"] == "runtime_verified_sass_changed" for row in coverage
        ),
    }
    if changes:
        summary["time_change_percent"] = {
            "min": min(changes),
            "median": statistics.median(changes),
            "max": max(changes),
            "within_3_percent": sum(abs(x) <= 3 for x in changes),
        }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
