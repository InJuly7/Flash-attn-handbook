"""Make physical and logical copy coordinates explicit in the pinned CuTe source."""

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2] / "cutlass-cute/industrial"
# Match the compact predicate loops shared by FA2/FA3. The coordinate is a logical
# column from the identity partition, not the swizzled byte offset.
predicate = re.compile(
    r"(?m)^(?P<indent>\s*)for \(int k = 0; k < (?P<bound>size(?:<1>)?\([^\n]+?\)); \+\+k\) \{ (?P<dest>\w+\([^\n]+?\)) = get<1>\((?P<coord>ld_gmem_(?P<matrix>q|k|v|kv)_coord\([^\n]+?\))\) < (?P<limit>[^;]+); \}"
)


def normalize_tree(destination):
    for repo in ("vllm", "sglang"):
        root = destination / repo
        for path in [
            *root.glob("hopper/*.h"),
            *root.glob("hopper/*.hpp"),
            *root.glob("csrc/flash_attn/src/*.h"),
        ]:
            text = path.read_text()

            def column(m):
                indent = m["indent"]
                matrix = m["matrix"]
                return f"{indent}for (int k = 0; k < {m['bound']}; ++k) {{\n{indent}    const int ld_gmem_{matrix}_c = get<1>({m['coord']});\n{indent}    {m['dest']} = ld_gmem_{matrix}_c < {m['limit']};\n{indent}}}"

            text = predicate.sub(column, text)
            # Narrow explicit GMem O writeback coordinates where an identity tensor is already available.
            text = re.sub(
                r"(?m)^(\s*)const int row = get<0>\(st_gmem_o_coord\(0, m, 0\)\);\n(\s*if \(row < [^\n]+?)\bget<1>\(st_gmem_o_coord\(0, m, 0\)\) == 0\) \{ gmem_lse_tile\(row\)",
                lambda m: f"{m[1]}const int st_gmem_o_r = get<0>(st_gmem_o_coord(0, m, 0));\n{m[1]}const int st_gmem_o_c = get<1>(st_gmem_o_coord(0, m, 0));\n"
                + m[2].replace("if (row <", "if (st_gmem_o_r <")
                + "st_gmem_o_c == 0) { gmem_lse_tile(st_gmem_o_r)",
                text,
            )
            # Explicit per-thread row and column loop counts in both common copy functions.
            if path.name == "utils.h":
                marker = r"(?m)^(\s*)#pragma unroll\n\s*for \(int m = 0; m < size<1>\(S\); \+\+m\) \{"

                def counts(m):
                    i = m[1]
                    return f"{i}// S/D 已由当前线程的 tiled copy partition 得到.\n{i}// 每个线程每条 copy atom 搬运 size<0>(S) 个元素, 共 elems_r * elems_c 个 atom.\n{i}const int elems_r = size<1>(S);\n{i}const int elems_c = size<2>(S);\n{i}#pragma unroll\n{i}for (int m = 0; m < elems_r; ++m) {{"

                # The generic copy and copy_w_min_idx have identical per-thread partition conventions.
                pieces = []
                last = 0
                for match in re.finditer(marker, text):
                    start = match.start()
                    stop = text.find("\n}", match.end())
                    if stop < 0:
                        continue
                    body = text[match.end() : stop]
                    if "identity_MN" not in body:
                        continue
                    body = re.sub(
                        r"(?m)^(\s*)for \(int k = 0; k < size<2>\(S\); \+\+k\)",
                        r"\1for (int k = 0; k < elems_c; ++k)",
                        body,
                    )
                    # Keep Is_even_MN short-circuit optimization; named row coordinate is introduced only where used.
                    body = body.replace(
                        "bool predicate_mn = Is_even_MN || get<0>(identity_MN(_0{}, m, _0{})) < max_MN;",
                        "const int copy_r = get<0>(identity_MN(_0{}, m, _0{}));\n        bool predicate_mn = Is_even_MN || copy_r < max_MN;",
                    )
                    body = body.replace(
                        "if (Is_even_MN || get<0>(identity_MN(0, m, 0)) < max_MN) {",
                        "const int copy_r = get<0>(identity_MN(0, m, 0));\n        if (Is_even_MN || copy_r < max_MN) {",
                        1,
                    )
                    body = body.replace(
                        "if (get<0>(identity_MN(0, m, 0)) >= min_MN && get<0>(identity_MN(0, m, 0)) < max_MN) {",
                        "const int copy_r = get<0>(identity_MN(0, m, 0));\n        if (copy_r >= min_MN && copy_r < max_MN) {",
                        1,
                    )
                    pieces.append(text[last:start] + counts(match) + body)
                    last = stop
                if pieces:
                    text = "".join(pieces) + text[last:]
            # Explicit copy-vector offsets in the PagedKV manager. Element row/column
            # are from identity partitions; byte address is resolved later through page table.
            if path.name == "paged_kv.h":
                for mat in ("k", "v"):
                    old = (
                        f"int const ki = get<1>(ld_gmem_{mat}_coord(_0{{}}, _0{{}}, k)) / kGmemElemsPerLoad;"
                    )
                    new = f"const int ld_gmem_{mat}_c = get<1>(ld_gmem_{mat}_coord(_0{{}}, _0{{}}, k));\n                    const int ki = ld_gmem_{mat}_c / kGmemElemsPerLoad;"
                    text = text.replace(old, new)
                text = text.replace(
                    "int const row_idx = n_block * kBlockN + row;",
                    "const int ld_gmem_kv_r = n_block * kBlockN + row;",
                )
                # Only rename within the load_page_table body; many unrelated functions also use row_idx.
                start = text.find("void load_page_table(")
                end = text.find("void load_page_table_TMA", start)
                if start >= 0 and end > start:
                    section = text[start:end]
                    section = re.sub(r"\brow_idx\b", "ld_gmem_kv_r", section)
                    text = text[:start] + section + text[end:]
            path.write_text(text)


if __name__ == "__main__":
    normalize_tree(ROOT)
