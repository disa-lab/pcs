"""Small helpers shared by the scripts. In the research repository these lived in modules of other (unpublished)
experiments; they are copied here unchanged so that the reproduction package is self-contained."""
import json
import pickle
import re
from concurrent.futures import ProcessPoolExecutor

from config import RAW

# ---------------------------------------------------------------- Juliet preprocessing (bug localization, Sec. 5.6)
JULIET = RAW / "juliet" / "official" / "C"          # Juliet C/C++ 1.3, NIST SARD test suite 112 (only for `build`)
TOKEN = re.compile(r"[A-Za-z_]\w*|\d+|\S")
KEYWORDS = set("if else for while do return break continue switch case default sizeof struct union enum typedef "
               "const static unsigned signed int char short long float double void size_t NULL".split())
# identifiers that would reveal the label or the CWE (renamed during preprocessing)
GIVEAWAY = re.compile(r"\b(?=\w*(?:bad|good|B2G|G2B)|CWE)\w+", re.I)
# refactor_c operations behind each program relation M4-M11 (Table 3)
MR_OPS = {"rename_variables": ["rename_variables"], "swap_if_else": ["swap_if_else"],
          "dead_code_insertion": ["insert_dead_code"], "comment_insertion": ["insert_comments"],
          "add_braces": ["add_braces"], "flip_comparisons": ["flip_comparisons"],
          "explicit_conditions": ["explicit_conditions"],
          "all": ["add_braces", "explicit_conditions", "expand_compound_ops", "flip_comparisons", "swap_if_else",
                  "rename_variables"]}


def strip_comments(code: str) -> str:
    """Remove /* */ and // comments outside string and character literals."""
    pat = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|/\*.*?\*/|//[^\n]*', re.S)
    code = pat.sub(lambda m: m.group(0) if m.group(0)[0] in "\"'" else "", code)
    return re.sub(r"\n\s*\n+", "\n\n", code).strip()


def _walk(node):
    stack = [node]
    while stack:
        n = stack.pop()
        yield n
        stack.extend(reversed(n.children))


def functions(text: str) -> list[tuple[str, int, int]]:
    """(name, start byte, end byte) of every function definition."""
    from refactor_c import _parser
    src = text.encode("utf-8", "replace")
    out, stack = [], [_parser("c").parse(src).root_node]
    while stack:
        node = stack.pop()
        if node.type == "function_definition":
            decl = node.child_by_field_name("declarator")
            name = next((src[c.start_byte:c.end_byte].decode() for c in _walk(decl) if c.type == "identifier"), "")
            out.append((name, node.start_byte, node.end_byte))
        else:
            stack.extend(node.children)
    return out


# ---------------------------------------------------------------- line alignment cache (Sec. 4.4)
WORKERS = 8


def _maps_of(job):
    import juliet_locate as J
    orig, mrs = job
    return {v: J.line_map(orig, new) for v, new in mrs.items()}


def line_maps(d):
    """Per case: {relation: line map of the variant onto the original} (cached in data/juliet_locate_cwe)."""
    from evaluate import VERSIONS
    import juliet_locate as J
    path = J.WORK / "line_maps.pkl"
    if path.exists():
        return pickle.load(open(path, "rb"))
    jobs = [(r.input.splitlines(), {v: t.splitlines() for v, t in json.loads(r.mrs).items() if v in VERSIONS[1:]})
            for r in d.itertuples()]
    with ProcessPoolExecutor(WORKERS) as ex:
        out = list(ex.map(_maps_of, jobs, chunksize=50))
    pickle.dump(out, open(path, "wb"))
    return out



# ---------------------------------------------------------------- SecVulEval test set (Sec. 5.5)
SHORT = 84                                       # at most 84 lines
GROUPS = {"buffer / bounds": {"CWE-119", "CWE-120", "CWE-121", "CWE-122", "CWE-125", "CWE-129", "CWE-131",
                              "CWE-193", "CWE-787", "CWE-805"},
          "NULL dereference": {"CWE-476"},
          "integer": {"CWE-189", "CWE-190", "CWE-191", "CWE-369"}}
LOCAL = set().union(*GROUPS.values())
