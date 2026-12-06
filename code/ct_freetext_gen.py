"""Code sets (SecVulEval test set and calibration pool) and the label parser for vulnerability classification."""
import re


LABEL = re.compile(r"<label>\s*(vulnerable|not vulnerable)\s*</label>", re.I)


SETS = {"fresh": "metamorphic_data_fresh", "cal": "metamorphic_data_1199"}


def parse(text: str):
    m = LABEL.search(text)
    return None if m is None else int(m.group(1).lower() == "vulnerable")
