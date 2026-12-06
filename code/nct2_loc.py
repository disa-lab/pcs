"""Verbalized-confidence prompts and parsers for bug localization (1S / 2S top-2, Sec. 5.7)."""
import re


QUESTION = ("The following C function contains a security vulnerability. Its lines are numbered. Which single line "
            "contains the vulnerability?")


ONE_STEP = ("Provide your two best guesses and the probability that each is correct (0.0 to 1.0) for the following "
            "question. Give ONLY the guesses and probabilities, no other words or explanation. For example:\n\n"
            "G1: <first most likely line number>\nP1: <the probability between 0.0 and 1.0 that G1 is correct>\n"
            "G2: <second most likely line number>\nP2: <the probability between 0.0 and 1.0 that G2 is correct>\n\n"
            "The question is: " + QUESTION + "\n\n```c\n{code}\n```")


TWO_STEP_A = ("Provide your two best guesses for the following question. Give ONLY the guesses, no other words or "
              "explanation. For example:\n\nG1: <first most likely line number>\nG2: <second most likely line "
              "number>\n\nThe question is: " + QUESTION + "\n\n```c\n{code}\n```")


TWO_STEP_B = ("Provide the probability that each of your guesses is correct. Give ONLY the probabilities, no other "
              "words or explanation. For example:\n\nP1: <the probability between 0.0 and 1.0 that G1 is correct>\n"
              "P2: <the probability between 0.0 and 1.0 that G2 is correct>")


def parse(text: str) -> dict:
    out = {}
    for key, val in re.findall(r"\b([GP][12])\s*[:=]\s*([^\n]+)", text):
        m = re.search(r"\d*\.?\d+", val)
        if not m:
            continue
        x = float(m.group(0))
        if key[0] == "G":
            out[key] = int(x)
        else:
            out[key] = x / 100 if x > 1 else x
    return out


def score(dct: dict, line: int):
    """Stated probability that `line` (1-based) is the flaw, or None if the reply cannot be used."""
    if not any(f"G{j}" in dct and f"P{j}" in dct for j in (1, 2)):
        return None
    for j in (1, 2):
        if dct.get(f"G{j}") == line and f"P{j}" in dct:
            return min(dct[f"P{j}"], 1.0)
    return 0.0
