"""Verbalized-confidence prompts and parsers for vulnerability classification (1S / 2S top-2, Sec. 5.7)."""
import re


QUESTION = "Is the following C/C++ function vulnerable? The answer is either Vulnerable or Not vulnerable."


ONE_STEP = ("Provide your two best guesses and the probability that each is correct (0.0 to 1.0) for the following "
            "question. Give ONLY the guesses and probabilities, no other words or explanation. For example:\n\n"
            "G1: <first most likely guess, Vulnerable or Not vulnerable>\nP1: <the probability between 0.0 and 1.0 that "
            "G1 is correct>\nG2: <second most likely guess>\nP2: <the probability between 0.0 and 1.0 that G2 is "
            "correct>\n\nThe question is: " + QUESTION + "\n\n```c\n{code}\n```")


TWO_STEP_A = ("Provide your two best guesses for the following question. Give ONLY the guesses, no other words or "
              "explanation. For example:\n\nG1: <first most likely guess, Vulnerable or Not vulnerable>\nG2: <second "
              "most likely guess>\n\nThe question is: " + QUESTION + "\n\n```c\n{code}\n```")


TWO_STEP_B = ("Provide the probability that each of your guesses is correct. Give ONLY the probabilities, no other "
              "words or explanation. For example:\n\nP1: <the probability between 0.0 and 1.0 that G1 is correct>\n"
              "P2: <the probability between 0.0 and 1.0 that G2 is correct>")


def parse(text: str) -> dict:
    """{'G1': label, 'P1': float, ...} from a G1/P1/G2/P2 reply; labels normalized to V / N."""
    out = {}
    for key, val in re.findall(r"\b([GP][12])\s*[:=]\s*([^\n]+)", text):
        val = val.strip().strip("<>*` ")
        if key[0] == "G":
            v = val.lower()
            out[key] = "N" if ("not" in v or v.startswith("no")) else ("V" if "vulnerable" in v or v.startswith("yes") else None)
        else:
            m = re.search(r"\d*\.?\d+", val)
            if m:
                x = float(m.group(0))
                out[key] = x / 100 if x > 1 else x
    return out


def score(d: dict):
    """Confidence that the function is vulnerable, or None if the reply cannot be used."""
    pv = [d.get(f"P{j}") for j in (1, 2) if d.get(f"G{j}") == "V" and d.get(f"P{j}") is not None]
    pn = [d.get(f"P{j}") for j in (1, 2) if d.get(f"G{j}") == "N" and d.get(f"P{j}") is not None]
    if pv and pn and pv[0] + pn[0] > 0:
        return pv[0] / (pv[0] + pn[0])
    if pv:
        return pv[0]
    if pn:
        return 1 - pn[0]
    return None
