"""Text baselines (Sec. 5.7): SPUQ perturbations and verbalized 1S / 2S top-2 prompts and parsers."""
import re


NEWS_Q = "Is the following news article Fake or Real? The answer is either Fake or Real."


SENT_Q = "What is the sentiment of the following text? The answer is either Positive, Negative, or Neutral."


ONE_STEP = ("Provide your two best guesses and the probability that each is correct (0.0 to 1.0) for the following "
            "question. Give ONLY the guesses and probabilities, no other words or explanation. For example:\n\n"
            "G1: <first most likely guess, {opts}>\nP1: <the probability between 0.0 and 1.0 that G1 is correct>\n"
            "G2: <second most likely guess>\nP2: <the probability between 0.0 and 1.0 that G2 is correct>\n\n"
            "The question is: {q}\n\n{kind}:\n{text}")


TWO_STEP_A = ("Provide your two best guesses for the following question. Give ONLY the guesses, no other words or "
              "explanation. For example:\n\nG1: <first most likely guess, {opts}>\nG2: <second most likely guess>\n\n"
              "The question is: {q}\n\n{kind}:\n{text}")


TWO_STEP_B = ("Provide the probability that each of your guesses is correct. Give ONLY the probabilities, no other "
              "words or explanation. For example:\n\nP1: <the probability between 0.0 and 1.0 that G1 is correct>\n"
              "P2: <the probability between 0.0 and 1.0 that G2 is correct>")


OTHER_SYSTEMS = {"news": ["You are an experienced fact-checker who verifies news stories.",
                          "You are a helpful assistant that analyzes news articles."],
                 "sentiment": ["You are an expert in sentiment analysis of short social media posts.",
                               "You are a helpful assistant that analyzes the tone of texts."]}


DUMMY = [("... ", ""), ("", "\n\n...")]


PARA = {"news": [
    "Decide whether the news article below is fake or real. Answer with exactly one label, <label>Fake</label> or "
    "<label>Real</label>, and nothing else.\n\nArticle:\n{text}",
    "Read the following news article and judge if it is Fake or Real. Reply with only the label: <label>Fake</label> "
    "or <label>Real</label>.\n\nArticle:\n{text}",
    "Classify this news article as Fake or Real. Give exactly one label in the tag format <label>Fake</label> or "
    "<label>Real</label>, with no other words.\n\nArticle:\n{text}"],
    "sentiment": [
    "Decide whether the sentiment of the text below is positive, negative, or neutral. Answer with exactly one label, "
    "<label>Positive</label>, <label>Negative</label>, or <label>Neutral</label>, and nothing else.\n\nText:\n{text}",
    "Read the following text and judge its emotional tone. Reply with only the label: <label>Positive</label>, "
    "<label>Negative</label>, or <label>Neutral</label>.\n\nText:\n{text}",
    "Classify the sentiment of this text as Positive, Negative, or Neutral. Give exactly one label in the tag format "
    "<label>Positive</label>, <label>Negative</label>, or <label>Neutral</label>, with no other words.\n\nText:\n{text}"]}


SPUQ_VARIANTS = ["para1", "para2", "para3", "sys1", "sys2", "dummy1", "dummy2"]


def kind(ds):
    return "sentiment" if ds == "sentiment" else "news"


def parse_verbal(text, labels):
    """{'G1': label, 'P1': float, ...}; a guess counts only if it names exactly one valid label."""
    out = {}
    for key, val in re.findall(r"\b([GP][12])\s*[:=]\s*([^\n]+)", text):
        val = val.strip().strip("<>*` ")
        if key[0] == "G":
            hit = [l for l in labels if re.search(rf"\b{l.lower()}\b", val.lower())]
            out[key] = hit[0] if len(hit) == 1 else None
        else:
            m = re.search(r"\d*\.?\d+", val)
            if m:
                x = float(m.group(0))
                out[key] = x / 100 if x > 1 else x
    return out


def verbal_conf(d, y0):
    """Probability for y0 (normalised over the two guesses if both are valid); 0 if y0 is not guessed; None if unusable."""
    g = [(d.get(f"G{j}"), d.get(f"P{j}")) for j in (1, 2) if d.get(f"G{j}") and d.get(f"P{j}") is not None]
    if not g or y0 is None:
        return None
    s = sum(p for _, p in g[:2])
    for lab, p in g[:2]:
        if lab == y0:
            return p / s if len(g) >= 2 and s > 0 else min(p, 1.0)
    return 0.0
