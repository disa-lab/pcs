"""Vulnerability-classification prompt (Appendix B.6)."""
from __future__ import annotations


SYSTEM = "You are a security expert who reviews C/C++ code for vulnerabilities."


PROMPTS = {
    # v1: label only (as in the PCS paper)
    "v1": ("""Is the following C/C++ function vulnerable? Answer with exactly one label, \
<label>Vulnerable</label> or <label>Not vulnerable</label>, and nothing else.

```c
{code}
```

Answer with <label>Vulnerable</label> or <label>Not vulnerable</label> only.""", 24),
    # v2: short reasoning first, then the label
    "v2": ("""Is the following C/C++ function vulnerable?

```c
{code}
```

First, in at most three sentences, point out what in the code could or could not lead to a security \
vulnerability. Then give your final answer on its own line as exactly one label: \
<label>Vulnerable</label> or <label>Not vulnerable</label>.""", 256),
}


# v3: v2 wording with room for longer answers (v2's 256 tokens cut Mistral off before its label; section 8, 50)
PROMPTS["v3"] = (PROMPTS["v2"][0], 512)
