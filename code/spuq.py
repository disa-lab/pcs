"""SPUQ perturbations for the code tasks (Sec. 5.7): paraphrased instructions, alternative system messages, dummy insertions."""



T, N_SAMPLES, N_BOOT = 0.7, 9, 2000


OTHER_SYSTEMS = ["You are an experienced software security auditor specializing in C and C++.",
                 "You are a helpful assistant that analyzes source code for security issues."]


DUMMY = [("... ", ""), ("", "\n\n...")]             # (prefix, suffix) of the user message


CLS_PARA = [
    "Does the following C/C++ function contain a security vulnerability? Answer with exactly one label, "
    "<label>Vulnerable</label> or <label>Not vulnerable</label>, and nothing else.\n\n```c\n{code}\n```\n\n"
    "Answer with <label>Vulnerable</label> or <label>Not vulnerable</label> only.",
    "Review the C/C++ function below and decide whether it is vulnerable. Reply with exactly one label, "
    "<label>Vulnerable</label> or <label>Not vulnerable</label>, and nothing else.\n\n```c\n{code}\n```\n\n"
    "Reply with <label>Vulnerable</label> or <label>Not vulnerable</label> only.",
    "Classify this C/C++ function as vulnerable or not vulnerable. Give exactly one label, "
    "<label>Vulnerable</label> or <label>Not vulnerable</label>, and nothing else.\n\n```c\n{code}\n```\n\n"
    "Give <label>Vulnerable</label> or <label>Not vulnerable</label> only."]


LOC_PARA = [
    "The C function below has a security vulnerability. Its lines are numbered. On which single line is the "
    "vulnerability? Answer with only the line number, in the form <line>N</line>.\n\n```c\n{code}\n```",
    "Find the line with the security vulnerability in the following C function (its lines are numbered). Reply "
    "with only the line number, in the form <line>N</line>.\n\n```c\n{code}\n```",
    "This numbered C function contains one security flaw. Identify the single line where the flaw is. Answer with "
    "only the line number, in the form <line>N</line>.\n\n```c\n{code}\n```"]


PERTURBED = ["original", "para1", "para2", "para3", "sys1", "sys2", "dummy1", "dummy2"]   # + 1 sample = 9 queries


SAMPLES = [f"sample{k}" for k in range(N_SAMPLES)]
