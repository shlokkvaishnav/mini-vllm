"""Frozen MATH grader, copied unchanged from ../g0_ranking_feasibility/analyze_g0.py (lines 19-66)."""
import re

def last_boxed(s):
    i = s.rfind("\\boxed")
    if i < 0:
        return None
    j = s.find("{", i)
    if j < 0:
        return None
    d, k = 0, j
    while k < len(s):
        if s[k] == "{": d += 1
        elif s[k] == "}":
            d -= 1
            if d == 0:
                return s[j + 1:k]
        k += 1
    return None

def norm(x):
    x = x.strip()
    x = re.sub(r"\\text\{([^}]*)\}", r"\1", x)
    for a, b in [("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"), ("\\left", ""), ("\\right", ""),
                 ("\\!", ""), ("\\,", ""), ("\\;", ""), ("\\ ", ""), ("^\\circ", ""), ("^{\\circ}", ""),
                 ("\\%", ""), ("%", ""), ("\\$", ""), ("$", ""), (" ", "")]:
        x = x.replace(a, b)
    return x.rstrip(".")

def num(x):
    try:
        return float(x.replace(",", ""))
    except Exception:
        return None

def correct(output, ref, gsm):
    cand = last_boxed(output)
    if cand is None:
        return False
    if gsm:
        ref = ref.split("####")[-1]
    c, r = norm(cand), norm(ref)
    if c == r:
        return True
    rn = num(r)
    if rn is not None:
        cn = num(c)
        if cn is None:
            m = re.findall(r"-?\d[\d,]*\.?\d*", c)
            cn = num(m[-1]) if m else None
        return cn is not None and abs(cn - rn) < 1e-6
