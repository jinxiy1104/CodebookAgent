"""MATH dataset processing + a symbolic-equivalence answer checker.

The gsm8k numeric checker undercounts MATH because many answers are LaTeX
expressions (fractions, roots, pi, tuples) that are correct but not
string-identical to the gold. `math_check_correctness` normalizes both sides,
then tries (1) normalized string equality, (2) numeric equality, (3) sympy
symbolic equality — matching the standard MATH evaluation more closely.
"""
import re
from benchmarks.gsm8k_dataset import _strip_string

try:
    from sympy import simplify
    from sympy.parsing.sympy_parser import parse_expr
    _HAS_SYMPY = True
except Exception:  # sympy optional; fall back to string/numeric checks
    _HAS_SYMPY = False


def _last_boxed(s):
    """Extract the content of the last \\boxed{...} in a string (brace-matched)."""
    i = s.rfind('\\boxed')
    if i < 0:
        i = s.rfind('boxed')
    if i < 0:
        return None
    j = s.find('{', i)
    if j < 0:
        return None
    stack, out = 0, ''
    for c in s[j:]:
        if c == '{':
            stack += 1
            if stack > 1:
                out += c
        elif c == '}':
            stack -= 1
            if stack == 0:
                break
            out += c
        else:
            out += c
    return out.strip()


def math_data_process(dataset):
    """Rows are already gsm8k-formatted ({question, answer=...\\n#### <gold>}).
    Extract task + gold answer (the boxed content stored after '#### ')."""
    out = []
    for data in dataset:
        raw = data["answer"]
        gold = raw.split("\n####")[-1].strip()
        out.append({"task": data["question"], "answer": gold})
    return out


def math_get_predict(response):
    """Extract the model's final answer from its full response."""
    if not response:
        return ''
    b = _last_boxed(response)
    if b:
        return b
    m = re.search(r'answer is[:\s\$]*(.+?)[\.\n\$]', response, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    nums = re.findall(r'-?\d+\.?\d*', response)
    return nums[-1] if nums else ''


def _latex_to_expr(s):
    s = s.replace('\\left', '').replace('\\right', '').replace('\\!', '').replace('\\,', '')
    s = re.sub(r'\\d?frac\{([^{}]+)\}\{([^{}]+)\}', r'((\1)/(\2))', s)
    s = re.sub(r'\\d?frac(\d)(\d)', r'((\1)/(\2))', s)
    s = s.replace('\\pi', 'pi').replace('\\cdot', '*').replace('\\times', '*')
    s = s.replace('^', '**').replace('\\sqrt', 'sqrt').replace('{', '(').replace('}', ')')
    s = s.replace('%', '').replace('\\$', '').replace('$', '').replace('\\', '')
    return s.strip()


def math_check_correctness(predict, true_answer):
    """True if the predicted answer is equivalent to the gold answer."""
    if not predict:
        return False
    p, g = str(predict).strip(), str(true_answer).strip()
    if _strip_string(p) == _strip_string(g):
        return True
    try:
        if abs(float(p) - float(g)) < 1e-6:
            return True
    except (ValueError, TypeError):
        pass
    if _HAS_SYMPY:
        try:
            if simplify(parse_expr(_latex_to_expr(p)) - parse_expr(_latex_to_expr(g))) == 0:
                return True
        except Exception:
            pass
    return False
