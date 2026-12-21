"""Turn unicode/plain-text math in the markdown reports into GitHub-rendered LaTeX ($...$).  Idempotent."""
import re
import sys
from pathlib import Path

MAP = [("𝓜", r"\mathcal{M}"), ("θ", r"\theta "), ("α", r"\alpha "), ("λ", r"\lambda "), ("Γ", r"\Gamma "), ("Σ", r"\sum "),
       ("≈", r"\approx "), ("≤", r"\leq "), ("≥", r"\geq "), ("≪", r"\ll "), ("≫", r"\gg "), ("∞", r"\infty "), ("∝", r"\propto "),
       ("→", r"\to "), ("·", r"\cdot "), ("×", r"\times "), ("−", "-"), ("≠", r"\neq "), ("ε", r"\epsilon "), ("ρ", r"\rho "),
       ("₁₀", "_{10}"), ("ₙ", "_n"), ("₁", "_1"), ("²", "^2")]
MATH_CH = set("θαλΓΣ≈≤≥≪≫∞∝→·×−≠𝓜√ρε²ₙ₁")


def to_tex(s: str) -> str:
    s = re.sub(r"√\(([^()]*)\)", r"\\sqrt{\1}", s)
    s = re.sub(r"√(\w+(?: \w+)?)", lambda m: r"\sqrt{" + m.group(1) + "}", s)
    for a, b in MAP:
        s = s.replace(a, b)
    s = re.sub(r"\^\(([^()]*)\)", r"^{\1}", s)
    s = re.sub(r"\s+([_^])", r"\1", s)
    s = re.sub(r"\^(\\[A-Za-z]+)", r"^{\1}", s)
    s = re.sub(r"_(?!\{)([A-Za-z0-9]+(?:,[A-Za-z]+)?)", r"_{\1}", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s.replace("%", r"\%")


def is_math_span(code: str) -> bool:
    return any(c in MATH_CH for c in code) or bool(re.search(r"\b[A-Za-z]_[\{A-Za-z0-9θ]|\^\{|\^\(", code)) and not re.search(r"[/.]\w+\.(py|md|yaml|json|png)|--|pip |python", code)


TOKENS = [(r"M_\{θₙ\}", r"M_{\theta_n}"), (r"M_θ", r"M_\theta"), (r"P_θ", r"P_\theta"), (r"X_θ", r"X_\theta"),
          (r"θ_M,max", r"\theta_{M,\max}"), (r"θ_max", r"\theta_{\max}"), (r"θ_n|θₙ", r"\theta_n"),
          (r"I₁₀", r"I_{10}"), (r"W₁", r"W_1"), (r"θ", r"\theta"), (r"α", r"\alpha"), (r"λ", r"\lambda"),
          (r"M/n", r"M/n"), (r"√\(M/n\)", r"\sqrt{M/n}")]


def plain(seg: str) -> str:
    for pat, rep in TOKENS:
        seg = re.sub(pat, lambda m, rep=rep: "$" + rep + "$", seg)
    return seg


def process_text(text: str) -> str:
    out = []
    for i, part in enumerate(re.split(r"(```.*?```)", text, flags=re.S)):
        if i % 2:                                   # fenced code: untouched
            out.append(part); continue
        pieces = re.split(r"(`[^`\n]+`|\$[^$\n]+\$)", part)
        for p in pieces:
            if p.startswith("`") and p.endswith("`") and len(p) > 2:
                inner = p[1:-1]
                out.append("$" + to_tex(inner) + "$" if is_math_span(inner) else p)
            elif p.startswith("$") and p.endswith("$") and len(p) > 2:
                out.append(p)
            else:
                out.append(plain(p))
    # merge directly adjacent math: "$a$$b$" is fine in GitHub; leave
    return "".join(out)


def validate(text: str) -> list:
    from matplotlib.mathtext import MathTextParser
    P = MathTextParser("path"); bad = []
    for m in set(re.findall(r"\$([^$\n]+)\$", text)):
        try:
            P.parse("$" + m + "$")
        except Exception as e:                      # noqa: BLE001
            bad.append((m, str(e)[:60]))
    return bad


if __name__ == "__main__":
    for f in sys.argv[1:]:
        p = Path(f); t = process_text(p.read_text()); p.write_text(t)
        bad = validate(t)
        print(f, "math snippets:", len(set(re.findall(r"\$([^$\n]+)\$", t))), "unparseable:", bad)
