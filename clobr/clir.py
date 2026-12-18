"""ClobrLang (CLIR) v0.4: Homoiconic Postfix/Algebraic Latent Reasoning Bytecode & Deterministic Micro-VM."""
from __future__ import annotations
import ast, math, re
from typing import Any, Dict, List, Tuple

TOKEN_RX = re.compile(r'"[^"]*"|\[[^\]]*\]|[^\s]+')
INLINE_EXPR_RX = re.compile(r"^-?\d+(?:\.\d+)?(?:[\^*+\-/]-?\d+(?:\.\d+)?)+$")

class ClobrVMError(RuntimeError):
    pass

def _ast_to_postfix(node: ast.AST, out: List[str]) -> None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        out.append(str(node.value))
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
        out.append(str(-node.operand.value))
    elif isinstance(node, ast.BinOp):
        _ast_to_postfix(node.left, out)
        _ast_to_postfix(node.right, out)
        op_map = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Pow: "^"}
        tp = type(node.op)
        if tp not in op_map:
            raise ClobrVMError(f"Unsupported inline operator: {tp}")
        out.append(op_map[tp])
    else:
        raise ClobrVMError("Unsupported inline expression AST")

def desugar_inline_math_token(tok: str) -> List[str]:
    """Compile compact inline numeric tokens like '3*6' or '3^2+4^2' into pure postfix CLIR tokens."""
    if not INLINE_EXPR_RX.match(tok):
        return [tok]
    py_expr = tok.replace("^", "**")
    tree = ast.parse(py_expr, mode="eval")
    out: List[str] = []
    _ast_to_postfix(tree.body, out)
    return out


class ClobrVM:
    def __init__(self, max_fuel: int = 50_000) -> None:
        self.max_fuel = max_fuel
        self.reset()

    def reset(self) -> None:
        self.stack: List[Any] = []
        self.env: Dict[str, Any] = {}
        self.funcs: Dict[str, List[str]] = {}
        self.fuel = 0
        self.assertions_passed = 0
        self.emitted: List[Any] = []

    def tokenize(self, src: str) -> List[str]:
        raw_toks = TOKEN_RX.findall(re.sub(r"#[^\n]*", "", src))
        expanded: List[str] = []
        for rt in raw_toks:
            expanded.extend(desugar_inline_math_token(rt))
        return expanded

    def eval(self, src: str) -> Tuple[Any, Dict[str, Any]]:
        toks = self.tokenize(src)
        self._run(toks)
        res = self.emitted[-1] if self.emitted else (self.stack[-1] if self.stack else True)
        return res, {
            "tokens": len(toks),
            "fuel": self.fuel,
            "assertions_passed": self.assertions_passed,
            "emitted": list(self.emitted),
            "stack_tail": list(self.stack[-4:]),
            "env": dict(self.env),
        }

    def _tick(self) -> None:
        self.fuel += 1
        if self.fuel > self.max_fuel:
            raise ClobrVMError(f"Fuel limit {self.max_fuel} exceeded")

    def _run(self, toks: List[str]) -> None:
        i, n = 0, len(toks)
        while i < n:
            self._tick()
            t = toks[i]
            if t == ":fn":
                name = toks[i + 1]
                if toks[i + 2] != "{":
                    raise ClobrVMError("Expected '{' after :fn <name>")
                depth, j, body = 1, i + 3, []
                while j < n and depth > 0:
                    if toks[j] == "{": depth += 1
                    elif toks[j] == "}": depth -= 1
                    if depth > 0: body.append(toks[j])
                    j += 1
                self.funcs[name] = body
                i = j
                continue
            if t.startswith("->") and len(t) > 2:
                self.env[t[2:]] = self.stack.pop()
            elif t.startswith("$") and len(t) > 1:
                if t[1:] not in self.env:
                    raise ClobrVMError(f"Unbound variable {t}")
                self.stack.append(self.env[t[1:]])
            elif t.startswith("[") and t.endswith("]"):
                body = t[1:-1].strip()
                self.stack.append([float(v.strip()) for v in body.split(",") if v.strip()] if body else [])
            elif t in ("+", "-", "*", "/", "^", "==", "~=", "<", ">", "<=", ">=", "min", "max"):
                b, a = self.stack.pop(), self.stack.pop()
                if t == "+": self.stack.append(a + b)
                elif t == "-": self.stack.append(a - b)
                elif t == "*": self.stack.append(a * b)
                elif t == "/": self.stack.append(a / b)
                elif t == "^": self.stack.append(a ** b)
                elif t in ("==", "~="):
                    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                        self.stack.append(math.isclose(float(a), float(b), rel_tol=1e-5, abs_tol=1e-5))
                    else:
                        self.stack.append(a == b)
                elif t == "<": self.stack.append(a < b)
                elif t == ">": self.stack.append(a > b)
                elif t == "<=": self.stack.append(a <= b)
                elif t == ">=": self.stack.append(a >= b)
                elif t == "min": self.stack.append(min(a, b))
                elif t == "max": self.stack.append(max(a, b))
            elif t == "dup": self.stack.append(self.stack[-1])
            elif t == "drop": self.stack.pop()
            elif t == "swap": self.stack[-1], self.stack[-2] = self.stack[-2], self.stack[-1]
            elif t == "abs": self.stack.append(abs(self.stack.pop()))
            elif t == "sqrt": self.stack.append(math.sqrt(self.stack.pop()))
            elif t == "exp": self.stack.append(math.exp(self.stack.pop()))
            elif t == "ln": self.stack.append(math.log(self.stack.pop()))
            elif t == "sum": self.stack.append(sum(self.stack.pop()))
            elif t == "dot":
                b, a = self.stack.pop(), self.stack.pop()
                self.stack.append(sum(x * y for x, y in zip(a, b)))
            elif t == "norm2":
                v = self.stack.pop()
                self.stack.append(math.sqrt(sum(x * x for x in v)))
            elif t == "?assert":
                if not self.stack.pop():
                    raise ClobrVMError("CLIR ?assert invariant violated")
                self.assertions_passed += 1
            elif t == "!emit":
                self.emitted.append(self.stack[-1])
            elif t in self.funcs:
                self._run(self.funcs[t])
            else:
                try:
                    self.stack.append(int(t) if re.fullmatch(r"-?\d+", t) else float(t))
                except ValueError as exc:
                    raise ClobrVMError(f"Unknown CLIR token: {t!r}") from exc
            i += 1
