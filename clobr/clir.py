"""ClobrLang (CLIR): Compact Homoiconic Latent Reasoning Bytecode & Fuel-Bounded Deterministic VM."""
from __future__ import annotations
import math, re
from typing import Any, Dict, List, Tuple

TOKEN_RX = re.compile(r'"[^"]*"|[^\s]+')

class ClobrVMError(RuntimeError):
    pass

class ClobrVM:
    def __init__(self, max_fuel: int = 50_000) -> None:
        self.max_fuel = max_fuel
        self.reset()

    def reset(self) -> None:
        self.stack: List[Any] = []
        self.env: Dict[str, Any] = {}
        self.funcs: Dict[str, List[str]] = {}
        self.fuel = 0
        self.emitted: List[Any] = []

    def tokenize(self, src: str) -> List[str]:
        return TOKEN_RX.findall(re.sub(r"#[^\n]*", "", src))

    def eval(self, src: str) -> Tuple[Any, Dict[str, Any]]:
        toks = self.tokenize(src)
        self._run(toks)
        res = self.stack[-1] if self.stack else None
        return res, {"tokens": len(toks), "fuel": self.fuel, "emitted": list(self.emitted), "env": dict(self.env)}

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
                self.stack.append(self.env[t[1:]])
            elif t.startswith("[") and t.endswith("]"):
                body = t[1:-1].strip()
                self.stack.append([float(v) for v in body.split(",")] if body else [])
            elif t in ("+", "-", "*", "/", "^", "==", "<", ">", "<=", ">=", "min", "max"):
                b, a = self.stack.pop(), self.stack.pop()
                if t == "+": self.stack.append(a + b)
                elif t == "-": self.stack.append(a - b)
                elif t == "*": self.stack.append(a * b)
                elif t == "/": self.stack.append(a / b)
                elif t == "^": self.stack.append(a ** b)
                elif t == "==": self.stack.append(a == b)
                elif t == "<": self.stack.append(a < b)
                elif t == ">": self.stack.append(a > b)
                elif t == "<=": self.stack.append(a <= b)
                elif t == ">=": self.stack.append(a >= b)
                elif t == "min": self.stack.append(min(a, b))
                elif t == "max": self.stack.append(max(a, b))
            elif t == "dup": self.stack.append(self.stack[-1])
            elif t == "swap": self.stack[-1], self.stack[-2] = self.stack[-2], self.stack[-1]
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
