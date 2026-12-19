import json
from pathlib import Path

p = Path("CartPole_DQN_Analysis.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))

print("Notebook format:", nb["nbformat"])
print("Total cells:", len(nb["cells"]))

errors = []
for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] == "code":
        try:
            compile("".join(cell["source"]), f"cell_{i}", "exec")
        except SyntaxError as e:
            errors.append((i, str(e)))

if errors:
    for error in errors:
        print("CELL ERROR:", error)
    raise SystemExit(1)

print("Code cell syntax: PASSED")
print("Notebook JSON: PASSED")
