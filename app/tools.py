"""Calculation tools: SymPy (mathematics), RDKit + PubChem (chemistry)."""
import json
import re

import requests

UA = {"User-Agent": "LabAI/0.2"}


# ---------- mathematics ----------
# sympify runs the text through eval(); the expression comes from the LLM planner (i.e. indirectly from
# the question or from paper text). Two layers:
# 1) safe_expr: a syntax tree of only numbers, names, operators and calls of functions from SAFE_FUNCS
#    (no attributes, subscripts, strings, lambdas, underscore names) - blocks code execution;
# 2) evaluation in a separate process with time and memory limits - 9**9**9 or 9**Abs(9**9) does not hang
#    the service (the shape of the tree cannot bound the cost of sympy computations).
SAFE_FUNCS = {"sin", "cos", "tan", "cot", "sec", "csc", "asin", "acos", "atan", "atan2",
              "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "exp", "log", "ln", "sqrt",
              "cbrt", "root", "Abs", "abs", "sign", "floor", "ceiling", "Min", "Max",
              "erf", "erfc", "Rational", "re", "im", "conjugate"}
MAX_EXPR = 400
CALC_TIMEOUT = 20                     # seconds, including process start-up and the sympy import
CALC_MEM = 2 * 1024 ** 3              # bytes of data memory for the computing process


def safe_expr(txt):
    """Raises ValueError/SyntaxError when the expression contains anything beyond symbolic arithmetic."""
    import ast
    if len(txt) > MAX_EXPR:
        raise ValueError(f"expression longer than {MAX_EXPR} characters")
    tree = ast.parse(txt.strip(), mode="eval")
    ok = (ast.Expression, ast.Load, ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub, ast.Mult, ast.Div,
          ast.Pow, ast.Mod, ast.USub, ast.UAdd)
    for n in ast.walk(tree):
        if isinstance(n, ok):
            continue
        if isinstance(n, ast.Constant) and type(n.value) in (int, float, complex):
            continue
        if isinstance(n, ast.Name) and not n.id.startswith("_"):
            continue
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in SAFE_FUNCS
                and not n.keywords):
            continue
        raise ValueError(f"disallowed expression element: {type(n).__name__}")
    return txt


def _sympy_calc_local(expression, task="auto", variable="x"):
    """The actual computation - called in a child process by sympy_calc."""
    import sympy as sp
    x = sp.Symbol(variable)
    local = {variable: x, "e": sp.E, "pi": sp.pi, "I": sp.I, "oo": sp.oo}
    expr_txt = expression
    try:
        if task in ("solve", "auto") and "=" in expr_txt:
            left, right = expr_txt.split("=", 1)
            eq = sp.Eq(sp.sympify(left, locals=local), sp.sympify(right, locals=local))
            sol = sp.solve(eq, x)
            return {"task": "solve equation", "result": [str(s) for s in sol],
                    "result_num": [str(sp.N(s, 8)) for s in sol]}
        expr = sp.sympify(expr_txt, locals=local)
        if task == "diff":
            return {"task": "derivative", "result": str(sp.diff(expr, x))}
        if task == "integrate":
            return {"task": "integral", "result": str(sp.integrate(expr, x))}
        if task == "simplify":
            return {"task": "simplification", "result": str(sp.simplify(expr))}
        simplified = sp.simplify(expr)
        out = {"task": "evaluation", "result": str(simplified)}
        if not simplified.free_symbols:
            out["result_num"] = str(sp.N(simplified, 10))
        return out
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


_CHILD = """
import json, resource, sys
lim = int(sys.argv[2])
resource.setrlimit(resource.RLIMIT_DATA, (lim, lim))
sys.path.insert(0, sys.argv[1])
import tools
print(json.dumps(tools._sympy_calc_local(**json.load(sys.stdin)), ensure_ascii=False))
"""


def sympy_calc(expression, task="auto", variable="x"):
    """Evaluates, simplifies, solves, differentiates and integrates symbolic expressions."""
    import subprocess
    import sys
    from pathlib import Path
    variable = str(variable)
    if not re.fullmatch(r"[^\W\d_]\w{0,15}", variable):
        return {"error": f"Disallowed variable name: {variable!r}"}
    expr_txt = str(expression).replace("^", "**")
    try:
        for part in expr_txt.split("=", 1):
            safe_expr(part)
    except (ValueError, SyntaxError) as e:
        return {"error": f"Expression rejected: {e}"}
    try:
        r = subprocess.run([sys.executable, "-c", _CHILD, str(Path(__file__).resolve().parent), str(CALC_MEM)],
                           input=json.dumps({"expression": expr_txt, "task": task, "variable": variable}),
                           capture_output=True, text=True, timeout=CALC_TIMEOUT)
    except subprocess.TimeoutExpired:
        return {"error": f"Calculation aborted after {CALC_TIMEOUT} s (too expensive)."}
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        err = (r.stderr.strip().splitlines() or ["no result"])[-1]
        return {"error": f"Calculation failed: {err[:200]}"}


# ---------- chemistry ----------
def molecule_info(smiles_or_name):
    """Molecule properties: mass, logP, HBD/HBA, TPSA, Lipinski's rule."""
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors
        RDLogger.DisableLog("rdApp.*")
    except ImportError:
        return {"error": "RDKit is not installed (pip install rdkit)"}
    smiles, name = smiles_or_name.strip(), None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:                                   # not SMILES -> look up by name in PubChem
        found = pubchem_lookup(smiles_or_name)
        if "error" in found:
            return found
        name, smiles = found.get("name"), found.get("smiles", "")
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        if mol is None:
            return {"error": f"Molecule not recognised: {smiles_or_name}"}
    mw = Descriptors.MolWt(mol)
    logp = Crippen.MolLogP(mol)
    hbd = rdMolDescriptors.CalcNumHBD(mol)
    hba = rdMolDescriptors.CalcNumHBA(mol)
    violations = sum([mw > 500, logp > 5, hbd > 5, hba > 10])
    return {"name": name or smiles_or_name, "smiles": Chem.MolToSmiles(mol),
            "formula": rdMolDescriptors.CalcMolFormula(mol),
            "molar_mass": round(mw, 2), "logP": round(logp, 2),
            "H_donors": hbd, "H_acceptors": hba,
            "TPSA": round(rdMolDescriptors.CalcTPSA(mol), 1),
            "rotatable_bonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
            "rings": rdMolDescriptors.CalcNumRings(mol),
            "Lipinski_rule": "satisfied" if violations <= 1 else f"violated ({violations} criteria)"}


def pubchem_lookup(name):
    """Compound data from PubChem (by name or SMILES). Robust to field-name changes in the API."""
    base = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound"
    name = (name or "").strip()
    # Polish compound names -> English PubChem names (the name may come from a question typed in Polish)
    pl2en = {"aspiryna": "aspirin", "kwas acetylosalicylowy": "acetylsalicylic acid",  # pl-ok: matches user input
             "kofeina": "caffeine", "paracetamol": "acetaminophen", "ibuprofen": "ibuprofen",  # pl-ok: matches user input
             "metformina": "metformin", "glukoza": "glucose", "etanol": "ethanol",  # pl-ok: matches user input
             "kwas askorbinowy": "ascorbic acid", "witamina c": "ascorbic acid",  # pl-ok: matches user input
             "nikotyna": "nicotine", "morfina": "morphine", "penicylina": "penicillin",  # pl-ok: matches user input
             "mocznik": "urea", "cholesterol": "cholesterol", "kwas mlekowy": "lactic acid"}  # pl-ok: matches user input
    candidates = [name]
    low = name.lower()
    if low in pl2en:
        candidates.insert(0, pl2en[low])
    for props in ("MolecularFormula,MolecularWeight,SMILES,IUPACName,XLogP",
                  "MolecularFormula,MolecularWeight,CanonicalSMILES,IUPACName,XLogP"):
        for cand in candidates:
            for route in ("name", "smiles"):
                try:
                    r = requests.get(
                        f"{base}/{route}/{requests.utils.quote(cand)}/property/{props}/JSON",
                        headers=UA, timeout=20)
                    if r.status_code != 200:
                        continue
                    p = r.json()["PropertyTable"]["Properties"][0]
                    return {"name": p.get("IUPACName") or cand, "cid": p.get("CID"),
                            "formula": p.get("MolecularFormula"),
                            "molar_mass": p.get("MolecularWeight"),
                            "smiles": p.get("SMILES") or p.get("CanonicalSMILES"),
                            "logP": p.get("XLogP"),
                            "source": f"https://pubchem.ncbi.nlm.nih.gov/compound/{p.get('CID')}"}
                except Exception:
                    continue
    return {"error": f"Not found in PubChem: {name}"}


# ---------- tool registry for the model ----------
REGISTRY = {
    "calculate": {
        "fn": sympy_calc,
        "description": "Exact symbolic and numeric calculations: equations, derivatives, integrals, simplification.",
        "args": {"expression": "expression or equation, e.g. 'x**2 - 4 = 0' or 'sin(pi/3)'",
                 "task": "auto | solve | diff | integrate | simplify",
                 "variable": "variable name, default x"},
    },
    "molecule": {
        "fn": molecule_info,
        "description": "Molecule properties (mass, logP, TPSA, Lipinski's rule) from SMILES or a name.",
        "args": {"smiles_or_name": "SMILES or name, e.g. 'CC(=O)Oc1ccccc1C(=O)O' or 'aspirin'"},
    },
    "pubchem": {
        "fn": pubchem_lookup,
        "description": "Chemical compound data from the PubChem database, by name.",
        "args": {"name": "compound name, e.g. 'metformin'"},
    },
}
# tool names used by older versions of the prompt
OLD_NAMES = {"oblicz": "calculate", "czasteczka": "molecule"}  # pl-ok: old tool names accepted from the model


def tools_description():
    lines = []
    for name, t in REGISTRY.items():
        args = ", ".join(f"{k}: {v}" for k, v in t["args"].items())
        lines.append(f"- {name}({args}) — {t['description']}")
    return "\n".join(lines)


def plan_tool(question, llm_call):
    """The model decides whether to use a tool. Returns (name, arguments) or (None, None)."""
    prompt = ("You have these calculation tools available:\n" + tools_description() +
              "\n\nUser question: " + question +
              "\n\nIs one of these tools needed for a correct answer? Use them for mathematical "
              "calculations and molecule data; do not use them for general or literature questions.\n"
              'Reply with JSON only: {"tool": "name or null", "args": {...}}')
    try:
        data = json.loads(llm_call(prompt))
        name = data.get("tool")
        name = OLD_NAMES.get(name, name) if isinstance(name, str) else name
        if name in REGISTRY:
            return name, (data.get("args") or {})
    except Exception:
        pass
    return None, None


def run_tool(name, args):
    t = REGISTRY.get(OLD_NAMES.get(name, name))
    if not t:
        return {"error": f"Unknown tool: {name}"}
    try:
        return t["fn"](**args)
    except TypeError as e:
        return {"error": f"Bad arguments: {e}"}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}