"""Narzedzia obliczeniowe: SymPy (matematyka), RDKit + PubChem (chemia)."""
import json
import re

import requests

UA = {"User-Agent": "LabAI/0.2"}


# ---------- matematyka ----------
def sympy_calc(expression, task="auto", variable="x"):
    """Oblicza, upraszcza, rozwiazuje, rozniczkuje i calkuje wyrazenia symboliczne."""
    import sympy as sp
    x = sp.Symbol(variable)
    local = {variable: x, "e": sp.E, "pi": sp.pi, "I": sp.I, "oo": sp.oo}
    expr_txt = expression.replace("^", "**")
    try:
        if task in ("solve", "auto") and "=" in expr_txt:
            left, right = expr_txt.split("=", 1)
            eq = sp.Eq(sp.sympify(left, locals=local), sp.sympify(right, locals=local))
            sol = sp.solve(eq, x)
            return {"zadanie": "rozwiązanie równania", "wynik": [str(s) for s in sol],
                    "wynik_num": [str(sp.N(s, 8)) for s in sol]}
        expr = sp.sympify(expr_txt, locals=local)
        if task == "diff":
            return {"zadanie": "pochodna", "wynik": str(sp.diff(expr, x))}
        if task == "integrate":
            return {"zadanie": "całka", "wynik": str(sp.integrate(expr, x))}
        if task == "simplify":
            return {"zadanie": "uproszczenie", "wynik": str(sp.simplify(expr))}
        simplified = sp.simplify(expr)
        out = {"zadanie": "obliczenie", "wynik": str(simplified)}
        if not simplified.free_symbols:
            out["wynik_num"] = str(sp.N(simplified, 10))
        return out
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


# ---------- chemia ----------
def molecule_info(smiles_or_name):
    """Wlasciwosci czasteczki: masa, logP, HBD/HBA, TPSA, regula Lipinskiego."""
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors
        RDLogger.DisableLog("rdApp.*")
    except ImportError:
        return {"error": "RDKit nie jest zainstalowany (pip install rdkit)"}
    smiles, name = smiles_or_name.strip(), None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:                                   # nie SMILES -> szukaj po nazwie w PubChem
        found = pubchem_lookup(smiles_or_name)
        if "error" in found:
            return found
        name, smiles = found.get("nazwa"), found.get("smiles", "")
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        if mol is None:
            return {"error": f"Nie rozpoznano cząsteczki: {smiles_or_name}"}
    mw = Descriptors.MolWt(mol)
    logp = Crippen.MolLogP(mol)
    hbd = rdMolDescriptors.CalcNumHBD(mol)
    hba = rdMolDescriptors.CalcNumHBA(mol)
    violations = sum([mw > 500, logp > 5, hbd > 5, hba > 10])
    return {"nazwa": name or smiles_or_name, "smiles": Chem.MolToSmiles(mol),
            "wzór": rdMolDescriptors.CalcMolFormula(mol),
            "masa_molowa": round(mw, 2), "logP": round(logp, 2),
            "donory_H": hbd, "akceptory_H": hba,
            "TPSA": round(rdMolDescriptors.CalcTPSA(mol), 1),
            "wiązania_rotacyjne": rdMolDescriptors.CalcNumRotatableBonds(mol),
            "pierścienie": rdMolDescriptors.CalcNumRings(mol),
            "reguła_Lipinskiego": "spełniona" if violations <= 1 else f"naruszona ({violations} kryteria)"}


def pubchem_lookup(name):
    """Dane zwiazku of PubChem (po nazwie lub SMILES). Odporne na zmiany nazw pol w API."""
    base = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound"
    name = (name or "").strip()
    pl2en = {"aspiryna": "aspirin", "kwas acetylosalicylowy": "acetylsalicylic acid",
             "kofeina": "caffeine", "paracetamol": "acetaminophen", "ibuprofen": "ibuprofen",
             "metformina": "metformin", "glukoza": "glucose", "etanol": "ethanol",
             "kwas askorbinowy": "ascorbic acid", "witamina c": "ascorbic acid",
             "nikotyna": "nicotine", "morfina": "morphine", "penicylina": "penicillin",
             "mocznik": "urea", "cholesterol": "cholesterol", "kwas mlekowy": "lactic acid"}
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
                    return {"nazwa": p.get("IUPACName") or cand, "cid": p.get("CID"),
                            "wzór": p.get("MolecularFormula"),
                            "masa_molowa": p.get("MolecularWeight"),
                            "smiles": p.get("SMILES") or p.get("CanonicalSMILES"),
                            "logP": p.get("XLogP"),
                            "źródło": f"https://pubchem.ncbi.nlm.nih.gov/compound/{p.get('CID')}"}
                except Exception:
                    continue
    return {"error": f"PubChem nie zna: {name}"}


# ---------- rejestr narzedzi dla modelu ----------
REGISTRY = {
    "oblicz": {
        "fn": sympy_calc,
        "opis": "Dokładne obliczenia symboliczne i numeryczne: równania, pochodne, całki, upraszczanie.",
        "args": {"expression": "wyrażenie lub równanie, np. 'x**2 - 4 = 0' albo 'sin(pi/3)'",
                 "task": "auto | solve | diff | integrate | simplify",
                 "variable": "nazwa zmiennej, domyślnie x"},
    },
    "czasteczka": {
        "fn": molecule_info,
        "opis": "Właściwości cząsteczki (masa, logP, TPSA, reguła Lipinskiego) of SMILES lub nazwy.",
        "args": {"smiles_or_name": "SMILES albo nazwa, np. 'CC(=O)Oc1ccccc1C(=O)O' lub 'aspirin'"},
    },
    "pubchem": {
        "fn": pubchem_lookup,
        "opis": "Dane związku chemicznego of bazy PubChem po nazwie.",
        "args": {"name": "nazwa związku, np. 'metformin'"},
    },
}


def tools_description():
    lines = []
    for name, t in REGISTRY.items():
        args = ", ".join(f"{k}: {v}" for k, v in t["args"].items())
        lines.append(f"- {name}({args}) — {t['opis']}")
    return "\n".join(lines)


def plan_tool(question, llm_call):
    """Model decyduje, czy uzyc narzedzia. Zwraca (nazwa, argumenty) albo (None, None)."""
    prompt = ("Masz do dyspozycji narzędzia obliczeniowe:\n" + tools_description() +
              "\n\nPytanie użytkownika: " + question +
              "\n\nCzy do poprawnej odpowiedzi trzeba użyć któregoś narzędzia? Używaj ich do obliczeń "
              "matematycznych i danych o cząsteczkach; nie używaj do pytań ogólnych ani o literaturę.\n"
              'Odpowiedz wyłącznie JSON: {"tool": "nazwa albo null", "args": {...}}')
    try:
        data = json.loads(llm_call(prompt))
        name = data.get("tool")
        if name in REGISTRY:
            return name, (data.get("args") or {})
    except Exception:
        pass
    return None, None


def run_tool(name, args):
    t = REGISTRY.get(name)
    if not t:
        return {"error": f"Nieznane narzędzie: {name}"}
    try:
        return t["fn"](**args)
    except TypeError as e:
        return {"error": f"Złe argumenty: {e}"}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}