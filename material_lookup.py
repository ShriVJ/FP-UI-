"""
material_lookup.py
------------------
Look up a material by formula and return its pymatgen Structure
directly from embedded CIF strings in the CSV datasets.

No file paths needed — the user just types a name like 'Fe' or 'Cu'.

Search order:
  1. materials_elastic.csv   (8 pure metals — also returns G and K moduli)
  2. materials_matminer.csv  (1265 compounds — phonon data, no moduli)
"""

import os
import re
import pandas as pd
from pymatgen.core import Structure
from typing import Optional, Tuple

_HERE        = os.path.dirname(os.path.abspath(__file__))
_ELASTIC_CSV = os.path.join(_HERE, "data", "materials_elastic.csv")
_MATMINER_CSV= os.path.join(_HERE, "data", "materials_matminer.csv")

_elastic_df  = None
_matminer_df = None


def _load_elastic():
    global _elastic_df
    if _elastic_df is None:
        _elastic_df = pd.read_csv(_ELASTIC_CSV)
    return _elastic_df


def _load_matminer():
    global _matminer_df
    if _matminer_df is None:
        _matminer_df = pd.read_csv(_MATMINER_CSV)
    return _matminer_df


def _parse_formula_from_cif(cif_str: str) -> str:
    """Pull formula from a CIF string's _chemical_formula_sum field."""
    for line in str(cif_str).splitlines():
        line = line.strip()
        if line.startswith("_chemical_formula_sum"):
            parts = line.split(None, 1)
            if len(parts) > 1:
                return parts[1].strip().strip("'\"")
    return ""


def _load_structure(row) -> Optional[Structure]:
    """Try CIF then POSCAR embedded strings from a dataframe row."""
    cif_str    = row.get("cif",    None)
    poscar_str = row.get("poscar", None)

    if pd.notna(cif_str) and str(cif_str).strip():
        try:
            return Structure.from_str(str(cif_str), fmt="cif")
        except Exception:
            pass

    if pd.notna(poscar_str) and str(poscar_str).strip():
        try:
            return Structure.from_str(str(poscar_str), fmt="poscar")
        except Exception:
            pass

    return None


# Common element name aliases so users can type 'iron' instead of 'Fe'
_ALIASES = {
    'iron':'Fe', 'copper':'Cu', 'aluminium':'Al', 'aluminum':'Al',
    'nickel':'Ni', 'tungsten':'W', 'chromium':'Cr', 'titanium':'Ti',
    'molybdenum':'Mo', 'magnesium':'Mg', 'sodium':'Na',
    'strontium':'Sr', 'thallium':'Tl',
}


def list_all_materials() -> None:
    """Print every available material so the user knows what to type."""
    df_e = _load_elastic()
    df_m = _load_matminer()

    print("\n" + "=" * 60)
    print("AVAILABLE MATERIALS")
    print("=" * 60)

    print("\n  Pure Metals  (type the Formula exactly):")
    print(f"  {'Formula':<8} {'Crystal':<6} {'G GPa':<8} {'E GPa':<8} {'K GPa'}")
    print("  " + "-" * 44)
    for _, row in df_e.iterrows():
        print(f"  {row['formula']:<8} {row['structure']:<6} "
              f"{row['G_VRH']:<8.1f} {row['E']:<8.1f} {row['K']:.1f}")

    print(f"\n  Compound dataset: {len(df_m)} materials")
    print("  Examples: BaTe, GaAs, ZnO, SiC, TiO2, BaTiO3, Al2O3")
    print("  Type the formula — partial matches are supported.")
    print("=" * 60)


def find_cif(query: str) -> Optional[Tuple[Structure, Optional[float], Optional[float]]]:
    """
    Find a material by formula and return (Structure, G_GPa, K_GPa).

    Returns None if nothing is found or the user cancels.
    G_GPa and K_GPa are None for compounds (no elastic data).
    """
    query_clean = _ALIASES.get(query.strip().lower(), query.strip())

    # ── 1. Elastic CSV: pure metals ───────────────────────────────────────────
    df_e = _load_elastic()
    match = df_e[df_e['formula'].str.lower() == query_clean.lower()]

    if not match.empty:
        row = match.iloc[0]
        structure = _load_structure(row)
        if structure is None:
            print(f"  Error: could not parse structure for {row['formula']}")
            return None
        G = float(row['G_VRH']) if pd.notna(row.get('G_VRH')) else None
        K = float(row['K'])     if pd.notna(row.get('K'))     else None
        print(f"\n  Found: {row['formula']} ({row['structure']})  "
              f"| G={G} GPa  K={K} GPa")
        print(f"  Structure loaded: {structure.formula}  ({len(structure)} atoms)")
        return structure, G, K

    # ── 2. Matminer CSV: compounds ────────────────────────────────────────────
    df_m = _load_matminer()

    # Build a list of (index, formula_from_cif) for matching
    candidates = []
    for idx, row in df_m.iterrows():
        f = _parse_formula_from_cif(row.get('cif', ''))
        f_compact = f.replace(" ", "")
        if (f_compact.lower() == query_clean.lower() or
                query_clean.lower() in f_compact.lower()):
            candidates.append((idx, f_compact, row))

    if not candidates:
        print(f"\n  '{query_clean}' not found.")
        print("  Metals available: Fe, Ni, Al, Cu, Mo, W, Cr, Ti")
        print("  For compounds try: BaTe, GaAs, ZnO, SiC, TiO2")
        return None

    # Exact match → use directly
    exact = [(i, f, r) for i, f, r in candidates
             if f.lower() == query_clean.lower()]
    if len(exact) == 1:
        idx, formula, row = exact[0]
        structure = _load_structure(row)
        if structure:
            print(f"\n  Found: {formula}  (compound dataset, row {idx})")
            print(f"  Structure loaded: {structure.formula}  ({len(structure)} atoms)")
            print("  Note: no elastic moduli available for this compound.")
            return structure, None, None

    # Multiple matches → show a menu
    chosen_row = _pick_from_menu(candidates, query_clean)
    if chosen_row is None:
        return None
    structure = _load_structure(chosen_row)
    if structure is None:
        print("  Error: could not parse structure.")
        return None
    print(f"  Structure loaded: {structure.formula}  ({len(structure)} atoms)")
    return structure, None, None


def _pick_from_menu(candidates, query):
    """Show a numbered menu when multiple compounds match."""
    display = candidates[:20]
    extra   = len(candidates) - len(display)

    print(f"\n  Multiple matches for '{query}':")
    for i, (idx, formula, _) in enumerate(display, 1):
        print(f"    {i:2d}.  {formula}")
    if extra > 0:
        print(f"       ...and {extra} more. Refine your query.")

    choice = input(f"\n  Select number (1-{len(display)}), or Enter to cancel: ").strip()
    if choice.isdigit() and 1 <= int(choice) <= len(display):
        _, _, row = display[int(choice) - 1]
        return row
    return None
