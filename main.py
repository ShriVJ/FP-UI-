"""Materials TaML - Structure-aware Virtual Lab"""

import os
import re
import sys
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from pymatgen.core import Structure
from mp_api.client import MPRester

from data_loader import load_data, validate_required_columns
from structure_feature_engine import StructureFeatureEngine
from model_manager import TaMLModel
from query_engine import query_materials
from predict_from_structure import predict_from_structure_file
from alloy_heuristic import parse_alloy_formula, build_solid_solution
from material_lookup import find_cif, list_all_materials


def load_structures_from_df(df):
    """Load structures from POSCAR or CIF format in dataframe"""
    structures = []
    failed_count = 0
    
    for i, row in df.iterrows():
        parsed = False
        
        if pd.notna(row.get("cif")):
            try:
                structures.append(Structure.from_str(row["cif"], fmt="cif"))
                parsed = True
            except Exception:
                pass
        
        if not parsed and pd.notna(row.get("poscar")):
            try:
                structures.append(Structure.from_str(row["poscar"], fmt="poscar"))
                parsed = True
            except Exception:
                pass
        
        if not parsed:
            failed_count += 1
            if failed_count <= 5:
                print(f"Warning: Failed to parse structure at row {i}")
    
    if failed_count > 0:
        print(f"Warning: {failed_count} structures failed to parse")
    
    return structures


def setup_model(df, target_col, n_components, test_size=0.2):
    """Train structure-aware model with feature engineering and GP regression"""
    print("\n" + "=" * 60)
    print("TRAINING STRUCTURE-AWARE MODEL")
    print("=" * 60)

    validate_required_columns(df, ["cif", target_col], "training")

    y_raw = df[target_col].values
    valid = (y_raw > 0) & np.isfinite(y_raw)
    df = df[valid].reset_index(drop=True)
    y_raw = y_raw[valid]

    y_log = np.log10(y_raw)
    scaler_y = StandardScaler()
    y_scaled = scaler_y.fit_transform(y_log.reshape(-1, 1)).ravel()

    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(idx, test_size=test_size, random_state=42)

    structures = load_structures_from_df(df)
    s_train = [structures[i] for i in train_idx]
    s_test = [structures[i] for i in test_idx]

    fe = StructureFeatureEngine(n_components=n_components)
    X_train = fe.fit_transform(s_train)
    X_test = fe.transform(s_test)

    model = TaMLModel(kernel_type="matern", noise_level=0.1)
    model.fit(X_train, y_scaled[train_idx], np.zeros(len(train_idx)))

    r2 = model.score(X_test, y_scaled[test_idx], np.zeros(len(test_idx)))
    
    print(f"\nTest R-squared: {r2:.3f}")
    print(f"Training samples: {len(train_idx)}")
    print(f"Test samples: {len(test_idx)}")

    return model, fe, scaler_y



# Temperature coefficients for elastic moduli (per K)
# Linear approximation: M(T) = M0 * (1 - alpha * (T - 300))
# Valid range: ~100 K to 1200 K
_ELASTIC_TEMP_COEFFS = {
    #        alpha_G     alpha_E     alpha_K
    "Fe":  (0.00023,    0.00022,    0.00020),
    "Ni":  (0.00031,    0.00030,    0.00028),
    "Al":  (0.00055,    0.00050,    0.00048),
    "Cu":  (0.00040,    0.00038,    0.00035),
    "Mo":  (0.00011,    0.00010,    0.00009),
    "W":   (0.00008,    0.00007,    0.00007),
    "Cr":  (0.00015,    0.00014,    0.00013),
    "Ti":  (0.00035,    0.00033,    0.00030),
}
_DEFAULT_ALPHA = (0.00025, 0.00023, 0.00020)  # fallback for alloys
_T_REF = 300.0


def _apply_temp_correction(G0, E0, K0, T, formula=""):
    """Scale G, E, K from 300 K reference to temperature T."""
    # Extract leading element symbol for lookup
    symbol = "".join(c for c in formula.split()[0] if c.isalpha())
    alpha_G, alpha_E, alpha_K = _ELASTIC_TEMP_COEFFS.get(symbol, _DEFAULT_ALPHA)
    dT = T - _T_REF
    G_T = max(G0 * (1 - alpha_G * dT), 0.1)
    E_T = max(E0 * (1 - alpha_E * dT), 0.1)
    K_T = max(K0 * (1 - alpha_K * dT), 0.1)
    return G_T, E_T, K_T


def predict_all_properties(structure, fe, model_G, scaler_G, model_E, scaler_E, model_K, scaler_K, T=300, G_GPa=None, K_GPa=None):
    """Run GP predictions for G, E, K with temperature correction."""
    X = fe.transform([structure])

    def gp_predict(model, scaler):
        z_pred, z_std = model.predict(X, np.zeros(1))
        log_pred  = scaler.inverse_transform(z_pred.reshape(-1, 1))[0, 0]
        log_upper = scaler.inverse_transform((z_pred + z_std).reshape(-1, 1))[0, 0]
        log_lower = scaler.inverse_transform((z_pred - z_std).reshape(-1, 1))[0, 0]
        val = 10 ** log_pred
        unc = (10 ** log_upper - 10 ** log_lower) / 2
        conf = "High" if z_std[0] < 0.5 else "Medium" if z_std[0] < 1.0 else "Low"
        return val, unc, conf

    # GP predictions at 300 K reference
    G_val, G_unc, G_conf = gp_predict(model_G, scaler_G)
    E_val, E_unc, E_conf = gp_predict(model_E, scaler_E)
    K_val, K_unc, K_conf = gp_predict(model_K, scaler_K)

    # Use dataset values for pure metals if available, else GP
    G0 = G_GPa if G_GPa is not None else G_val
    E0 = E_val
    K0 = K_GPa if K_GPa is not None else K_val

    # Apply temperature correction
    G_T, E_T, K_T = _apply_temp_correction(G0, E0, K0, T, structure.formula)

    return {
        "G":     (G_T,  G_unc, G_conf),
        "E":     (E_T,  E_unc, E_conf),
        "K":     (K_T,  K_unc, K_conf),
        "G_ref": G0,
        "E_ref": E0,
        "K_ref": K0,
    }


def print_full_results(title, name, results, T=300, extra_note=None):
    """Pretty-print elastic moduli with temperature correction."""
    G_T,  G_unc, G_conf = results["G"]
    E_T,  E_unc, E_conf = results["E"]
    K_T,  K_unc, K_conf = results["K"]
    G_ref = results.get("G_ref", G_T)
    E_ref = results.get("E_ref", E_T)
    K_ref = results.get("K_ref", K_T)

    def fmt(ref, corrected):
        # Show arrow only if correction is more than 0.5%
        if T != _T_REF and abs(ref - corrected) / max(ref, 1e-9) > 0.005:
            return f"{ref:.2f} → {corrected:.2f}"
        return f"{corrected:.2f}"

    print("\n" + "=" * 62)
    print(title)
    print("=" * 62)
    print(f"  Material    : {name}")
    print(f"  Temperature : {T} K  (reference: {int(_T_REF)} K)")
    print()
    print(f"  Shear Modulus    G : {fmt(G_ref, G_T):>22s}  ± {G_unc:.2f} GPa   [{G_conf}]")
    print(f"  Young's Modulus  E : {fmt(E_ref, E_T):>22s}  ± {E_unc:.2f} GPa   [{E_conf}]")
    print(f"  Bulk Modulus     K : {fmt(K_ref, K_T):>22s}  ± {K_unc:.2f} GPa   [{K_conf}]")
    if extra_note:
        print(f"\n  Note: {extra_note}")
    print("=" * 62)


def _check_and_refresh_cache(elastic_path: str, refresh_days: int = 30):
    """
    Check if Materials Project cache needs refreshing.
    If an API key is available and data is stale, offer to refresh.
    Never blocks startup — always falls back to existing local data.
    """
    import json
    from datetime import datetime, timedelta
    from pathlib import Path

    cache_meta = Path(elastic_path).parent / ".mp_cache_meta.json"
    api_key    = os.environ.get("MP_API_KEY")

    # Load cache metadata
    meta = {"last_fetch": None}
    if cache_meta.exists():
        try:
            with open(cache_meta) as f:
                meta = json.load(f)
        except Exception:
            pass

    last_fetch = meta.get("last_fetch")

    # Check if stale
    if last_fetch:
        age_days = (datetime.now() - datetime.fromisoformat(last_fetch)).days
        if age_days < refresh_days:
            print(f"  [Cache] Data is {age_days} days old — still fresh (threshold: {refresh_days}d)")
            return
        else:
            print(f"  [Cache] Data is {age_days} days old — refresh recommended")
    else:
        print(f"  [Cache] No Materials Project data fetched yet")

    # Offer refresh if API key present
    if not api_key:
        print(f"  [Cache] Set MP_API_KEY environment variable to enable auto-refresh")
        print(f"          Or run: python fetch_mp_data.py --api-key YOUR_KEY")
        return

    ans = input("  Refresh from Materials Project now? (y/N): ").strip().lower()
    if ans != "y":
        print("  Skipping refresh — using existing local data")
        return

    print("  Fetching from Materials Project ...")
    try:
        import subprocess
        fetch_script = str(Path(elastic_path).parent.parent / "fetch_mp_data.py")
        result = subprocess.run(
            [sys.executable, fetch_script, "--api-key", api_key, "--force"],
            text=True
        )
        if result.returncode == 0:
            print("  Refresh complete.")
        else:
            print("  Refresh failed — using existing local data")
    except Exception as e:
        print(f"  Refresh error: {e} — using existing local data")


def main():
    print("\n" + "=" * 60)
    print("MATERIALS TaML - CLOUD LIBRARY MODE")
    print("=" * 60)

    # ── Paths ─────────────────────────────────────────────────────────────────
    _HERE = os.path.dirname(os.path.abspath(__file__))
    elastic_path  = os.path.join(_HERE, "data", "materials_elastic.csv")
    matminer_path = os.path.join(_HERE, "data", "materials_matminer.csv")

    # ── Cache check ───────────────────────────────────────────────────────────
    print("\nChecking data cache ...")
    _check_and_refresh_cache(elastic_path, refresh_days=30)

    # ── Load dataset ──────────────────────────────────────────────────────────
    df_full = pd.read_csv(elastic_path)
    n_rows  = len(df_full)
    # Scale PCA components with dataset size: more data = more components
    N_COMP  = min(15, max(5, n_rows // 10))
    print(f"\nLoaded {n_rows} materials from local dataset")
    print(f"PCA components: {N_COMP}")

    # ── Train one GP per elastic property ────────────────────────────────────
    print("\nTraining GP models for G, E, K ...")
    N_COMP = min(N_COMP, len(df_full) - 1)
    print(f"Training on {len(df_full)} materials ...")

    df_g = df_full[df_full["G_VRH"].notna()].reset_index(drop=True)
    model_G, fe, scaler_G = setup_model(df_g, "G_VRH", n_components=N_COMP)

    df_e = df_full[df_full["E"].notna()].reset_index(drop=True)
    model_E, _,  scaler_E = setup_model(df_e, "E",     n_components=N_COMP)

    df_k = df_full[df_full["K"].notna()].reset_index(drop=True)
    model_K, _,  scaler_K = setup_model(df_k, "K",     n_components=N_COMP)

    TARGET_COL = "G_VRH"
    unit_name  = "GPa"

    # Determine units
    if "phdos" in TARGET_COL.lower() or "freq" in TARGET_COL.lower():
        unit_name = "THz"
    elif "energy" in TARGET_COL.lower():
        unit_name = "eV"
    else:
        unit_name = "GPa"

    # Interactive loop
    while True:
        print("\n" + "=" * 60)
        print("OPTIONS:")
        print("  3. Predict property  (type material name e.g. Fe, GaAs)")
        print("  4. Alloy Heuristic   (formula + assumed structure)")
        print("  Type 'list' at any material prompt to see all available.")
        print("  q. Quit")
        print("=" * 60)

        choice = input("Your choice: ").strip().lower()

        if choice in ("q", "quit", "exit"):
            print("\nExiting.")
            break

        if choice == "3":
            query = input("Enter material name or formula (e.g. Fe, GaAs, BaTiO3): ").strip()
            if query.lower() in ("list", "ls", "?"):
                list_all_materials()
                continue

            result = find_cif(query)
            if result is None:
                continue

            structure, G_GPa, K_GPa = result

            T_str = input("Temperature in K (default 300): ").strip()
            T = float(T_str) if T_str else 300.0

            results = predict_all_properties(
                structure, fe,
                model_G, scaler_G, model_E, scaler_E, model_K, scaler_K,
                T=T, G_GPa=G_GPa, K_GPa=K_GPa
            )
            print_full_results("FULL MATERIAL ANALYSIS", structure.formula, results, T=T)
            continue

        if choice == "4":
            formula = input("Enter alloy formula (e.g. Fe70Ni30): ").strip()
            proto = input("Assumed structure (FCC / BCC): ").strip().upper()

            if proto not in ['FCC', 'BCC']:
                print("Error: Structure must be FCC or BCC")
                continue

            try:
                alloy = parse_alloy_formula(formula)
                structure = build_solid_solution(alloy, prototype=proto)
            except Exception as e:
                print(f"Error: {e}")
                continue

            T_str = input("Temperature in K (default 300): ").strip()
            T = float(T_str) if T_str else 300.0

            results = predict_all_properties(
                structure, fe,
                model_G, scaler_G, model_E, scaler_E, model_K, scaler_K,
                T=T
            )
            print_full_results(
                "ALLOY HEURISTIC — FULL ANALYSIS",
                f"{formula} ({proto} solid solution)",
                results, T=T,
                extra_note="Alloy structure is approximate. Uncertainty is wider than for pure metals."
            )
            continue

        print("Invalid option. Please select 3, 4, or q.")


if __name__ == "__main__":
    main()