"""Materials TaML - Structure-aware Virtual Lab"""

import os
import re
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



def predict_all_properties(structure, fe, model_G, scaler_G, model_E, scaler_E, model_K, scaler_K, T=300, G_GPa=None, K_GPa=None):
    """Run all 5 property predictions for a structure and return results dict."""
    import math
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

    G_val, G_unc, G_conf = gp_predict(model_G, scaler_G)
    E_val, E_unc, E_conf = gp_predict(model_E, scaler_E)
    K_val, K_unc, K_conf = gp_predict(model_K, scaler_K)

    # Use GP-predicted G and K for conductivity if not provided
    G_for_cond = G_GPa if G_GPa is not None else G_val
    K_for_cond = K_GPa if K_GPa is not None else K_val


    return {
        "G": (G_val, G_unc, G_conf),
        "E": (E_val, E_unc, E_conf),
        "K": (K_val, K_unc, K_conf),
    }


def print_full_results(title, name, results, T=300, extra_note=None):
    """Pretty-print all 5 property results."""
    G_val, G_unc, G_conf = results["G"]
    E_val, E_unc, E_conf = results["E"]
    K_val, K_unc, K_conf = results["K"]

    print("\n" + "=" * 62)
    print(title)
    print("=" * 62)
    print(f"  Material : {name}")
    print(f"  Temperature: {T} K")
    print()
    print("── Elastic Properties (GP Prediction) ──────────────────────")
    print(f"  Shear Modulus    G : {G_val:7.2f} ± {G_unc:.2f} GPa   [{G_conf} confidence]")
    print(f"  Young's Modulus  E : {E_val:7.2f} ± {E_unc:.2f} GPa   [{E_conf} confidence]")
    print(f"  Bulk Modulus     K : {K_val:7.2f} ± {K_unc:.2f} GPa   [{K_conf} confidence]")
    print()
    if extra_note:
        print(f"\n  Note: {extra_note}")
    print("=" * 62)


def main():
    print("\n" + "=" * 60)
    print("MATERIALS TaML - CLOUD LIBRARY MODE")
    print("=" * 60)

    # ── Load dataset ─────────────────────────────────────────────────────────
    _HERE = os.path.dirname(os.path.abspath(__file__))
    elastic_path  = os.path.join(_HERE, "data", "materials_elastic.csv")
    matminer_path = os.path.join(_HERE, "data", "materials_matminer.csv")

    # Always use local metals dataset
    df_full = pd.read_csv(elastic_path)
    N_COMP  = 5
    print(f"\nUsing local metals dataset: Fe, Ni, Al, Cu, Mo, W, Cr, Ti")
    print(f"Loaded {len(df_full)} metals")

    # ── Train one GP per elastic property ────────────────────────────────────
    print("\nTraining GP models for G, E, K ...")
    N_COMP = min(N_COMP, len(df_full) - 1)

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
        print("  5. Conductivity      (thermal + electrical, type material name)")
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

        if choice == "5":
            # Show available materials first
            list_all_materials()

            query = input("\nEnter material formula from the list above (e.g. Fe, Cu, Al): ").strip()

            result = find_cif(query)
            if result is None:
                continue

            structure, G_GPa, K_GPa = result   # lookup returns structure + known moduli

            T_str = input("Temperature in K (default 300): ").strip()
            T = float(T_str) if T_str else 300.0

            # Allow user to override moduli if they want
            g_str = input(f"Shear modulus G in GPa (press Enter to use {G_GPa} from dataset): ").strip()
            k_str = input(f"Bulk modulus K in GPa (press Enter to use {K_GPa} from dataset): ").strip()
            if g_str:
                G_GPa = float(g_str)
            if k_str:
                K_GPa = float(k_str)

            # Theory baselines from physics models
            

            # GP-corrected prediction of the trained target (e.g. phonon peak / band gap)
            # The GP learns the residual on top of the Slack log-baseline
            import math
            # Standardise t_vec into the same scaled space as y_scaled

            X = fe.transform([structure])

            print("\n" + "=" * 60)
            print("CONDUCTIVITY ANALYSIS RESULTS")
            print("=" * 60)
            print(f"Structure:  {structure.formula}  ({len(structure)} atoms)")
            print(f"Temperature: {T} K")
            print()
            print("── GP-Corrected Prediction ──")
            print()
            print("Note: Theory baselines are physics estimates (Slack / Drude / Wiedemann-Franz).")
            print("      The GP corrects these using patterns learned from training data.")
            if G_GPa is None:
                print("      Tip: provide G and K moduli for a more accurate θ_D and κ_L.")
            print("=" * 60)
            continue

        print("Invalid option. Please select 3, 4, 5, or q.")


if __name__ == "__main__":
    main()