import os
import threading
from tkinter import Tk, Frame, Label, Entry, Button, StringVar, OptionMenu, filedialog, scrolledtext, END
import pandas as pd
from pymatgen.core import Structure

import main as main_module
import material_lookup as ml
from alloy_heuristic import parse_alloy_formula, build_solid_solution
from structure_feature_engine import StructureFeatureEngine
from model_manager import TaMLModel


class TaMLApp:
    def __init__(self, root):
        self.root = root
        self.root.title("TaML Materials UI")
        self.root.geometry("900x620")
        self.root.resizable(False, False)

        self.model_G = None
        self.model_E = None
        self.model_K = None
        self.scaler_G = None
        self.scaler_E = None
        self.scaler_K = None
        self.fe = None
        self.ready = False

        self.status_var = StringVar(value="Initializing...")
        self.query_material_var = StringVar()
        self.query_alloy_var = StringVar()
        self.alloy_proto_var = StringVar(value="FCC")

        self._build_ui()
        self._start_training_thread()

    def _build_ui(self):
        header = Label(self.root, text="Structure-Informed Material ML", font=("Segoe UI", 16, "bold"))
        header.pack(pady=(12, 6))

        action_frame = Frame(self.root)
        action_frame.pack(fill="x", padx=12)

        material_frame = Frame(action_frame, bd=1, relief="solid", padx=10, pady=10)
        material_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 6), pady=6)
        alloy_frame = Frame(action_frame, bd=1, relief="solid", padx=10, pady=10)
        alloy_frame.grid(row=0, column=1, sticky="nsew", padx=(6, 0), pady=6)
        file_frame = Frame(action_frame, bd=1, relief="solid", padx=10, pady=10)
        file_frame.grid(row=0, column=2, sticky="nsew", padx=(6, 0), pady=6)

        action_frame.columnconfigure(0, weight=1)
        action_frame.columnconfigure(1, weight=1)
        action_frame.columnconfigure(2, weight=1)

        Label(material_frame, text="Predict Existing Material", font=("Segoe UI", 12, "bold")).pack(anchor="w")
        Label(material_frame, text="Formula:").pack(anchor="w", pady=(8, 0))
        Entry(material_frame, textvariable=self.query_material_var, width=28).pack(anchor="w")
        Button(material_frame, text="Predict Material", width=22, command=self._predict_material).pack(pady=10)
        Button(material_frame, text="Show Available Materials", width=22, command=self._show_material_list).pack()

        Label(alloy_frame, text="Predict Alloy Heuristic", font=("Segoe UI", 12, "bold")).pack(anchor="w")
        Label(alloy_frame, text="Alloy Formula:").pack(anchor="w", pady=(8, 0))
        Entry(alloy_frame, textvariable=self.query_alloy_var, width=28).pack(anchor="w")
        Label(alloy_frame, text="Prototype:").pack(anchor="w", pady=(8, 0))
        OptionMenu(alloy_frame, self.alloy_proto_var, "FCC", "BCC").pack(anchor="w")
        Button(alloy_frame, text="Predict Alloy", width=22, command=self._predict_alloy).pack(pady=10)

        Label(file_frame, text="Predict From Structure File", font=("Segoe UI", 12, "bold")).pack(anchor="w")
        Button(file_frame, text="Load CIF / POSCAR File", width=28, command=self._predict_file).pack(pady=18)
        Button(file_frame, text="Reset Output", width=28, command=self._clear_output).pack()

        status_frame = Frame(self.root)
        status_frame.pack(fill="x", padx=12, pady=(0, 6))
        Label(status_frame, textvariable=self.status_var, anchor="w", font=("Segoe UI", 10)).pack(fill="x")

        self.output_text = scrolledtext.ScrolledText(self.root, wrap="word", font=("Consolas", 10), height=20)
        self.output_text.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self.output_text.insert(END, "Waiting for model training to finish...\n")
        self.output_text.configure(state="disabled")

        self._action_buttons = [
            btn for btn in action_frame.winfo_children() if hasattr(btn, 'config') and btn.winfo_class() == 'Button'
        ]
        self._set_buttons_state("disabled")

    def _set_buttons_state(self, state):
        for btn in self.root.winfo_children():
            pass
        for child in self.root.winfo_children():
            if hasattr(child, 'winfo_children'):
                for widget in child.winfo_children():
                    if widget.winfo_class() == 'Button':
                        widget.config(state=state)

    def _start_training_thread(self):
        thread = threading.Thread(target=self._train_models, daemon=True)
        thread.start()

    def _train_models(self):
        try:
            self._log("Loading dataset and training models...")
            base_dir = os.path.dirname(os.path.abspath(__file__))
            elastic_path = os.path.join(base_dir, "data", "materials_elastic.csv")
            df_full = pd.read_csv(elastic_path)
            n_rows = len(df_full)
            n_comp = min(15, max(5, n_rows // 10))
            n_comp = min(n_comp, len(df_full) - 1)
            self._log(f"Loaded {n_rows} materials. PCA components: {n_comp}")

            df_g = df_full[df_full["G_VRH"].notna()].reset_index(drop=True)
            self.model_G, self.fe, self.scaler_G = main_module.setup_model(df_g, "G_VRH", n_components=n_comp)

            df_e = df_full[df_full["E"].notna()].reset_index(drop=True)
            self.model_E, _, self.scaler_E = main_module.setup_model(df_e, "E", n_components=n_comp)

            df_k = df_full[df_full["K"].notna()].reset_index(drop=True)
            self.model_K, _, self.scaler_K = main_module.setup_model(df_k, "K", n_components=n_comp)

            self.ready = True
            self.status_var.set("Ready — enter a material, alloy, or structure file.")
            self._log("Model training complete. You can now run predictions.")
            self._set_buttons_state("normal")
        except Exception as exc:
            self.status_var.set("Error during setup")
            self._log(f"Error: {exc}")

    def _log(self, message: str):
        self.output_text.configure(state="normal")
        self.output_text.insert(END, message + "\n")
        self.output_text.see(END)
        self.output_text.configure(state="disabled")

    def _clear_output(self):
        self.output_text.configure(state="normal")
        self.output_text.delete("1.0", END)
        self.output_text.configure(state="disabled")

    def _predict_material(self):
        if not self.ready:
            self._log("Model is still training. Please wait.")
            return

        query = self.query_material_var.get().strip()
        if not query:
            self._log("Please enter a material formula first.")
            return

        self._log(f"Predicting material: {query}")
        struct_info = self._find_structure(query)
        if struct_info is None:
            return

        structure, G_val, K_val, message = struct_info
        if structure is None:
            self._log(message)
            return

        T = 300.0
        results = main_module.predict_all_properties(
            structure, self.fe,
            self.model_G, self.scaler_G,
            self.model_E, self.scaler_E,
            self.model_K, self.scaler_K,
            T=T,
            G_GPa=G_val,
            K_GPa=K_val
        )
        self._display_results(f"Material Prediction: {structure.formula}", structure, results, T)

    def _predict_alloy(self):
        if not self.ready:
            self._log("Model is still training. Please wait.")
            return

        formula = self.query_alloy_var.get().strip()
        proto = self.alloy_proto_var.get().strip().upper()
        if not formula:
            self._log("Please enter an alloy formula first.")
            return
        if proto not in ["FCC", "BCC"]:
            self._log("Prototype must be FCC or BCC.")
            return

        self._log(f"Predicting alloy: {formula} ({proto})")
        try:
            alloy = parse_alloy_formula(formula)
            structure = build_solid_solution(alloy, prototype=proto)
        except Exception as exc:
            self._log(f"Error parsing alloy: {exc}")
            return

        T = 300.0
        results = main_module.predict_all_properties(
            structure, self.fe,
            self.model_G, self.scaler_G,
            self.model_E, self.scaler_E,
            self.model_K, self.scaler_K,
            T=T
        )
        self._display_results(f"Alloy Prediction: {formula} ({proto})", structure, results, T)

    def _predict_file(self):
        if not self.ready:
            self._log("Model is still training. Please wait.")
            return

        path = filedialog.askopenfilename(
            title="Select CIF or POSCAR file",
            filetypes=[("CIF/POSCAR files", "*.cif *.poscar *.vasp *.txt"), ("All files", "*")]
        )
        if not path:
            return

        self._log(f"Loading structure file: {path}")
        try:
            structure = Structure.from_file(path)
        except Exception as exc:
            self._log(f"Failed to load structure: {exc}")
            return

        T = 300.0
        results = main_module.predict_all_properties(
            structure, self.fe,
            self.model_G, self.scaler_G,
            self.model_E, self.scaler_E,
            self.model_K, self.scaler_K,
            T=T
        )
        self._display_results(f"Structure File Prediction: {os.path.basename(path)}", structure, results, T)

    def _find_structure(self, query):
        query_clean = ml._ALIASES.get(query.strip().lower(), query.strip())
        df_e = ml._load_elastic()
        match = df_e[df_e['formula'].str.lower() == query_clean.lower()]
        if not match.empty:
            row = match.iloc[0]
            structure = ml._load_structure(row)
            if structure is None:
                return None
            return structure, float(row['G_VRH']), float(row['K']), None

        df_m = ml._load_matminer()
        candidates = []
        for idx, row in df_m.iterrows():
            formula = ml._parse_formula_from_cif(row.get('cif', ''))
            formula_normal = formula.replace(" ", "")
            if formula_normal.lower() == query_clean.lower() or query_clean.lower() in formula_normal.lower():
                candidates.append((formula_normal, row))

        if not candidates:
            self._log(f"No match found for '{query}'.")
            self._log("Try a pure metal like Fe, Ni, Al, Cu, Mo, W, Cr, Ti or a compound like GaAs, ZnO, TiO2.")
            return None

        matches = [formula for formula, _ in candidates[:12]]
        self._log(f"Multiple matches found for '{query}'. Try one of: {', '.join(matches)}")
        return None

    def _display_results(self, title, structure, results, temperature):
        self._log("=" * 60)
        self._log(title)
        self._log("=" * 60)
        self._log(f"Formula: {structure.formula}")
        self._log(f"Temperature: {temperature} K")
        self._log("")

        for prop in ["G", "E", "K"]:
            value, uncertainty, confidence = results[prop]
            ref_value = results.get(f"{prop}_ref", value)
            if temperature != 300.0 and abs(ref_value - value) / max(ref_value, 1e-9) > 0.005:
                display_value = f"{ref_value:.2f} → {value:.2f}"
            else:
                display_value = f"{value:.2f}"
            self._log(f"{prop} : {display_value} GPa  ± {uncertainty:.2f} GPa  [{confidence}]")
        if results.get("G_ref") is not None and results.get("K_ref") is not None:
            self._log("Note: pure-metal reference moduli were used for G and K when available.")
        self._log("\n")

    def _show_material_list(self):
        self._log("Available materials from the elastic dataset:")
        df_e = ml._load_elastic()
        rows = []
        for _, row in df_e.iterrows():
            rows.append(f"{row['formula']} ({row['structure']}) — G={row['G_VRH']:.1f}, E={row['E']:.1f}, K={row['K']:.1f}")
        self._log("\n".join(rows))
        self._log("\nFor compound candidates, try formulas like GaAs, ZnO, TiO2, BaTiO3.")


if __name__ == "__main__":
    root = Tk()
    app = TaMLApp(root)
    root.mainloop()
