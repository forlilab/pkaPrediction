"""Benchmark pKa model files against the SAMPL6, SAMPL7 and SAMPL8 challenges.

Predictions come from predicting/pkaCalc.py: one pKa per site that matches a
molscrub pKa rule (micro pKas). The experiments report macroscopic pKas
without site assignment, so for every molecule the predicted values are paired
with the experimental ones by optimal one-to-one matching (Hungarian
algorithm, minimum total absolute error), as in the SAMPL6 pKa analysis.

  * extra predicted pKas (more sites than measured pKas) are ignored;
  * experimental pKas left without a prediction are counted as "unmatched"
    and excluded from the error metrics (e.g. molecules no rule matches).

The rule-based pKas of molscrub are benchmarked as well, as a baseline.

Example:
    python benchmark_sampl.py models/ETR_latest_compressed.joblib my_model.pkl \\
        --out sampl_results.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy.optimize import linear_sum_assignment

REPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_DIR))
from predicting.pkaCalc import calculate_pka, get_model  # noqa: E402

# Morgan descriptors emit a deprecation warning per molecule
RDLogger.DisableLog("rdApp.warning")


# ----------------------------------------------------------------------------
# SAMPL data: one row per molecule with its list of experimental pKas
# ----------------------------------------------------------------------------

def load_sampl6(data_dir):
    df = pd.read_csv(data_dir / "sampl6_pKa_experimental_values.csv")
    pka_cols = ["pKa1 mean", "pKa2 mean", "pKa3 mean"]
    return pd.DataFrame({
        "dataset": "SAMPL6",
        "mol_id": df["Molecule ID"],
        "smiles": df["canonical isomeric SMILES"],
        "exp_pkas": [row.dropna().tolist() for _, row in df[pka_cols].iterrows()],
    })


def load_sampl7(data_dir):
    df = pd.read_csv(data_dir / "sampl7_pKa_experimental_values.csv")
    return pd.DataFrame({
        "dataset": "SAMPL7",
        "mol_id": df["Molecule ID"],
        "smiles": df["Isomeric SMILES"],
        "exp_pkas": [[p] for p in df["pKa mean"]],
    })


def load_sampl8(data_dir):
    exp = pd.read_csv(data_dir / "sampl8_experimental_pKas.csv", skipinitialspace=True,
                      na_values=["N/A"])
    exp = exp.iloc[:, :2].set_axis(["mol_id", "pKa"], axis=1).dropna()
    exp_pkas = exp.groupby("mol_id", sort=False)["pKa"].apply(list)
    smiles = pd.read_csv(data_dir / "SAMPL8_molecule_ID_and_SMILES.csv")
    smiles = smiles.set_axis(["mol_id", "smiles"], axis=1).set_index("mol_id")["smiles"]
    # molecules without a measured pKa (SAMPL8-11, -13) are left out
    return pd.DataFrame({
        "dataset": "SAMPL8",
        "mol_id": exp_pkas.index,
        "smiles": smiles.loc[exp_pkas.index].to_numpy(),
        "exp_pkas": exp_pkas.to_numpy(),
    })


def load_sampl(data_dir):
    return pd.concat([load_sampl6(data_dir), load_sampl7(data_dir), load_sampl8(data_dir)],
                     ignore_index=True)


# ----------------------------------------------------------------------------
# Prediction and matching
# ----------------------------------------------------------------------------

def match_pkas(exp_pkas, predictions):
    """Pair experimental pKas with predicted PkaResults (min total |error|).

    Returns one (exp_pka, PkaResult or None) per experimental pKa.
    """
    matched = {}
    if predictions:
        cost = np.abs(np.subtract.outer(exp_pkas, [p.pka for p in predictions]))
        for i, j in zip(*linear_sum_assignment(cost)):
            matched[i] = predictions[j]
    return [(exp, matched.get(i)) for i, exp in enumerate(exp_pkas)]


def predict(mol, method, model, pka_window):
    if method == "rules":
        results = calculate_pka(mol, "rules")
    else:
        results = calculate_pka(mol, "etr1", model=model)
    if pka_window is not None:
        low, high = pka_window
        results = [r for r in results if low <= r.pka <= high]
    return results


def benchmark(molecules, methods, pka_window):
    """Long table: one row per (method, molecule, experimental pKa)."""
    rows = []
    for mol_row in molecules.itertuples(index=False):
        mol = Chem.MolFromSmiles(mol_row.smiles)
        if mol is None:
            print(f"WARNING: could not parse {mol_row.mol_id} {mol_row.smiles}; skipped")
            continue
        for name, model in methods.items():
            predictions = predict(mol, name, model, pka_window)
            for exp, pred in match_pkas(mol_row.exp_pkas, predictions):
                rows.append({
                    "method": name,
                    "dataset": mol_row.dataset,
                    "mol_id": mol_row.mol_id,
                    "smiles": mol_row.smiles,
                    "exp_pka": exp,
                    "pred_pka": None if pred is None else pred.pka,
                    "rxn_name": None if pred is None else pred.rxn_name,
                    "rxn_atom": None if pred is None else pred.rxn_atom,
                    "n_predicted_sites": len(predictions),
                })
    results = pd.DataFrame(rows)
    results["pred_pka"] = results["pred_pka"].astype(float)
    results["error"] = results["pred_pka"] - results["exp_pka"]
    return results


def metrics(group):
    err = group["error"].dropna()
    matched = group.dropna(subset=["error"])
    ss_tot = ((matched["exp_pka"] - matched["exp_pka"].mean()) ** 2).sum()
    return pd.Series({
        "molecules": group["mol_id"].nunique(),
        "exp pKas": len(group),
        "matched": len(err),
        "MAE": err.abs().mean(),
        "RMSE": np.sqrt((err ** 2).mean()),
        "R^2": 1 - (err ** 2).sum() / ss_tot if len(err) > 1 else np.nan,
        "|err|<1": (err.abs() < 1).mean(),
    })


def summarize(results, method_order):
    per_dataset = results.groupby(["method", "dataset"], sort=False).apply(metrics)
    overall = results.groupby("method", sort=False).apply(metrics)
    overall.index = pd.MultiIndex.from_product([overall.index, ["all"]],
                                               names=["method", "dataset"])
    summary = pd.concat([per_dataset, overall])
    summary = summary.reindex(method_order, level="method").sort_index(
        level="method", sort_remaining=False)
    for col in ["molecules", "exp pKas", "matched"]:
        summary[col] = summary[col].astype(int)
    return summary


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark pKa models on SAMPL6/7/8.")
    parser.add_argument("models", nargs="+",
                        help="model file(s) to benchmark (joblib or pickle)")
    parser.add_argument("--data_dir", default=str(REPO_DIR),
                        help="directory with the SAMPL csv files (default: this script's directory)")
    parser.add_argument("--out", default=None,
                        help="optional CSV for the per-pKa results")
    parser.add_argument("--pka_window", nargs=2, type=float, default=None, metavar=("LOW", "HIGH"),
                        help="only match predicted pKas inside this range, e.g. the "
                             "experimentally accessible 2 12 (default: no limit)")
    parser.add_argument("--no_rules", action="store_true",
                        help="skip the rule-based baseline")
    return parser.parse_args()


def main():
    args = parse_args()
    molecules = load_sampl(Path(args.data_dir))
    print(f"Loaded {len(molecules)} molecules, {molecules['exp_pkas'].str.len().sum()} "
          f"experimental pKas ({molecules.groupby('dataset').size().to_dict()})")

    methods = {} if args.no_rules else {"rules": None}
    for path in args.models:
        name = Path(path).name
        if name in methods:
            name = path
        print(f"Loading {path} ...")
        methods[name] = get_model(path)

    results = benchmark(molecules, methods, args.pka_window)
    summary = summarize(results, list(methods))

    with pd.option_context("display.width", 200, "display.max_rows", None):
        print("\n" + summary.to_string(float_format="{:.3f}".format))

    unmatched = results[results["pred_pka"].isna()]
    for method, group in unmatched.groupby("method", sort=False):
        counts = group["mol_id"].value_counts(sort=False)
        ids = ", ".join(f"{i}" if n == 1 else f"{i} (x{n})" for i, n in counts.items())
        print(f"\n{method}: {len(group)} experimental pKa(s) without a predicted site: {ids}")

    if args.out:
        results.to_csv(args.out, index=False)
        print(f"\nPer-pKa results written to {args.out}")


if __name__ == "__main__":
    main()
