# The dataset used to train the model comes from:
#  https://github.com/czodrowskilab/Machine-learning-meets-pKa
#
# The dataset is distributed under the CC-BY-4.0 license (also included).
# This license applies ONLY to the dataset, and not to the rest of the training
# code. That is still under AGPL3.0.
"""Train an ExtraTrees regressor that predicts pKa values.

Cleaned-up, parallel version of ml_training.py. The model (600-tree
ExtraTreesRegressor) and the features are unchanged:

    [RDKit descriptors..., encoding1..encodingN (one-hot pKa rule),
     base_pka (rule pKa), charge_diff]

Training rows:
  * each dataset molecule for which exactly one pKa rule changes the
    protonation state of its `marvin_atom`, plus the conjugate (product) of
    that rule with the same pKa;
  * a small set of hand-made "biased" molecules read from a CSV file
    (columns: smiles, marvin_atom, pKa), added to the training split only.

Example:
    python ml_training_optimized.py --dataset dataset.sdf \\
        --biased_data biased_data.csv --model_out model.joblib
"""

import argparse
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, PandasTools
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split

from molscrub import AcidBaseConjugator
from molscrub.protonate import convert_exhaustive

DEFAULT_BIASED_DATA = Path(__file__).with_name("biased_data.csv")
DEFAULT_IMPORTANCE_THRESHOLD = 1e-3
RDKIT_DESCRIPTORS = {name for name, _ in Descriptors._descList}

# The Morgan-fingerprint descriptors emit a deprecation warning for every
# molecule; silence RDKit warnings (errors are still reported).
RDLogger.DisableLog("rdApp.warning")

# Built once per process (worker processes reuse it) instead of once per molecule.
CONJUGATOR = AcidBaseConjugator.from_default_data_files()
N_RXNS = len(CONJUGATOR.pka_reactions)
RXN_KEYS = ("rxn_gain_h", "rxn_lose_h")


# ----------------------------------------------------------------------------
# Reaction matching
# ----------------------------------------------------------------------------

def reactions_at_atom(mol, target_atom):
    """Find pKa rules whose exhaustive product changes `mol` only at `target_atom`.

    Same logic as getPkaFromMol() in ml_training.py.
    Returns a list of (product, rule_pka, rxn_index, protonated_atom).
    """
    mol_key = None
    hits = []
    for rxn_index, rxn in enumerate(CONJUGATOR.pka_reactions):
        for key in RXN_KEYS:
            product = convert_exhaustive(mol, rxn[key])
            # convert_exhaustive returns `mol` itself when nothing reacted; the
            # original script canonicalised it, found it identical and dropped it.
            if product is mol:
                continue
            product = Chem.MolFromSmiles(Chem.MolToSmiles(product))
            if mol_key is None:
                mol_key = Chem.MolToInchiKey(mol)
            if Chem.MolToInchiKey(product) == mol_key:  # == conjugator.mol_comparisons
                continue
            atom = CONJUGATOR.find_protonation_site_with_mcs(mol, product)
            if atom == target_atom:
                hits.append((product, rxn["pka"], rxn_index, atom))
    return hits


# ----------------------------------------------------------------------------
# Features
# ----------------------------------------------------------------------------

def feature_row(mol, rule_pka, rxn_index, atom, descriptors=None):
    """One training row: (descriptor dict, rxn_index, base_pka, charge_diff)."""
    if descriptors is None:
        descriptors = CONJUGATOR.getMolDescriptors(mol)
    return descriptors, rxn_index, rule_pka, CONJUGATOR._charge_diff(mol, atom)


def build_feature_matrix(rows):
    """Turn feature_row() tuples into the model's feature DataFrame."""
    descriptors, rxn_index, base_pka, charge_diff = zip(*rows)
    x = pd.DataFrame(list(descriptors))
    encoding = pd.DataFrame(
        np.eye(N_RXNS)[list(rxn_index)],
        columns=[f"encoding{i + 1}" for i in range(N_RXNS)],
    )
    x = pd.concat([x, encoding], axis=1)
    x["base_pka"] = base_pka
    x["charge_diff"] = charge_diff
    return x


def featurize_dataset_molecule(item):
    """Worker: training rows for one dataset molecule and its conjugate.

    Returns None unless exactly one rule matches the labelled atom.
    """
    mol, target_atom = item
    hits = reactions_at_atom(mol, target_atom)
    if len(hits) != 1:
        return None
    product, rule_pka, rxn_index, atom = hits[0]
    # The conjugate row keeps the atom index found on the original molecule,
    # exactly as the original script did.
    return (feature_row(mol, rule_pka, rxn_index, atom),
            feature_row(product, rule_pka, rxn_index, atom))


# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------

def parallel_map(func, items, n_jobs):
    """Order-preserving map over processes. n_jobs follows sklearn (-1 = all cores)."""
    n_cpu = os.cpu_count() or 1
    workers = n_jobs if n_jobs > 0 else max(1, n_cpu + 1 + n_jobs)
    if workers == 1:
        return [func(item) for item in items]
    chunksize = max(1, len(items) // (workers * 8))
    # Never "fork": forking a process that already runs threads (BLAS/OpenMP
    # pools, allocator threads, ...) copies their locks and can deadlock the
    # workers. forkserver/spawn start workers from a clean process.
    method = "forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn"
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context(method)) as pool:
        return list(pool.map(func, items, chunksize=chunksize))


def load_dataset(sdf_path, n_jobs):
    """Features and labels for the SDF training set (molecules + conjugates)."""
    df = PandasTools.LoadSDF(sdf_path)
    df[["pKa", "marvin_pKa"]] = df[["pKa", "marvin_pKa"]].astype(float)
    df["marvin_atom"] = df["marvin_atom"].astype(int)
    df = df.dropna()

    results = parallel_map(
        featurize_dataset_molecule,
        list(zip(df["ROMol"], df["marvin_atom"])),
        n_jobs,
    )
    kept = np.array([r is not None for r in results], dtype=bool)
    pairs = [r for r in results if r is not None]

    # all molecules first, then all conjugates (same row order as the original)
    x = build_feature_matrix([p[0] for p in pairs] + [p[1] for p in pairs])
    pka = df["pKa"].to_numpy()[kept]
    y = pd.Series(np.concatenate([pka, pka]), name="pKa")
    print(f"Dataset: {len(df)} molecules, {kept.sum()} with a single matching "
          f"rule -> {len(x)} rows (molecules + conjugates)")
    return x, y


def load_biased_data(csv_path):
    """Features and labels for hand-made biased training data.

    The CSV needs the columns: smiles, marvin_atom, pKa. Every single-site
    rule product (from AcidBaseConjugator.get_rxn_info, which replaces
    convert_single_sites_allrxns() of ml_training.py) whose reacting atom is
    `marvin_atom` becomes a training row labelled with that line's pKa.
    """
    df = pd.read_csv(csv_path)
    missing = {"smiles", "marvin_atom", "pKa"} - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path}: missing column(s) {sorted(missing)}")

    rows, labels = [], []
    for smiles, target_atom, pka in df[["smiles", "marvin_atom", "pKa"]].itertuples(index=False):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"{csv_path}: could not parse SMILES {smiles!r}")
        matches = [info for info in CONJUGATOR.get_rxn_info(mol)
                   if info["reactant_atom"] == target_atom]
        if not matches:
            print(f"WARNING: no pKa rule protonates atom {target_atom} of {smiles}; skipped")
            continue
        descriptors = CONJUGATOR.getMolDescriptors(mol)
        for info in matches:
            rxn_index = int(np.argmax(info["rxn_1hot_encoding"]))
            rows.append(feature_row(mol, info["rule_pka"], rxn_index,
                                    info["reactant_atom"], descriptors))
            labels.append(float(pka))

    if not rows:
        raise ValueError(f"{csv_path}: no usable biased data rows")
    print(f"Biased data: {len(df)} molecules -> {len(rows)} rows")
    return build_feature_matrix(rows), pd.Series(labels, name="pKa")


# ----------------------------------------------------------------------------
# Training and descriptor selection
# ----------------------------------------------------------------------------

def train_and_evaluate(x_train, y_train, x_test, y_test, n_jobs, seed):
    """Fit the ExtraTrees model and score it on the test split."""
    etr = ExtraTreesRegressor(n_estimators=200, n_jobs=n_jobs, random_state=seed)
    start = time.perf_counter()
    etr.fit(x_train, y_train)
    fit_time = time.perf_counter() - start
    y_predict = etr.predict(x_test)
    metrics = {
        "features": x_train.shape[1],
        "rdkit descriptors": int(x_train.columns.isin(RDKIT_DESCRIPTORS).sum()),
        "RMSE": root_mean_squared_error(y_test, y_predict),
        "R^2": etr.score(x_test, y_test),
        "fit time (s)": fit_time,
    }
    return etr, metrics


def feature_importances(model):
    """Impurity-based importances of a fitted model, most important first."""
    importance = pd.DataFrame({
        "feature": model.feature_names_in_,
        "importance": model.feature_importances_,
    })
    importance["rdkit_descriptor"] = importance["feature"].isin(RDKIT_DESCRIPTORS)
    return importance.sort_values("importance", ascending=False, ignore_index=True)


def low_importance_descriptors(importance, threshold):
    """RDKit descriptors with importance below `threshold`.

    Only RDKit descriptors are candidates; the reaction encodings, base_pka
    and charge_diff are always kept, whatever their importance.
    """
    low = importance["rdkit_descriptor"] & (importance["importance"] < threshold)
    return importance.loc[low, "feature"].tolist()


def save_model(model, path, compress):
    """Save as a compressed joblib file (load with joblib.load)."""
    joblib.dump(model, path, compress=compress)
    size_mb = Path(path).stat().st_size / 1e6
    print(f"Model saved to {path} ({size_mb:.0f} MB, compress={compress})")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Train the pKa ExtraTrees model.")
    parser.add_argument("--dataset", default="dataset.sdf",
                        help="input SDF dataset to train on (default: dataset.sdf)")
    parser.add_argument("--biased_data", default=str(DEFAULT_BIASED_DATA),
                        help="CSV of biased data with columns smiles, marvin_atom, pKa "
                             "(default: biased_data.csv next to this script)")
    parser.add_argument("--model_out", required=True,
                        help="output filename (compressed joblib, e.g. model.joblib) for the "
                             "model trained on all features")
    parser.add_argument("--reduced_model_out", default=None,
                        help="output filename for the model retrained without the "
                             "low-importance descriptors (default: <model_out stem>_reduced"
                             "<model_out suffix>)")
    parser.add_argument("--compress", type=int, default=3, choices=range(10), metavar="0-9",
                        help="joblib (zlib) compression level, 0 = none (default: 3)")
    parser.add_argument("--importance_threshold", type=float, default=DEFAULT_IMPORTANCE_THRESHOLD,
                        help="RDKit descriptors whose importance in the full model is below "
                             "this value are removed before retraining. Importances sum to 1. "
                             f"(default: {DEFAULT_IMPORTANCE_THRESHOLD})")
    parser.add_argument("--importance_out", default=None,
                        help="optional CSV to write the full model's feature importances to")
    parser.add_argument("--n_jobs", type=int, default=-1,
                        help="processes for featurisation and training (default: -1, all cores)")
    parser.add_argument("--seed", type=int, default=None,
                        help="random seed for the train/test split and the model "
                             "(default: none, i.e. a different split every run)")
    return parser.parse_args()


def main():
    args = parse_args()
    start = time.perf_counter()

    x, y = load_dataset(args.dataset, args.n_jobs)
    x_biased, y_biased = load_biased_data(args.biased_data)
    print(f"Features built in {time.perf_counter() - start:.1f} s")

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, random_state=args.seed)
    # biased data is only ever used for training
    x_train = pd.concat([x_train, x_biased], ignore_index=True)
    y_train = pd.concat([y_train, y_biased], ignore_index=True)

    # 1. full model
    full_model, full_metrics = train_and_evaluate(
        x_train, y_train, x_test, y_test, args.n_jobs, args.seed)
    print(f"Full model:    RMSE {full_metrics['RMSE']:.4f}, R^2 {full_metrics['R^2']:.4f}")
    save_model(full_model, args.model_out, args.compress)

    # 2. drop RDKit descriptors that the full model barely uses
    importance = feature_importances(full_model)
    dropped = low_importance_descriptors(importance, args.importance_threshold)
    importance["kept"] = ~importance["feature"].isin(dropped)
    if args.importance_out:
        importance.to_csv(args.importance_out, index=False)
        print(f"Feature importances written to {args.importance_out}")
    n_desc = int(importance["rdkit_descriptor"].sum())
    print(f"\nRemoving {len(dropped)} of {n_desc} RDKit descriptors with importance "
          f"< {args.importance_threshold:g} (they account for "
          f"{importance.set_index('feature').loc[dropped, 'importance'].sum():.2%} "
          f"of the total importance)")
    print("Top 15 features of the full model:")
    print(importance.head(15).to_string(index=False, float_format="{:.4f}".format))

    # 3. reduced model, same train/test split
    reduced_model, reduced_metrics = train_and_evaluate(
        x_train.drop(columns=dropped), y_train,
        x_test.drop(columns=dropped), y_test, args.n_jobs, args.seed)
    model_out = Path(args.model_out)
    reduced_out = args.reduced_model_out or str(
        model_out.with_name(model_out.stem + "_reduced" + (model_out.suffix or ".joblib")))
    save_model(reduced_model, reduced_out, args.compress)

    # 4. comparison
    print("\nFull vs reduced model (same test split):")
    print(f"{'':<18}{'full':>10}{'reduced':>10}{'change':>10}")
    for key in full_metrics:
        a, b = full_metrics[key], reduced_metrics[key]
        fmt = "d" if isinstance(a, int) else ".4f"
        print(f"{key:<18}{a:>10{fmt}}{b:>10{fmt}}{b - a:>+10{fmt}}")
    print(f"\nDone in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
