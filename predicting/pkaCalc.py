from dataclasses import dataclass
from functools import lru_cache
from typing import Literal, Optional

import joblib
from rdkit import Chem
from rdkit.Chem import Mol

from molscrub import AcidBaseConjugator
from molscrub.core import load_model


PkaMethod = Literal["rules", "etr1"]

# atom property holding each atom's index in the molecule given by the caller
_INPUT_IDX = "_pkacalc_input_idx"


@dataclass()
class PkaResult:
    pka: float
    rxn_name: str
    rxn_atom: int  # index of the reacting atom in the input molecule


@lru_cache(maxsize=1)
def get_conjugator() -> AcidBaseConjugator:
    """Default AcidBaseConjugator, built once."""
    return AcidBaseConjugator.from_default_data_files()


@lru_cache(maxsize=4)
def get_model(model_file: Optional[str] = None):
    """Load a model once per file (None: molscrub's default model)."""
    if model_file is None:
        return load_model()
    return joblib.load(model_file)  # reads joblib dumps and plain pickles


def calculate_pka(mol: Mol, method: PkaMethod = "rules", model_file: Optional[str] = None,
                  model=None) -> list[PkaResult]:
    """Predict the pKa of every site of `mol` that matches a molscrub pKa rule.

    method: "rules" (pKa from the rules file) or "etr1" (ML model).
    model_file: model to load for "etr1" (default: molscrub's model).
    model: an already-loaded model for "etr1"; overrides model_file.

    Returns one PkaResult per site; rxn_atom indexes the input molecule.
    """
    conjugator = get_conjugator()

    if method == "rules":
        return rules_pka(mol, conjugator)
    if method == "etr1":
        if model is None:
            model = get_model(None if model_file is None else str(model_file))
        return model_pka(mol, conjugator, model=model)
    raise ValueError(f"Unrecognized pka method: {method!r}")


def prepare_mol(mol: Mol) -> Mol:
    """Copy of `mol` in the form the rules and the model expect.

    - hydrogens implicit: the reaction SMARTS do not match explicit H atoms,
      and the model was trained on H-suppressed molecules;
    - largest fragment only: counterions (e.g. Na+, Cl-) break some RDKit
      descriptors (NaN -> the model refuses the input) and change charge_diff.

    Every atom stores its index in `mol` (property _INPUT_IDX).
    """
    mol = Chem.Mol(mol)
    for atom in mol.GetAtoms():
        atom.SetIntProp(_INPUT_IDX, atom.GetIdx())
    mol = Chem.RemoveHs(mol)
    fragments = Chem.GetMolFrags(mol, asMols=True)
    if len(fragments) > 1:
        mol = max(fragments, key=lambda frag: frag.GetNumHeavyAtoms())
    return mol


def _input_atom(prepared: Mol, atom_idx: int) -> int:
    return prepared.GetAtomWithIdx(atom_idx).GetIntProp(_INPUT_IDX)


def model_pka(mol: Mol, conjugator: AcidBaseConjugator, model) -> list[PkaResult]:
    prepared = prepare_mol(mol)
    return [PkaResult(float(conjugator.calculate_pka(prepared, v, model)[0]),
                      v["rxn_name"],
                      _input_atom(prepared, v["reactant_atom"]))
            for v in conjugator.get_rxn_info(prepared)]


def rules_pka(mol: Mol, conjugator: AcidBaseConjugator) -> list[PkaResult]:
    prepared = prepare_mol(mol)
    return [PkaResult(v["rule_pka"], v["rxn_name"], _input_atom(prepared, v["reactant_atom"]))
            for v in conjugator.get_rxn_info(prepared)]
