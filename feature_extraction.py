from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator


DESCRIPTOR_NAMES = [
    'MolWt', 'ExactMolWt', 'HeavyAtomMolWt', 'MolLogP', 'MolMR', 'TPSA',
    'NumHDonors', 'NumHAcceptors', 'NumRotatableBonds', 'NumHeteroatoms',
    'HeavyAtomCount', 'RingCount', 'NumAromaticRings', 'NumAliphaticRings',
    'NumSaturatedRings', 'FractionCSP3', 'LabuteASA', 'NumAmideBonds',
    'NumValenceElectrons', 'NumRadicalElectrons', 'BalabanJ', 'BertzCT',
    'Chi0v', 'Chi1v', 'Kappa1', 'Kappa2', 'Kappa3', 'MaxEStateIndex',
    'MinEStateIndex', 'MaxAbsEStateIndex', 'MinAbsEStateIndex',
    'NHOHCount', 'NOCount', 'NumAliphaticCarbocycles',
    'NumAliphaticHeterocycles', 'NumAromaticHeterocycles'
]


ALL_DESCRIPTORS = dict(Descriptors._descList)
assert all(x in ALL_DESCRIPTORS for x in DESCRIPTOR_NAMES)


def save_csv(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding='utf-8-sig')


def get_molecule(seq):
    """RDKit L-amino-acid peptide; ionized termini, D/E/K/R side chains.

    pH-adjacent APPROXIMATION only: N-terminus+, C-terminus-, Lys+, Arg+,
    Asp-, Glu-. Histidine remains neutral in RDKit's default tautomer.
    No acetylation, amidation, D-residues, or other modifications are assumed.
    """
    base = Chem.MolFromFASTA(seq, sanitize=True, flavor=0)
    if base is None:
        raise ValueError(f'RDKit cannot construct: {seq}')
    rw = Chem.RWMol(base)
    for atom in rw.GetAtoms():
        info = atom.GetMonomerInfo()
        if info is None:
            continue
        aname = info.GetName().strip()
        rname = info.GetResidueName().strip()
        rnum = info.GetResidueNumber()
        add_proton = ((rnum == 1 and aname == 'N')
                      or (rname == 'LYS' and aname == 'NZ')
                      or (rname == 'ARG' and aname == 'NH1'))
        remove_proton = (aname == 'OXT'
                         or (rname == 'ASP' and aname == 'OD2')
                         or (rname == 'GLU' and aname == 'OE2'))
        if add_proton:
            nh = atom.GetTotalNumHs()
            atom.SetFormalCharge(1)
            atom.SetNumExplicitHs(int(nh) + 1)
            atom.SetNoImplicit(True)
        elif remove_proton:
            atom.SetFormalCharge(-1)
            atom.SetNumExplicitHs(0)
            atom.SetNoImplicit(True)
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    return mol


def build_features(sequences, manifest_dir):
    print(f'  Building connected peptide SMILES and 3 feature matrices for {len(sequences)} sequences...', flush=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    fpm = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    X = {'MACCS': [], 'Morgan': [], 'RDKit': []}
    smi_rows = []
    for i, seq in enumerate(sequences):
        mol = get_molecule(seq)
        smi_rows.append({'Sequence': seq, 'SMILES': Chem.MolToSmiles(mol, isomericSmiles=True),
                         'FormalCharge': Chem.GetFormalCharge(mol)})
        maccs = MACCSkeys.GenMACCSKeys(mol)
        maccs_np = np.zeros((167,), dtype=np.int8)
        DataStructs.ConvertToNumpyArray(maccs, maccs_np)
        X['MACCS'].append(maccs_np[1:])  # discard unused RDKit bit zero: 166 bits
        morg = fpm.GetFingerprint(mol)
        morg_np = np.zeros((2048,), dtype=np.int8)
        DataStructs.ConvertToNumpyArray(morg, morg_np)
        X['Morgan'].append(morg_np)
        feats = []
        for name in DESCRIPTOR_NAMES:
            try:
                val = float(ALL_DESCRIPTORS[name](mol))
            except Exception:
                val = np.nan
            feats.append(val if np.isfinite(val) else np.nan)
        X['RDKit'].append(feats)
        if (i + 1) % 250 == 0:
            print(f'    molecules: {i + 1}/{len(sequences)}', flush=True)
    save_csv(pd.DataFrame(smi_rows), manifest_dir / 'sequence_to_smiles.csv')
    (manifest_dir / 'descriptor_names.txt').write_text('\n'.join(DESCRIPTOR_NAMES)+'\n', encoding='utf-8')
    return {key: np.asarray(value, dtype=np.float32) for key, value in X.items()}
