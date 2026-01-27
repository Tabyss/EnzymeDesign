# FILE: src/fine_tune.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from Bio.PDB import PDBList, PDBParser
import os
import shutil
import time
import requests
from src.config import *
from src.utils import validate_structure_esmfold, run_dynamut2_prediction, clean_pdb_file

# --- 1. SETUP SIFAT KIMIA ---
AA_PROPERTIES = {
'ALA': [ 0.17, 0.0, 0.59, 0.00, 0],
'ARG': [ 2.58, 12.5, 1.18, 3.20, 0],
'ASN': [-1.05, 0.0, 0.88, 3.70, 0],
'ASP': [-3.49, 3.9, 0.89, 3.60, 0],
'CYS': [ 0.24, 8.3, 0.81, 1.50, 0],
'GLN': [-1.02, 0.0, 0.97, 3.70, 0],
'GLU': [-3.63, 4.3, 0.98, 3.50, 0],
'GLY': [ 0.01, 0.0, 0.50, 0.00, 0],
'HIS': [-0.96, 6.0, 1.03, 2.10, 6],
'ILE': [ 0.31, 0.0, 0.87, 0.10, 0],
'LEU': [ 0.56, 0.0, 0.87, 0.10, 0],
'LYS': [ 2.71, 10.5, 0.97, 3.00, 0],
'MET': [ 0.23, 0.0, 0.99, 1.70, 0],
'PHE': [ 1.13, 0.0, 1.10, 1.40, 6],
'PRO': [-0.31, 0.0, 0.77, 0.00, 0],
'SER': [-0.13, 0.0, 0.71, 1.60, 0],
'THR': [-0.14, 0.0, 0.80, 1.60, 0],
'TRP': [ 1.85, 0.0, 1.36, 2.10, 10],
'TYR': [ 0.94, 10.1, 1.21, 1.70, 6],
'VAL': [ 0.07, 0.0, 0.79, 0.10, 0],
}

def get_chem_features(resname):
    return AA_PROPERTIES.get(resname, [0.0, 0.0, 0.0, 0.0, 0.0])

# --- 2. MODEL DEFINITION ---
class EnzymeGNN_Advanced(nn.Module):
    def __init__(self, input_dim=8, hidden_dim=256, output_dim=20):
        super().__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.conv3 = GCNConv(hidden_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(p=0.3)

    def forward(self, x, edge_index, batch):
        x = self.conv1(x, edge_index); x = F.relu(x); x = self.dropout(x)
        x = self.conv2(x, edge_index); x = F.relu(x); x = self.dropout(x)
        x = self.conv3(x, edge_index); x = F.relu(x)
        return self.classifier(x)

# --- 3. PIPELINE ---
def run_fine_tuning_pipeline():
    pdb_id = '6EQE'
    active_sites = [160, 206, 237] # Nomor PDB Asli IsPETase
    
    print(f"\n--- FULL PIPELINE ADVANCED: ({pdb_id}) ---")
    
    # Download & Rename
    pdbl = PDBList()
    pdbl.retrieve_pdb_file(pdb_id, pdir=DATA_DIR, file_format='pdb')
    pdb_file_ent = os.path.join(DATA_DIR, f'pdb{pdb_id.lower()}.ent')
    pdb_file_orig = os.path.join(DATA_DIR, f'{pdb_id.lower()}_original.pdb')
    
    if os.path.exists(pdb_file_ent):
        shutil.copy(pdb_file_ent, pdb_file_orig)
    elif not os.path.exists(pdb_file_orig):
        print(f"⚠️ Error: File {pdb_file_ent} tidak ditemukan. Cek koneksi internet.")
        return

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure(pdb_id, pdb_file_orig)
    
    aa_codes = {'ALA':'A', 'CYS':'C', 'ASP':'D', 'GLU':'E', 'PHE':'F', 'GLY':'G','HIS':'H', 'ILE':'I', 'LYS':'K', 'LEU':'L', 'MET':'M', 'ASN':'N','PRO':'P', 'GLN':'Q', 'ARG':'R', 'SER':'S', 'THR':'T', 'VAL':'V','TRP':'W', 'TYR':'Y'}
    aa_to_int = {v: k for k, v in enumerate(sorted(aa_codes.values()))}
    int_to_aa = {v: k for k, v in aa_to_int.items()}
    
    # --- LOGIC BARU: CARI CHAIN TERBAIK ---
    best_chain = {'features': [], 'seq': [], 'mask': [], 'real_ids': []}

    for model in structure:
        for chain in model:
            curr_chain = {'features': [], 'seq': [], 'mask': [], 'real_ids': []}
            for residue in chain:
                if residue.id[0] != ' ' or residue.get_resname() not in aa_codes: continue
                try:
                    # Ambil Koordinat + Kimia
                    xyz = list(residue['CA'].get_vector().get_array())
                    chem = get_chem_features(residue.get_resname())
                    
                    curr_chain['features'].append(xyz + chem) # 8 Dimensi
                    curr_chain['seq'].append(aa_to_int[aa_codes[residue.get_resname()]])
                    
                    real_id = residue.id[1]
                    curr_chain['real_ids'].append(real_id)
                    curr_chain['mask'].append(1.0 if real_id in active_sites else 0.0)
                except: continue
            
            # Jika chain ini lebih panjang (lebih banyak proteinnya), simpan sebagai kandidat utama
            if len(curr_chain['features']) > len(best_chain['features']):
                best_chain = curr_chain
        break # Cukup cek model pertama

    # --- CEK DATA KOSONG ---
    if len(best_chain['features']) == 0:
        print("❌ ERROR: Data kosong! Kemungkinan file PDB hanya berisi air/ligan.")
        return

    print(f"✅ Data Loaded: {len(best_chain['features'])} residues. (Input Dim: 8)")

    # Buat Tensor
    x = torch.tensor(best_chain['features'], dtype=torch.float).to(DEVICE)
    y = torch.tensor(best_chain['seq'], dtype=torch.long).to(DEVICE)
    mask = torch.tensor(best_chain['mask'], dtype=torch.float).to(DEVICE)
    
    # Hitung Jarak (Hanya pakai 3 kolom pertama: XYZ)
    dist = torch.cdist(x[:, :3], x[:, :3]) 
    edge_index = (dist < 8.0).nonzero().t().contiguous().to(DEVICE)
    batch = torch.zeros(x.size(0), dtype=torch.long).to(DEVICE)

    # Init Model
    model = EnzymeGNN_Advanced(input_dim=8).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    print("🚀 Mulai Training (Fine-Tuning)...")
    model.train()
    for i in range(301): # 300 Epochs
        optimizer.zero_grad()
        out = model(x, edge_index, batch)
        crit = nn.CrossEntropyLoss(reduction='none')
        base_loss = crit(out, y)
        loss = (base_loss * (1.0 + mask * 99.0)).mean()
        loss.backward()
        optimizer.step()
        if i % 50 == 0: print(f"Step {i} | Loss: {loss.item():.4f}")

    # Generate Candidates
    print("\n💡 Mencari Mutasi...")
    model.eval()
    with torch.no_grad():
        probs = F.softmax(model(x, edge_index, batch) / 1.2, dim=1) # Temp 1.2
    
    orig_seq = y.cpu().numpy()
    candidates = []
    
    for i in range(len(orig_seq)):
        if mask[i] == 1.0: continue
        orig_p = probs[i, orig_seq[i]].item()
        top3 = probs[i].topk(3)
        
        for k in range(3):
            idx_aa = top3.indices[k].item()
            conf = top3.values[k].item()
            if idx_aa != orig_seq[i] and conf > 0.15:
                # Jangan sentuh Cysteine
                aa_from = int_to_aa[orig_seq[i]]
                aa_to = int_to_aa[idx_aa]
                if aa_from == 'C' or aa_to == 'C': continue

                candidates.append({
                    'idx': i,
                    'real_id': best_chain['real_ids'][i],
                    'from': aa_from, 'to': aa_to,
                    'gap': conf - orig_p, 'conf': conf
                })
    
    candidates.sort(key=lambda x: x['gap'], reverse=True)
    top_cands = candidates[:10]
    
    print(f"Ditemukan {len(top_cands)} kandidat. Validasi top 10...")
    print(f"{'Mutasi':<10} | {'pLDDT':<6} | {'ΔΔG (DynaMut)':<15}")
    print("-" * 40)
    
    for c in top_cands:
        mut_code = f"{c['from']}{c['real_id']}{c['to']}"
        
        # ESM Check
        new_seq = orig_seq.copy(); new_seq[c['idx']] = aa_to_int[c['to']]
        seq_str = "".join([int_to_aa[v] for v in new_seq])
        plddt = validate_structure_esmfold(seq_str, f"temp_{mut_code}.pdb")
        
        # DynaMut Check (Real File + Real ID)
        res, err = run_dynamut2_prediction(pdb_file_orig, mut_code)
        ddg = "Err"
        if res and 'prediction' in res:
            try:
                val = float(res['prediction'])
                ddg = f"{val:.2f} {'(+)' if val > 0 else '(-)'}"
            except: pass
            
        print(f"{mut_code:<10} | {plddt:<6.2f} | {ddg:<15}")
        time.sleep(1)

if __name__ == "__main__":
    run_fine_tuning_pipeline()