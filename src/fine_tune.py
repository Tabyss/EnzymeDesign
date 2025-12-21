import torch
import torch.nn as nn
import torch.nn.functional as F
from Bio.PDB import PDBList, PDBParser
import os
import shutil
import time
from src.model import EnzymeGNN_Large
from src.config import *
from src.utils import validate_structure_esmfold, run_dynamut2_prediction, clean_pdb_file

def run_fine_tuning_pipeline():
    pdb_id = '6EQE'
    active_sites = [160, 206, 237]
    
    print(f"\n--- FULL PIPELINE: ({pdb_id}) ---")
    pdbl = PDBList()
    pdbl.retrieve_pdb_file(pdb_id, pdir=DATA_DIR, file_format='pdb')
    pdb_file = os.path.join(DATA_DIR, f'pdb{pdb_id.lower()}.ent')
    
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure(pdb_id, pdb_file)
    
    aa_codes = {'ALA':'A', 'CYS':'C', 'ASP':'D', 'GLU':'E', 'PHE':'F', 'GLY':'G','HIS':'H', 'ILE':'I', 'LYS':'K', 'LEU':'L', 'MET':'M', 'ASN':'N','PRO':'P', 'GLN':'Q', 'ARG':'R', 'SER':'S', 'THR':'T', 'VAL':'V','TRP':'W', 'TYR':'Y'}
    aa_to_int = {v: k for k, v in enumerate(sorted(aa_codes.values()))}
    int_to_aa = {v: k for k, v in aa_to_int.items()}
    
    coords, seq_int, mask_list = [], [], []

    for model in structure:
        for chain in model:
            for residue in chain:
                if residue.id[0] != ' ' or residue.get_resname() not in aa_codes: continue
                try:
                    coords.append(residue['CA'].get_vector().get_array())
                    seq_int.append(aa_to_int[aa_codes[residue.get_resname()]])
                    if residue.id[1] in active_sites: mask_list.append(1.0)
                    else: mask_list.append(0.0)
                except: continue
            break
        break

    x = torch.tensor(coords, dtype=torch.float).to(DEVICE)
    y = torch.tensor(seq_int, dtype=torch.long).to(DEVICE)
    mask = torch.tensor(mask_list, dtype=torch.float).to(DEVICE)
    dist = torch.cdist(x, x)
    edge_index = (dist < 8.0).nonzero().t().contiguous().to(DEVICE)
    batch = torch.zeros(x.size(0), dtype=torch.long).to(DEVICE)

    model = EnzymeGNN_Large().to(DEVICE)
    final_path = os.path.join(CHECKPOINT_DIR, 'enzyme_model_final.pth')
    
    if os.path.exists(final_path):
        model.load_state_dict(torch.load(final_path, map_location=DEVICE))
        print("✅ Pre-trained model loaded.")
    else:
        print("⚠️ Pre-trained model not found. Re-Training from scratch.")

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    model.train()
    
    Epoch_Tune = 500
    print(f"Mulai Fine-Tuning ({Epoch_Tune} Epochs)...")
    for i in range(Epoch_Tune + 1):
        optimizer.zero_grad()
        out = model(x, edge_index, batch)
        
        # Weighted Loss (Protect Active Site)
        crit = nn.CrossEntropyLoss(reduction='none')
        base_loss = crit(out, y)
        weights = 1.0 + (mask * 99.0)
        loss = (base_loss * weights).mean()
        
        loss.backward()
        optimizer.step()
        
        if i % 100 == 0:
            print(f"Step {i} | Loss: {loss.item():.4f}")

    print("\n--- GENERATING CANDIDATES ---")
    model.eval()
    with torch.no_grad():
        logits = model(x, edge_index, batch)
        probs = F.softmax(logits, dim=1)

    orig_seq = y.cpu().numpy()
    candidates = []

    for i in range(len(orig_seq)):
        if mask[i] == 1.0: continue # Skip active site
        
        orig_prob = probs[i, orig_seq[i]].item()
        ai_choice = probs[i].argmax().item()
        ai_prob = probs[i, ai_choice].item()
        
        if ai_choice != orig_seq[i] and ai_prob > orig_prob:
            aa_from = int_to_aa[orig_seq[i]]
            aa_to = int_to_aa[ai_choice]
            if aa_from == 'C' or aa_to == 'C': continue 
            
            gap = ai_prob - orig_prob
            candidates.append({'idx': i, 'from': aa_from, 'to': aa_to, 'gap': gap})

    candidates.sort(key=lambda x: x['gap'], reverse=True)
    
    print(f"Total {len(candidates)} Mutation. Start Validate All Candidates...")

    clean_pdb_path = os.path.join(DATA_DIR, f"clean_{pdb_id.lower()}.pdb")
    clean_pdb_file(pdb_file, clean_pdb_path)
    
    print("\n--- VALIDASI ---")
    print(f"{'No':<4} | {'Mutation':<10} | {'pLDDT (ESM)':<12} | {'ΔΔG (DynaMut)':<15}")
    print("-" * 50)

    for i, cand in enumerate(candidates):
        new_seq_idx = orig_seq.copy()
        new_seq_idx[cand['idx']] = aa_to_int[cand['to']]
        seq_str = "".join([int_to_aa[val] for val in new_seq_idx])
        
        # ESMFold
        temp_esm_file = os.path.join(DATA_DIR, f"temp_esm_{i}.pdb")
        plddt = validate_structure_esmfold(seq_str, temp_esm_file)
        
        # DynaMut2
        res_num = cand['idx'] + 1
        mut_code = f"{cand['from']}{res_num}{cand['to']}"
        res_dynamut, err = run_dynamut2_prediction(clean_pdb_path, mut_code)
        
        ddg = "Error"
        if res_dynamut and 'prediction' in res_dynamut:
            try:
                val = float(res_dynamut['prediction'])
                ddg = f"{val:.2f}"
            except:
                ddg = str(res_dynamut['prediction'])
        elif err:
            ddg = "Err/Time" # Error atau Timeout
        
        print(f"{i+1:<4} | {mut_code:<10} | {plddt:<12.2f} | {ddg:<15}")
        
        time.sleep(1)

if __name__ == "__main__":
    run_fine_tuning_pipeline()