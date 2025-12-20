import os
import requests
import time
import torch
from Bio.PDB import PDBList, PDBParser
from torch_geometric.data import Dataset, Data
from tqdm import tqdm
from src.config import TOTAL_PDB_DOWNLOAD, BATCH_DOWNLOAD_SIZE

def fetch_pdb_ids(target_total=TOTAL_PDB_DOWNLOAD):
    url = "https://search.rcsb.org/rcsbsearch/v2/query"
    all_ids = []
    start_index = 0
    
    print(f"--- GETTING {target_total} ID PDB FROM RCSB ---")
    
    while len(all_ids) < target_total:
        remaining = target_total - len(all_ids)
        current_rows = min(BATCH_DOWNLOAD_SIZE, remaining)
        
        query = {
            "query": {
                "type": "group", "logical_operator": "and",
                "nodes": [
                    {"type":"terminal","service":"text","parameters":{"attribute":"exptl.method","operator":"exact_match","value":"X-RAY DIFFRACTION"}},
                    {"type":"terminal","service":"text","parameters":{"attribute":"rcsb_entry_info.resolution_combined","operator":"less_or_equal","value":2.5}},
                    {"type":"terminal","service":"text","parameters":{"attribute":"entity_poly.rcsb_sample_sequence_length","operator":"range","value":{"from":50,"to":300}}},
                    {"type":"terminal","service":"text","parameters":{"attribute":"entity_poly.rcsb_entity_polymer_type","operator":"exact_match","value":"Protein"}}
                ]
            },
            "return_type": "entry",
            "request_options": {"paginate": {"start": start_index, "rows": current_rows}}
        }
        
        try:
            r = requests.post(url, json=query)
            r.raise_for_status()
            data = r.json()
            if "result_set" in data and len(data["result_set"]) > 0:
                ids = [x["identifier"] for x in data["result_set"]]
                all_ids.extend(ids)
                start_index += len(ids)
                print(f"  -> Got {len(ids)}. Total: {len(all_ids)}")
                if len(ids) < current_rows: break
            else: break
            time.sleep(0.5)
        except Exception as e:
            print(f"Error fetching IDs: {e}")
            break
            
    return all_ids

class EnzymeGraphDataset(Dataset):
    def __init__(self, root, pdb_ids, transform=None, pre_transform=None):
        self.pdb_ids = pdb_ids
        self.parser = PDBParser(QUIET=True)
        self.pdbl = PDBList()
        self.aa_codes = {
            'ALA':'A', 'CYS':'C', 'ASP':'D', 'GLU':'E', 'PHE':'F', 'GLY':'G',
            'HIS':'H', 'ILE':'I', 'LYS':'K', 'LEU':'L', 'MET':'M', 'ASN':'N',
            'PRO':'P', 'GLN':'Q', 'ARG':'R', 'SER':'S', 'THR':'T', 'VAL':'V',
            'TRP':'W', 'TYR':'Y'
        }
        self.aa_to_int = {v: k for k, v in enumerate(sorted(self.aa_codes.values()))}
        super().__init__(root, transform, pre_transform)

    @property
    def raw_file_names(self): return []
    @property
    def processed_file_names(self): return [f'data_{pid}.pt' for pid in self.pdb_ids]

    def download(self): pass

    def process(self):
        print(f"Precessing {len(self.pdb_ids)} data PDB to Graph...")
        for pid in tqdm(self.pdb_ids):
            out_path = os.path.join(self.processed_dir, f'data_{pid}.pt')
            if os.path.exists(out_path): continue

            try:
                raw_file = self.pdbl.retrieve_pdb_file(pid, pdir=self.raw_dir, file_format='pdb')
                if not os.path.exists(raw_file): continue
                
                structure = self.parser.get_structure(pid, raw_file)
                coords, seq_int = [], []
                
                for model in structure:
                    for chain in model:
                        for residue in chain:
                            if residue.id[0] != ' ': continue
                            resname = residue.get_resname()
                            if resname not in self.aa_codes: continue
                            try:
                                ca = residue['CA'].get_vector().get_array()
                                coords.append(ca)
                                seq_int.append(self.aa_to_int[self.aa_codes[resname]])
                            except: continue
                        break # Chain pertama
                    break # Model pertama

                if len(coords) < 10:
                    os.remove(raw_file)
                    continue

                x = torch.tensor(coords, dtype=torch.float)
                y = torch.tensor(seq_int, dtype=torch.long)
                
                if x.size(0) > 2000: 
                    os.remove(raw_file)
                    continue

                dist = torch.cdist(x, x)
                edge_index = (dist < 8.0).nonzero().t().contiguous()
                
                data = Data(x=x, edge_index=edge_index, y=y)
                torch.save(data, out_path)
                os.remove(raw_file)

            except Exception:
                pass
    
    def len(self):
        return len(self.pdb_ids)

    def get(self, idx):
        pdb_id = self.pdb_ids[idx]
        path = os.path.join(self.processed_dir, f'data_{pdb_id}.pt')
        
        if not os.path.exists(path):
            return Data(x=torch.zeros((1,3)), edge_index=torch.zeros((2,0), dtype=torch.long), y=torch.zeros(1, dtype=torch.long))
            
        return torch.load(path, weights_only=False)