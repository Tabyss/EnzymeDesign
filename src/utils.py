import requests
import time
import os
import numpy as np
from Bio.PDB import PDBParser, PDBIO

def validate_structure_esmfold(sequence, save_name="temp_validate.pdb"):
    try:
        # Bypass verify=False warnings
        requests.packages.urllib3.disable_warnings()
        
        r = requests.post("https://api.esmatlas.com/foldSequence/v1/pdb/", data=sequence, verify=False)
        
        if r.status_code == 200:
            with open(save_name, "w") as f:
                f.write(r.text)
            
            parser = PDBParser(QUIET=True)
            structure = parser.get_structure('T', save_name)
            
            plddt_vals = [atom.get_bfactor() for atom in structure.get_atoms()]
            avg_plddt = np.mean(plddt_vals)
            
            if avg_plddt > 1.0:
                avg_plddt = avg_plddt / 100.0
                
            os.remove(save_name)
            return avg_plddt
        return 0.0
    except Exception as e:
        print(f"Error ESMFold: {e}")
        return 0.0

def run_dynamut2_prediction(clean_pdb_path, mutation_code, chain='A'):
    url_post = "https://biosig.lab.uq.edu.au/dynamut2/api/prediction_single"
    url_get = "https://biosig.lab.uq.edu.au/dynamut2/api/prediction_single"
    
    try:
        with open(clean_pdb_path, "rb") as f:
            pdb_bytes = f.read()
            
        files = {'pdb_file': ('clean.pdb', pdb_bytes, 'text/plain')}
        data = {'chain': chain, 'mutation': mutation_code}
        
        r = requests.post(url_post, files=files, data=data)
        if r.status_code != 200:
            return None, f"Submit Failed: {r.text}"
            
        job_id = r.json().get('job_id')
        print(f"   Job ID: {job_id}. Menunggu...", end="", flush=True)
        
        start_time = time.time()
        while True:
            time.sleep(8)
            res = requests.get(url_get, params={'job_id': job_id})
            try:
                res_json = res.json()
            except: continue
            
            if 'prediction' in res_json:
                print(" Done!")
                return res_json, None
            
            print(".", end="", flush=True)
            if time.time() - start_time > 180: # 3 menit timeout
                return None, "Timeout"
                
    except Exception as e:
        return None, str(e)

def clean_pdb_file(input_path, output_path):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('clean', input_path)
    
    new_res_num = 1
    for model in structure:
        for chain in model:
            for residue in chain:
                residue.id = (' ', new_res_num, ' ')
                new_res_num += 1
                
    io = PDBIO()
    io.set_structure(structure)
    io.save(output_path)