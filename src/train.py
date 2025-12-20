import os
import torch
import torch.nn as nn
import re
from torch_geometric.loader import DataLoader
from tqdm import tqdm
from src.dataset import EnzymeGraphDataset, fetch_pdb_ids
from src.model import EnzymeGNN_Large
from src.config import *

def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct, total_nodes = 0, 0, 0
    pbar = tqdm(loader, desc="Training", unit="batch")
    
    for batch in pbar:
        batch = batch.to(DEVICE)
        optimizer.zero_grad()
        out = model(batch.x, batch.edge_index, batch.batch)
        loss = criterion(out, batch.y)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pred = out.argmax(dim=1)
        correct += (pred == batch.y).sum().item()
        total_nodes += batch.y.size(0)
        pbar.set_postfix({'loss': loss.item()})
        
    return total_loss / len(loader), correct / total_nodes

def run_pretraining():
    id_file = os.path.join(DATA_DIR, 'pdb_ids.txt')
    if os.path.exists(id_file):
        with open(id_file, 'r') as f:
            pdb_ids = [line.strip() for line in f if line.strip()]
    else:
        pdb_ids = fetch_pdb_ids()
        with open(id_file, 'w') as f:
            for pid in pdb_ids: f.write(pid + '\n')
            
    dataset = EnzymeGraphDataset(root=DATA_DIR, pdb_ids=pdb_ids)
    
    valid_indices = [i for i, pid in enumerate(pdb_ids) 
                     if os.path.exists(os.path.join(dataset.processed_dir, f'data_{pid}.pt'))]
    dataset = torch.utils.data.Subset(dataset, valid_indices)
    
    if len(dataset) == 0:
        print("No Data processed. Run script after download success.")
        return

    train_size = int(0.8 * len(dataset))
    train_set, test_set = torch.utils.data.random_split(dataset, [train_size, len(dataset)-train_size])
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    
    model = EnzymeGNN_Large().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    start_epoch = 1
    
    checkpoint_files = [f for f in os.listdir(CHECKPOINT_DIR) if f.startswith('enzyme_model_ep') and f.endswith('.pth')]
    
    if len(checkpoint_files) > 0:
        epochs_found = [int(re.search(r'ep(\d+)', f).group(1)) for f in checkpoint_files]
        latest_epoch = max(epochs_found)
        resume_path = os.path.join(CHECKPOINT_DIR, f'enzyme_model_ep{latest_epoch}.pth')
        
        print(f"🔄 Checkpoint: Epoch {latest_epoch}")
        print(f"   Load from: {resume_path}")
        
        try:
            model.load_state_dict(torch.load(resume_path, map_location=DEVICE, weights_only=False))
            start_epoch = latest_epoch + 1
            print(f"✅ Success! Continue ke Epoch {start_epoch}")
        except Exception as e:
            print(f"⚠️ Failed load checkpoint: {e}. Start from Epoch 1.")
            start_epoch = 1
    else:
        print("ℹ️ No checkpoint. Start from Epoch 1.")

    if start_epoch > PRETRAIN_EPOCHS:
        print(f"Training done! (Last Epoch {start_epoch-1} >= Target {PRETRAIN_EPOCHS})")
    else:
        print(f"Start Training on {len(train_set)} protein...")
        
        for epoch in range(start_epoch, PRETRAIN_EPOCHS + 1):
            loss, acc = train_epoch(model, train_loader, optimizer, criterion)
            print(f"Epoch {epoch} | Loss: {loss:.4f} | Acc: {acc*100:.2f}%")
            
            # Simpan setiap 5 epoch
            if epoch % 5 == 0:
                torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, f'enzyme_model_ep{epoch}.pth'))
                
        final_path = os.path.join(CHECKPOINT_DIR, 'enzyme_model_final.pth')
        torch.save(model.state_dict(), final_path)
        print(f"Model Pre-trained saved in: {final_path}")

if __name__ == "__main__":
    run_pretraining()