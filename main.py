import argparse
from src.train import run_pretraining
from src.fine_tune import run_fine_tuning_pipeline

def main():
    parser = argparse.ArgumentParser(description="EnzymeGuard AI Pipeline")
    parser.add_argument('--mode', type=str, choices=['train', 'finetune', 'all'], default='all', 
                        help='Pilih mode: train (pre-training), finetune (protein demo), atau all (keduanya)')
    
    args = parser.parse_args()
    
    if args.mode in ['train', 'all']:
        print("=== MODE: PRE-TRAINING ===")
        run_pretraining()
        
    if args.mode in ['finetune', 'all']:
        print("\n=== MODE: FINE-TUNING & VALIDATION ===")
        run_fine_tuning_pipeline()

if __name__ == "__main__":
    main()