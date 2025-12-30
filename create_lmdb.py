import os
import lmdb
import pickle
from PIL import Image
from tqdm import tqdm
from torchvision.datasets import ImageFolder

# Config
DATA_DIR = './tiny-imagenet-200/train' 
OUTPUT_LMDB = './tiny_imagenet_train.lmdb'

def make_lmdb():
    if os.path.exists(OUTPUT_LMDB):
        print("LMDB already exists!")
        return

    print(f"Scanning {DATA_DIR}...")
    dataset = ImageFolder(DATA_DIR)
    
    # 10GB map size (Virtual memory, not physical usage)
    map_size = 10 * 1024 * 1024 * 1024
    
    print(f"Creating LMDB at {OUTPUT_LMDB}...")
    env = lmdb.open(OUTPUT_LMDB, map_size=map_size)
    
    with env.begin(write=True) as txn:
        for index, (path, label) in enumerate(tqdm(dataset.samples)):
            with open(path, 'rb') as f:
                img_bytes = f.read()
            
            obj = (img_bytes, label)
            txn.put(str(index).encode('utf-8'), pickle.dumps(obj))
        
        txn.put('length'.encode('utf-8'), str(len(dataset)).encode('utf-8'))
        
    print("Done!")

if __name__ == '__main__':
    make_lmdb()