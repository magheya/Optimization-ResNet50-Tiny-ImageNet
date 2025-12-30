import lmdb
import pickle
import six
from PIL import Image
from torch.utils.data import Dataset

class LMDBDataset(Dataset):
    def __init__(self, lmdb_path, transform=None):
        self.lmdb_path = lmdb_path
        self.transform = transform
        self.env = None
        self.txn = None
        
        # Get length
        temp_env = lmdb.open(lmdb_path, readonly=True, lock=False, readahead=False, meminit=False)
        with temp_env.begin(write=False) as txn:
            self.length = int(txn.get('length'.encode('utf-8')).decode('utf-8'))
        temp_env.close()

    def _init_db(self):
        self.env = lmdb.open(self.lmdb_path, readonly=True, lock=False, readahead=False, meminit=False)
        self.txn = self.env.begin(write=False)

    def __getitem__(self, index):
        if self.env is None: self._init_db()
        
        # Fast Read (No file open overhead)
        raw_bytes = self.txn.get(str(index).encode('utf-8'))
        img_bytes, label = pickle.loads(raw_bytes)
        
        img = Image.open(six.BytesIO(img_bytes)).convert('RGB')

        if self.transform:
            img = self.transform(img)

        return img, label

    def __len__(self):
        return self.length
