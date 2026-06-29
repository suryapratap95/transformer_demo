import os
import urllib.request
import torch



URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
PATH = os.path.join(os.path.dirname(__file__), "input.txt")


def load_text():
    if not os.path.exists(PATH):
        print("dowloading file ...")
        urllib.request.urlretrieve(URL, PATH)
    with open(PATH, "r", encoding="utf-8") as f:
        return f.read()

    

# trianing will be divided into 90% training data and 10% validation data
class CharData:
    """ Hold the corpus , char <=> id maps, and get_batch() simpler. """
    def __init__(self, device ="cpu", train_frac=0.9):
        text = load_text()
        self.chars = sorted(set(text))
        self.vocab_size = len(self.chars)
        self.stoi = {c: i for i, c in enumerate(self.chars)}  # char -> id
        self.itos = {i: c for i, c in enumerate(self.chars)} # id -> char

        data = torch.tensor(self.encode(text), dtype=torch.long)
        n = int(train_frac * len(data))
        self.train, self.val = data[:n], data[n:]
        self.device = device

    def encode(self, s):                               # "hi" -> [id_h, id_i]
        return [self.stoi[c] for c in s]
    
    def decode(self, ids):
        return "".join(self.itos[int(i)] for i in ids)  # tensor numbers converted into string
    
    def get_batch(self, split, block_size, batch_size):
        """Return (x, y), each (batch_size, block_size).
        y is x shifted by one: the model predicts the NEXT char at every position.
        """
        d = self.train if split == "train" else self.val
        ix = torch.randint(len(d) - block_size, (batch_size,))
        x = torch.stack([d[i: i + block_size] for i in ix])
        y = torch.stack([d[i + 1: i + block_size + 1] for i in ix])
        return x.to(self.device), y.to(self.device)
    
    
    
if __name__ == "__main__":
    data = CharData()
    print("Corpus chars:", len(data.train )+ len(data.val))
    print("vocab size", data.vocab_size)
    print("voab:d", "".join(data.chars))
    xb, yb = data.get_batch("trin", block_size=8, batch_size=4)
    print("\n x batch shape: ", tuple(xb.shape), "y batch shape: ", tuple(yb.shape) )
    print("one exampole is x: ", data .decode(xb[0]))
    print("its target y: ", data.decode(yb[0]), "(x shifted by one char)")
    
    
    