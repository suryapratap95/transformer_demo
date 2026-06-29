import argparse
import torch 
import torch.nn as nn
from data import CharData
from torch.nn import functional as F

BLOCK = 64              # contect length: how many characters of history the model sees
N_EMBD = 128            # embedding model dimension
N_HEAD =4                # attention heads
N_LAYER = 4              # number of transformer block stacked
DROPOUT = 0.1
BATCH = 32
LR = 3e-4


torch.manual_seed(1337)
device = "cuda" if torch.cuda.is_available() else "cpu"


class Head(nn.Module):
    """one head of MASKED self attention the workshop's attention """
    
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(N_EMBD, head_size, bias=False)
        self.query = nn.Linear(N_EMBD, head_size, bias=False)
        self.value = nn.Linear(N_EMBD, head_size, bias=False)
        
        self.register_buffer("tril", torch.tril(torch.ones(BLOCK, BLOCK)))
        self.dropout = nn.Dropout(DROPOUT)
        
    def forward(self, x):
        B, T, C = x.shape
        k, q, v = self.key(x), self.query(x), self.value(x)
        w = q @ k.transpose(-2,-1) * k.shape[-1] ** -0.5
        w = w.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        w = F.softmax(w, dim=-1)
        w = self.dropout(w)
        return w @ v
    
    
class MultiHead(nn.Module):
    """running several heads in parallel, concatened, and then finally projected as N_EMBD"""
    
    def __init__(self, n_head, head_size):
        super().__init__()        
        self.heads = nn.ModuleList([Head(head_size) for _ in range (n_head)])
        self.proj  = nn.Linear(n_head * head_size, N_EMBD)
        self.dropout = nn.Dropout(DROPOUT)
        
    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))
    
    
    
class FeedForwaed(nn.Module):
    """per token MLP (4x expansion) same as FFN"""
    
    
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_EMBD, 4 * N_EMBD), nn.ReLU(),
            nn.Linear( 4 * N_EMBD, N_EMBD), nn.Dropout(DROPOUT)
        )
    
    
    def forward(self, x):
        return self.net(x)
    
    

class Block(nn.Module):
    """ Transformer block, pre norm: x = x+ sublayer(LayerNorm(x))"""
    
    def __init__(self):
        super().__init__()
        self.sa = MultiHead(N_HEAD, N_EMBD // N_HEAD)
        self.ff = FeedForwaed()
        self.ln1, self.ln2 = nn.LayerNorm(N_EMBD), nn.LayerNorm(N_EMBD)
        
    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x
    
    
    
class GPT(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.token_emd = nn.Embedding(vocab, N_EMBD)
        self.pos_emb = nn.Embedding(BLOCK, N_EMBD)
        self.blocks = nn.Sequential(*[Block() for _ in range(N_LAYER)])
        self.ln_f = nn.LayerNorm(N_EMBD)
        self.head = nn.Linear(N_EMBD, vocab)
        
    
    def forward( self, idx, targets = None):
        B, T = idx.shape
        tok = self.token_emd(idx)
        pos = self.pos_emb(torch.arange(T,device=idx.device))
        x = tok + pos
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.head(x)
        loss = None
        if targets is  not None:
            B, T, V = logits.shape
            loss = F.cross_entropy(logits.view(B * T, V), targets.view(B*T))
        return logits, loss
    
    
    @torch.no_grad()
    def generate(self, idx, max_new):
        for _ in range(max_new):
            idx_cond = idx[:, -BLOCK:]
            logits, _ = self(idx_cond) 
            logits = logits[:, -1, :] 
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs,1)
            idx = torch.cat([idx, nxt], dim =1)
        return idx 
    

@torch.no_grad()
def estimate_loss(model, data, iters =100):
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = torch.zeros(iters)
        for k in range(iters):
            xb, yb = data.get_batch(split, BLOCK, BATCH)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out



def main():
    ap = argparse.ArgumentParser()        
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--gen", type=int, default=500, help="chars to generate at end")
    args = ap.parse_args()

    data = CharData(device)
    model = GPT(data.vocab_size).to(device)
    print(f"device {device} | params {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr = LR)
    
    for step in range(args.iters +1):
            if step % 500 == 0 or step == args.iters:
                l=estimate_loss(model, data, iters=50)
                print(f" step {step:5d} | train {l['train']:.3f} | val {l['val']:.3f}")
            xb, yb = data.get_batch("train", BLOCK, BATCH)
            _, loss = model(xb, yb)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            
            
    print("\n generated the shakepeare like script ")
    start = torch.zeros((1,1), dtype=torch.long, device=device)
    out = model.generate(start, max_new=args.gen)[0]
    print(data.decode(out))
    torch.save(model.state_dict(), "gpt.pt")
    print("\n saved ==> gpt.pt")


if __name__== "__main__":
    main()    

