
import torch 
import torch.nn as nn
from torch.nn import functional as F
from data import CharData

torch.manual_seed(1337)
device = "cuda" if torch.cuda.is_available() else "cpu"
data = CharData(device)


class BigramLM(nn.Module):
    def __init__(self,vocab):
        super().__init__()
        self.token_emb = nn.Embedding(vocab, vocab)
        
    def forward(self, idx, targets=None):
        logits = self.token_emb(idx)
        loss=None
        if targets is not None:
            B, T, V  = logits.shape
            loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))
        return logits, loss
        
    @torch.no_grad()
    def generate(self, idx, max_new):
        for _ in range(max_new):
           logits, _ = self(idx)
           logits = logits[:, -1, :]
           probs = F.softmax(logits, dim=-1)
           nxt = torch.multinomial(probs, 1)
           idx = torch.cat([idx, nxt], dim =1)
        return idx
    
    
model = BigramLM(data.vocab_size).to(device)
opt = torch.optim.AdamW(model.parameters(), lr = 1e-2)

if  __name__ =="__main__":
    print("params: ", sum(p.numel() for p in model.parameters()))
    for step in range(3000):
        xb, yb = data.get_batch("train", block_size=8, batch_size=32)
        _, loss = model(xb, yb)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 500 ==0:
            print(f"step {step:4d} | loss {loss.item():.3f}")
        
        
    start = torch.zeros((1,1), dtype=torch.long, device=device)
    out = model.generate(start, max_new = 300)[0]
    print("\n bigrram sample (not will be correct words with any meaning )")
    print(data.decode(out.tolist()))
    print("""
        Generate gibeerish  content as it does not ahve any attention
        loss falls from 4.6 to around 2.5 
        Fix = let each position atten to all previous position  = > self attention
          """)