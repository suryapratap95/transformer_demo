import argparse
import torch
from data import CharData
from gpt import GPT

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="gpt.pt", help="checkpoint file to load")
    ap.add_argument("--prompts", default="", help="optional text to continue")
    ap.add_argument("--tokens", type=int, default=500, help="characters to be generated")
    args = ap.parse_args()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = CharData(device)
    
    
    model = GPT(data.vocab_size).to(device)
    try:
        model.load_state_dict(torch.load(args.ckpt, map_location=device))
    except FileNotFoundError:
        print("file not found, train with python gpt.py")
        return
    model.eval()
    print(f"loaded {args.ckpt} | params {sum(p.numel() for p in model.parameters()):,}\n")
    
    
    if args.prompts:
        ids = [data.stoi[c]for c in args.prompts if c in data.stoi]
        context = torch.tensor([ids or [0]], dtype=torch.long, device=device)
    else:
        context = torch.zeros((1,1), dtype=torch.long, device=device)
        
    out = model.generate(context, max_new=args.tokens)[0]
    print("=" * 80)
    print(data.decode(out))
    print("=" * 80)


if __name__ == "__main__":
    main()