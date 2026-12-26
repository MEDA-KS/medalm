"""Honest test: does dialogue data help conversation?

Same transformer, SAME window, SAME split, SAME size slice, SAME epochs —
but train one on sunshine-story (Sherlock Holmes, full of dialogue) and
one on encyclopedic prose (Wikipedia). If "talk" vocabulary compresses
better, the dialogue brain's val loss on unseen text should be lower.
"""
import sys, time
from brain.model.brain_transformer import TransformerBrain

def load(p):
    return open(p, encoding="utf-8").read()

SLICE = int(sys.argv[1]) if len(sys.argv) > 1 else 220_000
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 6

holmes = load("data/holmes_clean.txt")[:SLICE]
wiki   = load("data/wikipedia.txt")[:SLICE]
print(f"Homes {len(holmes):,}  |  Wiki {len(wiki):,}  |  "
      f"window 24, {EPOCHS} epochs, last 5% held out\n")

def run(corpus, name, out):
    b = TransformerBrain(corpus, window=24, embed=48, heads=4, layers=2,
                         ff=192, learning_rate=1e-3, batch_size=256, seed=42)
    t0 = time.time()
    def report(ep, loss, val):
        print(f"  {name} epoch {ep}/{EPOCHS}  train {loss:.4f}  val {val:.4f}")
    b.train(corpus, epochs=EPOCHS, verbose=0, report=report,
            validation_split=0.05)
    print(f"  {name}: {time.time()-t0:.0f}s")
    b.save(out)
    return b.val_losses[-1]

print("--- Transformer on SHERLOCK HOLMES (dialogue) ---")
hv = run(holmes, "Holmes", "data/brain_holmes_transformer.npz")
print("\n--- Transformer on WIKIPEDIA (prose) ---")
wv = run(wiki, "Wiki", "data/brain_wiki_compare.npz")

print("="*52)
print(f"Val loss (lower = fits unseen text better):")
print(f"  Holmes   : {hv:.4f}")
print(f"  Wikipedia: {wv:.4f}")
print(f"  delta    : {hv-wv:+.4f}")
print("="*52)