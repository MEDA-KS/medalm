"""Train TransformerBrain on a corpus and compare against the MLP brain.

Usage:
    python train_transformer.py alice        # quick sanity, data/alice.txt
    python train_transformer.py wiki         # data/wikipedia.txt (the real test)
    python train_transformer.py <file>       # any text file

The old MLP brain (LanguageBrain) hit a val loss of ~1.87 on both Alice
(window 8) and Wikipedia (window 24). A transformer must do better on the
same data and split, because attention is the missing long-memory mechanism.
"""

import time
from brain.model.brain_transformer import TransformerBrain


def load(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def probe(brain, seed, n=5):
    top = sorted(brain.predict_next(seed).items(), key=lambda kv: -kv[1])[:n]
    print(f"  after {seed!r}: "
          + "  ".join(f"{c}({p:.2f})" for c, p in top))


def run(corpus, out_path, *, window, embed=64, heads=4, layers=2, ff=256,
        batch_size=64, epochs=10, label=""):
    print(f"{label or corpus}: {len(corpus):,} chars, "
          f"window {window}, {layers} layers x {heads} heads, embed {embed}\n")

    brain = TransformerBrain(corpus, window=window, embed=embed, heads=heads,
                             layers=layers, ff=ff, batch_size=batch_size,
                             learning_rate=1e-3, seed=42)
    print("Last 5% held out as validation.\n")

    milestones = {1, 2, 4, 6, 8, 10}

    def report(epoch, loss, val_loss):
        if epoch in milestones:
            tail = (f"train {loss:.4f} | val {val_loss:.4f}"
                    if val_loss is not None else f"loss {loss:.4f}")
            print(f"--- after {epoch} epoch(s), {tail} ---")
            print("  sample: " + brain.generate("the ", length=120,
                                                temperature=0.5))
            probe(brain, "the earth")

    t0 = time.time()
    losses = brain.train(corpus, epochs=epochs, verbose=0, report=report,
                         validation_split=0.05)
    elapsed = time.time() - t0
    print(f"\n[{elapsed:.0f}s total, {elapsed/epochs:.0f}s/epoch]")
    print(f"Final train loss: {losses[0]:.4f} -> {losses[-1]:.4f}")
    print(f"Final val loss:   {brain.val_losses[0]:.4f} -> "
          f"{brain.val_losses[-1]:.4f}")

    print("\nMemory probes:")
    for seed in ["the earth ", "one of the most ", "in the united states ",
                 "a biochemical ", "the twenty "]:
        probe(brain, seed)

    print("\nGenerated prose (t=0.5):")
    print("  " + brain.generate("the history of ", length=200, temperature=0.5))

    brain.save(out_path)
    print(f"\nSaved to {out_path}")


def main():
    import sys
    if len(sys.argv) > 1 and sys.argv[1] in ("alice", "wiki"):
        which = sys.argv[1]
    elif len(sys.argv) > 1:
        run(load(sys.argv[1]), "data/brain_from_file.npz",
            window=32, label=sys.argv[1])
        return
    else:
        which = "alice"

    if which == "alice":
        run(load("data/alice.txt"), "data/brain_alice_transformer.npz",
            window=32, epochs=10, label="Alice")
    else:
        run(load("data/wikipedia.txt"), "data/brain_wiki_transformer.npz",
            window=24, epochs=10, label="Wikipedia")


if __name__ == "__main__":
    main()