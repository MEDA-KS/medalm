"""Honest, laptop-sized comparison: TransformerBrain vs LanguageBrain.

Both models train on the SAME slice of Wikipedia, SAME window, SAME
validation split, SAME number of epochs. The only difference is the
architecture (attention vs. no attention). If attention is the missing
long-memory mechanism, the transformer's validation loss should end up
lower on identical, unseen text.

Usage: python compare_transformer.py [slice_chars] [epochs]
Saves the transformer to data/brain_wiki_transformer.npz and prints a
comparison table + a JSON of the curves for the chart.
"""

import json
import sys
import time

from brain.model.brain_lm import LanguageBrain
from brain.model.brain_transformer import TransformerBrain


def load(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def main():
    slice_chars = int(sys.argv[1]) if len(sys.argv) > 1 else 160_000
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    corpus = load("data/wikipedia.txt")[:slice_chars]
    print(f"Wikipedia slice: {len(corpus):,} chars | window 24 | "
          f"{epochs} epochs | last 5% held out for validation\n")

    def run(brain, name):
        curves = {"train": [], "val": []}
        t0 = time.time()
        def report(epoch, loss, val):
            curves["train"].append(round(loss, 4))
            curves["val"].append(round(val, 4) if val else None)
            print(f"  {name} epoch {epoch}/{epochs}   "
                  f"train {loss:.4f}   val {val:.4f}")
        brain.train(corpus, epochs=epochs, verbose=0, report=report,
                    validation_split=0.05)
        el = time.time() - t0
        print(f"  {name}: {el:.0f}s\n")
        return curves

    print("--- MLP (LanguageBrain, no attention) ---")
    mlp = LanguageBrain(corpus, window=24, embed=16, hidden=128,
                        learning_rate=0.05, batch_size=256, seed=42)
    mlp_curves = run(mlp, "MLP")
    mlp_val = mlp.val_losses[-1]

    print("--- Transformer (attention) ---")
    tf = TransformerBrain(corpus, window=24, embed=48, heads=4, layers=2,
                          ff=192, learning_rate=1e-3, batch_size=256, seed=42)
    tf_curves = run(tf, "TF")
    tf_val = tf.val_losses[-1]

    print("=" * 52)
    print(f"Val loss on identical held-out text:")
    print(f"  MLP          : {mlp_val:.4f}")
    print(f"  Transformer  : {tf_val:.4f}")
    print(f"  improvement  : {mlp_val - tf_val:+.4f}")
    print("=" * 52)

    tf.save("data/brain_wiki_transformer.npz")
    print("Saved transformer to data/brain_wiki_transformer.npz")
    with open("data/compare_curves.json", "w") as f:
        json.dump({"mlp": mlp_curves, "transformer": tf_curves}, f)
    print("Curves written to data/compare_curves.json")


if __name__ == "__main__":
    main()