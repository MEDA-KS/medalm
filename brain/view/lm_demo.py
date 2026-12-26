"""Teach LanguageBrain a whole book — Alice in Wonderland — 15 full passes.

Watch the prose clean up: the demo prints a short sample after 1, 5, 10
and 15 epochs, so you see exactly what more training buys.
"""

from brain.model.brain_lm import LanguageBrain

SEED = "alice was beginning to get very tired of "


def load_book(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    start = text.find("*** START")
    end = text.find("*** END")
    if start != -1 and end != -1:
        text = text[start + len("*** START"):end]
    return text


def sample(brain, label, length=120, temperature=0.5):
    print(f"{label}\n  {brain.generate(SEED, length=length, temperature=temperature)}\n")


def nearest_letters(brain, target, n=4):
    """The characters whose embedding vectors sit closest to target's."""
    v = brain.embeddings[brain.char_to_id[target]]
    ranked = sorted(
        ((c, float(np.linalg.norm(brain.embeddings[i] - v)))
         for c, i in brain.char_to_id.items() if c != target),
        key=lambda kv: kv[1],
    )
    return " ".join(f"{c}({d:.2f})" for c, d in ranked[:n])


def main():
    book = load_book("data/alice.txt")
    print(f"Alice in Wonderland: {len(book):,} characters\n")

    brain = LanguageBrain(book, window=8, embed=16, hidden=128,
                          learning_rate=0.05, batch_size=256, seed=42)
    print("Teaching it the whole book, 15 full passes...")
    print("The last 10% is held out as validation — text it never trains on.\n")

    milestones = {1, 5, 10, 15}

    def report(epoch, loss, val_loss):
        if epoch in milestones:
            if val_loss is not None:
                print(f"--- after {epoch} epoch(s), train {loss:.4f} | val {val_loss:.4f} ---")
            else:
                print(f"--- after {epoch} epoch(s), loss {loss:.4f} ---")
            sample(brain, "  ")

    losses = brain.train(book, epochs=15, verbose=0, report=report,
                         validation_split=0.1)
    print(f"\nFinal train loss: {losses[0]:.4f} -> {losses[-1]:.4f}")
    print(f"Final val loss:   {brain.val_losses[0]:.4f} -> {brain.val_losses[-1]:.4f}")
    print("(Val = the last 10% of the book, unseen during training)\n")

    print("Full-length samples:")
    for label, temperature in [("careful (t=0.4):", 0.4), ("dreamy (t=0.9):", 0.9)]:
        sample(brain, label, length=220, temperature=temperature)

    print("What it thinks comes next after \"she was \" right now:")
    for char, prob in sorted(brain.predict_next("she was ").items(), key=lambda kv: -kv[1])[:8]:
        print(f"  {char!r}: {prob:.3f}")

    print("\nEmbeddings learned character neighbourhoods — closest to 'a':")
    print("  " + nearest_letters(brain, "a"))
    print("  closest to 't': " + nearest_letters(brain, "t"))

    brain.save("data/brain_alice.npz")
    print("\nSaved trained brain to data/brain_alice.npz")


if __name__ == "__main__":
    import numpy as np
    main()
