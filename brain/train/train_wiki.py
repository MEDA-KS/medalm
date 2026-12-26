"""Train LanguageBrain on the Wikipedia corpus (data/wikipedia.txt).

Window 24 (Alice used 8): with ~15x more data the brain can finally afford
to look farther back. The last 5% of the corpus is held out as validation.
Saves data/brain_wiki.npz, then probes what it remembers.
"""

from brain.model.brain_lm import LanguageBrain


def load(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def probe(brain, seed, n=5):
    top = sorted(brain.predict_next(seed).items(), key=lambda kv: -kv[1])[:n]
    print(f"  after {seed!r}: "
          + "  ".join(f"{c}({p:.2f})" for c, p in top))


def main():
    corpus = load("data/wikipedia.txt")
    n_articles = corpus.count("\n\n") + 1
    print(f"Wikipedia corpus: {len(corpus):,} characters, ~{n_articles} articles\n")

    brain = LanguageBrain(corpus, window=24, embed=16, hidden=128,
                          learning_rate=0.05, batch_size=256, seed=42)
    print("Window 24 (Alice used 8). Last 5% held out as validation.\n")

    milestones = {1, 2, 4, 6, 8, 10}

    def report(epoch, loss, val_loss):
        if epoch in milestones:
            tail = (f"train {loss:.4f} | val {val_loss:.4f}"
                    if val_loss is not None else f"loss {loss:.4f}")
            print(f"--- after {epoch} epoch(s), {tail} ---")
            print("  sample: " + brain.generate("the ", length=140,
                                                temperature=0.5))
            probe(brain, "the earth")
            probe(brain, "one of the most")

    losses = brain.train(corpus, epochs=10, verbose=0, report=report,
                         validation_split=0.05)

    print(f"\nFinal train loss: {losses[0]:.4f} -> {losses[-1]:.4f}")
    print(f"Final val loss:   {brain.val_losses[0]:.4f} -> {brain.val_losses[-1]:.4f}")

    print("\nMemory probes:")
    for seed in ["the earth ", "one of the most ", "in the united states ",
                 "a biochemical ", "the twenty "]:
        probe(brain, seed)

    print("\nGenerated prose (t=0.5):")
    print("  " + brain.generate("the history of ", length=220, temperature=0.5))
    print("\nGenerated prose (t=0.9):")
    print("  " + brain.generate("the history of ", length=220, temperature=0.9))

    brain.save("data/brain_wiki.npz")
    print("\nSaved trained brain to data/brain_wiki.npz")


if __name__ == "__main__":
    main()