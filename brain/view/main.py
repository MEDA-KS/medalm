"""Teach Brain the XOR problem.

XOR is special: a single neuron cannot learn it (it's not linearly
separable — one line can't separate the answers). A network with a
hidden layer can. It's the classic "prove the brain is more than a
single switch" demo.
"""

from brain.model.brain import Brain

# XOR truth table: 1 only when the two inputs differ.
XOR_DATASET = [
    ((0, 0), (0,)),
    ((0, 1), (1,)),
    ((1, 0), (1,)),
    ((1, 1), (0,)),
]


def main():
    print("Creating Brain with 2 inputs, 3 hidden neurons, 1 output...")
    brain = Brain([2, 3, 1], learning_rate=0.5, seed=42)

    print("Teaching XOR...")
    errors = brain.train(XOR_DATASET, epochs=2000)
    print(f"Error after 1 epoch:   {errors[0]:.4f}")
    print(f"Error after 1000:      {errors[1000]:.4f}")
    print(f"Error after 2000:      {errors[-1]:.4f}")

    print("\nFinal answers (round to 0 or 1):")
    all_correct = True
    for inputs, expected in XOR_DATASET:
        prediction = brain.predict(inputs)
        answer = round(prediction[0])
        mark = "✓" if answer == expected[0] else "✗"
        if answer != expected[0]:
            all_correct = False
        print(f"  {inputs} -> {prediction[0]:.4f}  (expected {expected[0]}) {mark}")

    print(f"\nBrain learned XOR: {'YES' if all_correct else 'not yet'}")


if __name__ == "__main__":
    main()
