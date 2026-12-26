"""brain — the MedaLM project (medacrew.com), organised as Model/View/Controller.

Run everything from one command:
    python -m brain train  <corpus> [options]
    python -m brain chat   <checkpoint>
    python -m brain demo

    M  brain.model    the brains (MLP, LanguageBrain, TransformerBrain, GPT)
    V  brain.view     how you talk to them (chat, demo)
    C  brain.train    build + train + data + the interactive agent
"""