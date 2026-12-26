"""Split data/wikipedia.txt into short, deduplicated factual sentences for the
memory brain. Output: data/wiki_facts.txt (one fact per line)."""
import re

src = open("data/wikipedia.txt", encoding="utf-8").read()
src = re.sub(r"\s+", " ", src)

# sentence boundaries: . ! ? followed by a space + capital letter
parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", src)

seen, facts = set(), []
for p in parts:
    p = p.strip()
    if len(p) < 30 or len(p) > 220:   # too fragmentary or too broad
        continue
    if "{" in p or "}" in p or "[" in p or "]" in p:  # leftover markup
        continue
    if p in seen:
        continue
    seen.add(p)
    facts.append(p)

with open("data/wiki_facts.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(facts) + "\n")

print(f"wrote {len(facts)} facts to data/wiki_facts.txt")
ls = sorted(len(x) for x in facts)
print(f"len: median {ls[len(ls)//2]}, p90 {ls[int(len(ls)*0.9)]}, max {ls[-1]}")
print("--- samples ---")
for x in facts[:4]:
    print(" *", x[:110])