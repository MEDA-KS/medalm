import re

t = open("data/holmes.txt", encoding="utf-8").read()
start = t.index("*** START OF THE PROJECT GUTENBERG EBOOK")
end = t.index("*** END OF THE PROJECT GUTENBERG EBOOK")
body = t[start:end]
# cut the START banner line itself
body = body.split("\n", 1)[1]
# keep it prose-only, strip the "THE ADVENTURES OF SHERLOCK HOLMES" headers once
body = re.sub(r"START OF THIS PROJECT GUTENBERG EBOOK.*", "", body, flags=re.S)
# Gutenberg headers per-chapter repeat the title on its own line; squash blank lines
body = re.sub(r"\n{3,}", "\n\n", body)
body = body.strip()

# count dialogue lines (lines starting/ending with quotes is rough; count occurrences of said/says)
words = body.split()
n_dialog = len(re.findall(r'"|\u201c', body))
n_said = len(re.findall(r"\bsaid\b|\bsays\b|\breplied\b", body, flags=re.I))

print(f"story chars: {len(body):,}")
print(f"quote marks: {n_dialog:,}  | 'said/says/replied': {n_said:,}")
print("---first 400---")
print(body[:400])
with open("data/holmes_clean.txt", "w", encoding="utf-8") as f:
    f.write(body)