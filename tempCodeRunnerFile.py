# ============================
#   PART 2 - TF / IDF / TF-IDF
# ============================

from pyspark import SparkContext
import os, json, re, math

def tokenize(t):
    return re.findall(r"\w+", t.lower())

def numeric_sort(doc):
    return int(doc[3:]) if doc.startswith("doc") else 999999

# ---------------------------------------
# Load Positional Index from Part 1
# ---------------------------------------

pos_path = "positional_index_output/positional_index.txt"

if not os.path.exists(pos_path):
    print("ERROR: Run Part 1 first!")
    exit()

# Convert positional index file to dictionary
pos_index = {}
current_term = None

with open(pos_path, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line.startswith("<"):
            current_term = line[2:].strip()
            pos_index[current_term] = {}
        elif line.startswith("doc"):
            doc, rest = line.split(":")
            positions = rest.replace(";", "").strip()
            if positions:
                pos_list = [int(x.strip()) for x in positions.split(",")]
            else:
                pos_list = []
            pos_index[current_term][doc] = pos_list

# ---------------------------------------
# Get sorted terms & docs
# ---------------------------------------

terms = sorted(pos_index.keys())
docs = sorted({doc for term in pos_index for doc in pos_index[term]}, key=numeric_sort)

# ---------------------------------------
# Compute TF Matrix (Term × Doc)
# ---------------------------------------

TF = {term: {doc: 0 for doc in docs} for term in terms}

for term in pos_index:
    for doc in pos_index[term]:
        TF[term][doc] = len(pos_index[term][doc])

print("\n===================== TERM FREQUENCY (TF) =====================\n")

header = "TERM".ljust(15) + "".join([d.ljust(10) for d in docs])
print(header)
print("-" * len(header))

for term in terms:
    row = term.ljust(15)
    for d in docs:
        row += str(TF[term][d]).ljust(10)
    print(row)

# ---------------------------------------
# Compute IDF
# ---------------------------------------

N = len(docs)
IDF = {}

for term in terms:
    df = sum(1 for d in docs if TF[term][d] > 0)
    IDF[term] = math.log(N / df, 10) if df else 0

print("\n===================== IDF =====================\n")

for term in terms:
    print(f"{term.ljust(15)} {IDF[term]:.6f}")

# ---------------------------------------
# Compute TF-IDF Matrix
# ---------------------------------------

print("\n===================== TF-IDF MATRIX =====================\n")

header = "TERM".ljust(15) + "".join([d.ljust(10) for d in docs])
print(header)
print("-" * len(header))

for term in terms:
    row = term.ljust(15)
    for d in docs:
        score = TF[term][d] * IDF[term]
        row += f"{score:.3f}".ljust(10)
    print(row)

# ---------------------------------------
# SEARCH ENGINE (Phrase + Boolean Query)
# ---------------------------------------

def phrase_query(pos_index, phrase):
    """Return documents where the phrase appears exactly (consecutive positions)."""
    terms = tokenize(phrase)
    if not terms:
        return []

    first = terms[0]

    if first not in pos_index:
        return []

    results = []

    for doc in pos_index[first]:

        positions = pos_index[first][doc]

        for p in positions:

            ok = True
            for i in range(1, len(terms)):
                t = terms[i]
                if t not in pos_index or doc not in pos_index[t]:
                    ok = False
                    break
                if (p + i) not in pos_index[t][doc]:
                    ok = False
                    break

            if ok:
                results.append(doc)
                break

    return results


def boolean_query(pos_index, query):
    """Support AND, OR, NOT between phrase queries."""
    tokens = re.findall(r'"[^"]+"|\S+', query)

    # Remove quotes
    parsed = []
    for t in tokens:
        if t.startswith('"') and t.endswith('"'):
            parsed.append(t[1:-1])
        else:
            parsed.append(t.lower())

    stack = []
    i = 0

    while i < len(parsed):

        tok = parsed[i]

        if tok == "and":
            A = set(stack.pop())
            B = set(phrase_query(pos_index, parsed[i+1]))
            stack.append(list(A & B))
            i += 2

        elif tok == "or":
            A = set(stack.pop())
            B = set(phrase_query(pos_index, parsed[i+1]))
            stack.append(list(A | B))
            i += 2

        elif tok == "not":
            A = set(stack.pop())
            B = set(phrase_query(pos_index, parsed[i+1]))
            stack.append(list(A - B))
            i += 2

        else:
            stack.append(phrase_query(pos_index, tok))
            i += 1

    return stack[0] if stack else []


# ---------------------------------------
# Build TF-IDF vectors for docs
# ---------------------------------------

tfidf = {doc: {} for doc in docs}

for term in terms:
    for doc in docs:
        tfidf[doc][term] = TF[term][doc] * IDF[term]     # full vector


# ---------------------------------------
# Cosine Similarity
# ---------------------------------------

def cosine(v1, v2):
    dot = sum(v1[t] * v2.get(t, 0) for t in v1)
    n1 = math.sqrt(sum(v1[t] ** 2 for t in v1))
    n2 = math.sqrt(sum(v2[t] ** 2 for t in v2))
    return 0 if n1 == 0 or n2 == 0 else dot / (n1 * n2)


# ---------------------------------------
# INTERACTIVE SEARCH
# ---------------------------------------

print("\n===================== SEARCH ENGINE READY =====================")

while True:
    q = input('\nEnter query (or "exit"): ')
    if q.lower() == "exit":
        break

    # matched docs
    matched = boolean_query(pos_index, q)

    if not matched:
        print("No matching documents.")
        continue

    print("\nMatched docs:", matched)

    # Build query vector
    q_terms = tokenize(q)
    q_tf = {t: q_terms.count(t) for t in set(q_terms)}
    q_vec = {t: q_tf[t] * IDF.get(t, 0) for t in q_tf}

    # Rank by similarity
    ranking = []
    for doc in matched:
        sim = cosine(q_vec, tfidf[doc])
        ranking.append((doc, sim))

    ranking.sort(key=lambda x: x[1], reverse=True)

    print("\n=== RANKING ===")
    for doc, score in ranking:
        print(f"{doc} -> {score:.4f}")