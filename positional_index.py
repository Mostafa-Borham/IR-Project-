# ============================
#     PART 1 - Positional Index
# ============================

from pyspark import SparkContext
import os, re, shutil
from collections import defaultdict

def tokenize(text):
    return re.findall(r"\w+", text.lower())

def doc_name(path):
    base = os.path.basename(path)
    n = re.search(r"(\d+)", base)
    return f"doc{int(n.group(1))}" if n else base

if __name__ == "__main__":

    sc = SparkContext("local", "PositionalIndex")

    dataset = "project_dataSet-1"
    output_dir = "positional_index_output"

    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)

    # Read dataset
    files_rdd = sc.wholeTextFiles(dataset)

    # Normalize doc names
    docs_rdd = files_rdd.map(lambda x: (doc_name(x[0]), tokenize(x[1])))

    # Build positional index
    pos_pairs = docs_rdd.flatMap(
        lambda doc: [(term, (doc[0], i)) for i, term in enumerate(doc[1])]
    )

    grouped = pos_pairs.groupByKey().mapValues(list).collect()

    # Build dict: term -> {doc: [positions]}
    pos_index = {}
    for term, occs in grouped:
        pos_index[term] = defaultdict(list)
        for doc, pos in occs:
            pos_index[term][doc].append(pos)

    # -------- Format the final output in ONE file --------

    os.makedirs(output_dir, exist_ok=True)
    final_path = os.path.join(output_dir, "positional_index.txt")

    with open(final_path, "w", encoding="utf-8") as f:
        for term in sorted(pos_index.keys()):
            f.write(f"< {term}\n")
            for doc in sorted(pos_index[term].keys(), key=lambda x: int(x[3:])):
                positions = ", ".join(str(p) for p in sorted(pos_index[term][doc]))
                f.write(f"{doc}: {positions};\n")
            f.write(">\n\n")

    print("Positional Index Created Successfully → positional_index_output/positional_index.txt")
    sc.stop()