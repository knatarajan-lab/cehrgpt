"""
Compare encoders of concept names (BioLORD-2023, SapBERT, Stella, ...) for generalising to unseen concepts.

A share of the concept tokens of a tokenizer is held out. For each held-out concept, its nearest visible concept
is found from the name embeddings alone, once per encoder, and that neighbour is scored on how well it stands in
for the held-out concept:

  relative@1      the neighbour is a parent, a child or a sibling of it in the OHDSI hierarchy
  same_domain@1   the neighbour is of the same domain
  learned_cos     cosine of the two in the embeddings a trained CEHR-GPT learned from the data
  learned_rank    where the neighbour ranks among all visible concepts by that cosine (1 = the closest)
  top10_overlap   share of the 10 nearest by name that are among the 10 nearest in the learned embeddings

With concept_synonym/ in the OHDSI folder (or --synonym_path), a synonym test is added: one other English name of
each concept is embedded, and it is scored on whether the concept it belongs to is the nearest of all concept names
(synonym@1), among the 10 nearest (synonym@10), and on the cosine of the two names (synonym_cos).

"random" (a random visible concept) and "learned" (the nearest in the learned embeddings, the best any encoder
can do on the learned scores) are printed as the floor and the ceiling.

Only summary numbers and concept names are printed and saved: no patient data is read.

    python -m cehrgpt.analysis.compare_concept_encoders --tokenizer_path TOKENIZER --model_path MODEL \
        --vocab_path OHDSI_DIR \
        --output_file results_concept_encoders.json [--synonym_path CONCEPT_SYNONYM]
"""

import argparse
import glob
import json
import os

import numpy as np
import polars as pl
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from cehrgpt.models.concept_name_encoder import ConceptNameEncoder

DEFAULT_ENCODERS = ["FremyCompany/BioLORD-2023", "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"]
SYNONYM_METRICS = ["synonym@1", "synonym@10", "synonym_cos"]
ENGLISH = 4180186
METRICS = ["relative@1", "same_domain@1", "learned_cos", "learned_rank", "top10_overlap"]


def read_synonyms(path: str, ids, names):
    """One English synonym per concept that differs from its name: the rows of the concepts and the synonyms."""
    path = os.path.expanduser(path)
    if path.lower().endswith((".csv", ".csv.gz", ".tsv")):
        # the file of Athena is tab separated and not quoted
        table = pl.scan_csv(path, separator="\t", quote_char=None, infer_schema_length=0)
    else:
        # one parquet file, or a folder of them
        table = pl.scan_parquet(glob.glob(os.path.join(path, "*.parquet")) if os.path.isdir(path) else path)
    table = (
        table.select(
            pl.col("concept_id").cast(pl.Int64),
            pl.col("concept_synonym_name").cast(pl.Utf8),
            pl.col("language_concept_id").cast(pl.Int64),
        )
        .filter((pl.col("language_concept_id") == ENGLISH) & pl.col("concept_id").is_in(ids.tolist()))
        .filter(pl.col("concept_synonym_name").is_not_null())
        .sort("concept_id", "concept_synonym_name")
        .collect()
    )
    row_of = {concept_id: row for row, concept_id in enumerate(ids.tolist())}
    rows, synonyms = [], []
    for concept_id, synonym, _ in table.iter_rows():
        row = row_of[concept_id]
        if (not rows or rows[-1] != row) and synonym.strip().lower() != names[row].strip().lower():
            rows.append(row)
            synonyms.append(synonym)
    return np.asarray(rows), synonyms


def score_synonyms(synonym_vectors, vectors, rows, chunk: int = 2048):
    """For each synonym: is its concept the nearest name, among the 10 nearest, and the cosine of the two names."""
    rows = torch.as_tensor(rows)
    closer, own = [], []
    for first in range(0, len(rows), chunk):
        similarity = synonym_vectors[first : first + chunk] @ vectors.T
        # the cosine to its own concept is read from the same product, so rounding cannot rank a concept below itself
        cosine = similarity[torch.arange(len(similarity)), rows[first : first + chunk]]
        closer.append((similarity > cosine[:, None]).sum(1))
        own.append(cosine)
    closer, own = torch.cat(closer), torch.cat(own)
    return np.stack([(closer == 0).float().numpy(), (closer < 10).float().numpy(), own.numpy()], axis=1)


def learned_embeddings(model_path: str, token_ids) -> torch.Tensor:
    """Unit vectors of the tokens in the input embedding table of a trained CEHR-GPT."""
    with safe_open(os.path.join(model_path, "model.safetensors"), framework="pt") as f:
        keys = [k for k in f.keys() if k.endswith("wte.weight") and "pretrained" not in k]
        if len(keys) != 1:
            raise ValueError(f"Expected one token embedding table in {model_path}, found {keys}")
        table = f.get_tensor(keys[0])
    return torch.nn.functional.normalize(table[token_ids].float(), dim=1)


def score(name_similarity, learned_similarity, held, visible, parents, domains):
    """One row of METRICS per held-out concept, for the neighbours given by name_similarity (held x visible)."""
    nearest = name_similarity.argmax(1)
    rows = torch.arange(len(held))
    cosine = learned_similarity[rows, nearest]
    rank = (learned_similarity <= cosine[:, None]).float().mean(1)
    k = min(10, len(visible))
    by_name = name_similarity.topk(k, dim=1).indices
    by_learned = learned_similarity.topk(k, dim=1).indices
    overlap = (by_name[:, :, None] == by_learned[:, None, :]).any(2).float().mean(1)
    relative, same_domain = [], []
    for h, n in zip(held.tolist(), visible[nearest].tolist()):
        up_h, up_n = parents.get(h, set()), parents.get(n, set())
        relative.append(float(n in up_h or h in up_n or bool(up_h & up_n)))
        same_domain.append(float(domains[h] == domains[n]))
    return np.stack([relative, same_domain, cosine.numpy(), rank.numpy(), overlap.numpy()], axis=1), nearest


def main(args):
    # the file of the tokenizer is read directly, so the tool also runs where only the encoders are installed
    vocab = Tokenizer.from_file(os.path.join(os.path.expanduser(args.tokenizer_path), "cehrgpt_tokenizer.json")).get_vocab()
    token_of = {int(token): token_id for token, token_id in vocab.items() if token.isdigit()}
    vocab_path = os.path.expanduser(args.vocab_path)
    concept = (
        pl.scan_parquet(glob.glob(os.path.join(vocab_path, "concept", "*.parquet")))
        .select(pl.col("concept_id").cast(pl.Int64), "concept_name", "domain_id")
        .filter(pl.col("concept_id").is_in(list(token_of)) & pl.col("concept_name").is_not_null())
        .unique("concept_id")
        .sort("concept_id")
        .collect()
    )
    ids = np.asarray(concept["concept_id"].to_list())
    names = concept["concept_name"].to_list()
    domains = concept["domain_id"].to_list()
    print(f"{len(ids)} of the {len(token_of)} concept tokens have a name in the concept table")

    # the parents of every concept, within the vocabulary or not: two concepts with a common parent are siblings
    pairs = (
        pl.scan_parquet(glob.glob(os.path.join(vocab_path, "concept_ancestor", "*.parquet")))
        .filter(
            (pl.col("min_levels_of_separation") == 1) & pl.col("descendant_concept_id").cast(pl.Int64).is_in(ids.tolist())
        )
        .select(pl.col("descendant_concept_id").cast(pl.Int64), pl.col("ancestor_concept_id").cast(pl.Int64))
        .collect()
    )
    index_of = {concept_id: i for i, concept_id in enumerate(ids.tolist())}
    parents = {}
    for child, parent in pairs.iter_rows():
        # a parent that is in the vocabulary is kept by its index, so it can be matched to a neighbour
        parents.setdefault(index_of[child], set()).add(index_of.get(parent, -parent))

    learned = learned_embeddings(os.path.expanduser(args.model_path), [token_of[c] for c in ids.tolist()])

    order = np.random.default_rng(args.seed).permutation(len(ids))
    cut = int(round(len(ids) * args.holdout_fraction))
    held, visible = torch.from_numpy(order[:cut]), torch.from_numpy(order[cut:])
    learned_similarity = learned[held] @ learned[visible].T
    print(f"{len(held)} concepts held out, {len(visible)} visible")

    # the groups the scores are averaged over: all, each domain, and thirds of the patient share if it is known
    groups = {"all": np.ones(len(held), dtype=bool)}
    held_domains = np.asarray(domains)[held.numpy()]
    for domain in sorted(set(held_domains.tolist())):
        if (held_domains == domain).sum() >= 50:
            groups[f"domain: {domain}"] = held_domains == domain
    stats_file = os.path.join(os.path.expanduser(args.tokenizer_path), "cehrgpt_concept_stats.json")
    if os.path.exists(stats_file):
        with open(stats_file) as f:
            shares = json.load(f)
        share = np.asarray([shares.get(str(c), 0.0) for c in ids[held.numpy()].tolist()])
        low, high = np.quantile(share, [1 / 3, 2 / 3])
        groups["frequency: rare third"] = share <= low
        groups["frequency: middle third"] = (share > low) & (share <= high)
        groups["frequency: common third"] = share > high

    generator = torch.Generator().manual_seed(args.seed)
    similarities = {
        "random": torch.rand(len(held), len(visible), generator=generator),
        "learned": learned_similarity,
    }
    # the synonyms of the vocabulary folder are used when no other path is given
    synonym_path = args.synonym_path or os.path.join(vocab_path, "concept_synonym")
    synonym_rows, synonyms = read_synonyms(synonym_path, ids, names) if os.path.exists(synonym_path) else ([], [])
    print(f"{len(synonyms)} concepts have another English name in {synonym_path}")
    synonym_groups = {"all": np.ones(len(synonyms), dtype=bool)}
    synonym_domains = np.asarray(domains)[synonym_rows] if synonyms else np.asarray([])
    for domain in sorted(set(synonym_domains.tolist())):
        if (synonym_domains == domain).sum() >= 50:
            synonym_groups[f"domain: {domain}"] = synonym_domains == domain
    synonym_results = []
    for encoder in args.encoders:
        vectors = ConceptNameEncoder(encoder, trust_remote_code=args.trust_remote_code).embed(
            names + synonyms, args.batch_size
        )
        vectors, synonym_vectors = vectors[: len(names)], vectors[len(names) :]
        similarities[encoder] = vectors[held] @ vectors[visible].T
        if synonyms:
            scores = score_synonyms(synonym_vectors, vectors, synonym_rows)
            for group, members in synonym_groups.items():
                row = {"encoder": encoder, "group": group, "n": int(members.sum())}
                row.update({m: round(float(scores[members, i].mean()), 4) for i, m in enumerate(SYNONYM_METRICS)})
                synonym_results.append(row)

    results, neighbours = [], {}
    for source, similarity in similarities.items():
        scores, nearest = score(similarity, learned_similarity, held, visible, parents, domains)
        neighbours[source] = visible[nearest].tolist()
        for group, members in groups.items():
            row = {"encoder": source, "group": group, "n": int(members.sum())}
            row.update({metric: round(float(scores[members, i].mean()), 4) for i, metric in enumerate(METRICS)})
            results.append(row)

    header = f"{'encoder':<48}{'group':<26}{'n':>7}" + "".join(f"{metric:>15}" for metric in METRICS)
    print("\n" + header)
    for row in results:
        print(f"{row['encoder'][-46:]:<48}{row['group']:<26}{row['n']:>7}" + "".join(f"{row[m]:>15.4f}" for m in METRICS))

    if synonym_results:
        print(f"\nSynonym test: {len(synonyms)} concepts with another English name")
        print(f"{'encoder':<48}{'group':<26}{'n':>7}" + "".join(f"{metric:>15}" for metric in SYNONYM_METRICS))
        for row in synonym_results:
            values = "".join(f"{row[m]:>15.4f}" for m in SYNONYM_METRICS)
            print(f"{row['encoder'][-46:]:<48}{row['group']:<26}{row['n']:>7}" + values)

    print("\nNearest visible concept of some held-out concepts")
    examples = []
    for position in range(min(args.num_examples, len(held))):
        example = {"held_out": names[held[position]]}
        example.update({source: names[found[position]] for source, found in neighbours.items() if source != "random"})
        examples.append(example)
        print("\n".join(f"  {key[-46:]:<48}{value}" for key, value in example.items()) + "\n")

    if args.output_file:
        with open(os.path.expanduser(args.output_file), "w") as f:
            # one row per line, so the file stays short to read
            f.write("[\n" + ",\n".join(json.dumps(row) for row in results + synonym_results + examples) + "\n]\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare encoders of concept names on held-out concepts")
    parser.add_argument("--tokenizer_path", required=True, help="Folder of the CEHR-GPT tokenizer")
    parser.add_argument("--model_path", required=True, help="Folder of a trained CEHR-GPT with model.safetensors")
    parser.add_argument("--vocab_path", required=True, help="OHDSI folder with concept/ and concept_ancestor/ as parquet")
    parser.add_argument("--encoders", nargs="+", default=DEFAULT_ENCODERS, help="Encoders of the Hugging Face hub")
    parser.add_argument("--trust_remote_code", action="store_true", help="Needed by encoders that ship their own code")
    parser.add_argument("--synonym_path", default=None, help="concept_synonym: a parquet file, a folder of parquet files, or the CSV of Athena")
    parser.add_argument("--holdout_fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_examples", type=int, default=20)
    parser.add_argument("--output_file", default=None, help="Where to save the table and the examples as JSON")
    main(parser.parse_args())
