from __future__ import annotations

import collections
import os
from typing import Any, Dict, Iterable, Optional, Set, Union

import polars as pl
from datasets import Dataset

from cehrgpt.gpt_utils import is_clinical_event


# Adapted from femr.ontology
def _get_all_codes_map(batch: Dict[str, Any]) -> Dict[str, Any]:
    result = set()
    for concept_ids in batch["concept_ids"]:
        for concept_id in concept_ids:
            if is_clinical_event(concept_id, meds=True):
                result.add(concept_id)
    return {"unique_concept_ids": list(result)}


def _meds_code(code: pl.Expr) -> pl.Expr:
    # The MEDS conversion writes the whitespace of a code as "_" (replace_escape_chars)
    return code.str.replace_all(r"\s+", "_")


class Ontology:
    def __init__(self, vocab_path: str, code_metadata_path: Optional[str] = None):
        """Create an Ontology from an Athena download and an optional meds Code Metadata structure.

        NOTE: This is an expensive operation.
        It is recommended to create an ontology once and then save/load it as necessary.
        """
        # Load from code metadata
        self.parents_map: Dict[str, Set[str]] = collections.defaultdict(set)
        self.concept_vocabulary_map: Dict[str, str] = collections.defaultdict(str)
        self.concept_domain_map: Dict[str, str] = collections.defaultdict(str)
        self.dataset_concept_ids: Set[str] = set()
        # The VOCAB/code of each concept and back. prune_to_dataset resolves the tokens of a
        # MEDS dataset with them and empties them afterwards
        self.concept_code_map: Dict[str, str] = {}
        self.code_concept_id_map: Dict[str, str] = {}

        # Load from the athena path ...
        concept = pl.scan_parquet(os.path.join(vocab_path, "concept/*parquet"))
        vocabulary_id_col = pl.col("vocabulary_id")
        concept_id_col = pl.col("concept_id").cast(pl.String)
        domain_id_col = pl.col("domain_id").cast(pl.String)

        processed_concepts = (
            concept.select(
                concept_id_col,
                domain_id_col,
                vocabulary_id_col,
                pl.col("standard_concept").is_null(),
                _meds_code(vocabulary_id_col + "/" + pl.col("concept_code")).alias("code"),
            )
            .collect()
            .rows()
        )

        non_standard_concepts = set()

        for concept_id, domain_id, vocabulary_id, is_non_standard, code in processed_concepts:
            self.concept_code_map[concept_id] = code
            self.code_concept_id_map[code] = concept_id
            # We don't want to override code metadata
            if concept_id not in self.concept_vocabulary_map:
                self.concept_vocabulary_map[concept_id] = vocabulary_id

            if concept_id not in self.concept_domain_map:
                self.concept_domain_map[concept_id] = domain_id
            # We don't want to override code metadata
            if is_non_standard:
                non_standard_concepts.add(concept_id)

        relationship = pl.scan_parquet(
            os.path.join(vocab_path, "concept_relationship/*parquet")
        )
        relationship_id = pl.col("relationship_id")
        relationship = relationship.filter(
            relationship_id == "Maps to",
            pl.col("concept_id_1") != pl.col("concept_id_2"),
        )
        for concept_id_1, concept_id_2 in (
            relationship.select(
                pl.col("concept_id_1").cast(pl.String),
                pl.col("concept_id_2").cast(pl.String),
            )
            .collect()
            .rows()
        ):
            if concept_id_1 in non_standard_concepts:
                self.parents_map[concept_id_1].add(concept_id_2)

        ancestor = pl.scan_parquet(
            os.path.join(vocab_path, "concept_ancestor/*parquet")
        )
        ancestor = ancestor.filter(pl.col("min_levels_of_separation") == 1)
        for concept_id, parent_concept_id in (
            ancestor.select(
                pl.col("descendant_concept_id").cast(pl.String),
                pl.col("ancestor_concept_id").cast(pl.String),
            )
            .collect()
            .rows()
        ):
            self.parents_map[concept_id].add(parent_concept_id)

        if code_metadata_path:
            # As in femr, a code of the dataset's own (MIMIC's DIAGNOSIS//ICD//10//E119) joins the
            # ontology through its parent_codes. It takes the domain of its first known parent
            code_metadata = pl.read_parquet(code_metadata_path).select(
                _meds_code(pl.col("code")),
                pl.col("parent_codes").list.eval(_meds_code(pl.element())),
            )
            for code, parent_codes in code_metadata.rows():
                parents = [p for p in parent_codes or () if p and p != code]
                if not parents:
                    continue
                self.parents_map[code] = set(parents)
                for parent in parents:
                    concept_id = self.code_concept_id_map.get(parent)
                    if concept_id is not None:
                        self.concept_domain_map[code] = self.concept_domain_map[concept_id]
                        break
        self.all_parents_map: Dict[str, Set[str]] = {}

    def get_domain(self, concept_id: Union[str, int]) -> Optional[str]:
        return self.concept_domain_map.get(str(concept_id), None)

    def _icd_code_without_padded_zero(self, code: str) -> Optional[str]:
        """An ICD code padded with zeros (R50.20, I10.00) joins the ontology through the code without them (R50.2, I10)."""
        vocabulary, _, icd = code.partition("/")
        if vocabulary not in ("ICD10CM", "ICD10", "ICD9CM", "ICD9Proc"):
            return None
        candidates = [code[:-1], code.removesuffix(".00")] if code.endswith("0") else []
        if vocabulary == "ICD9CM" and icd.startswith("E") and icd[3:4] == ".":
            # An ICD9 E code has four characters before the dot: E91.00 is E910.0
            candidates.append(f"{vocabulary}/{icd[:3]}{icd[4:5]}.{icd[5:]}".rstrip("."))
        for candidate in candidates:
            if candidate in self.code_concept_id_map:
                return candidate
        return None

    def _add_code_nodes(self, codes: Set[str]) -> None:
        """Give the VOCAB/code tokens of a MEDS dataset and their ancestors nodes of their own."""
        pending, seen = list(codes), set()
        while pending:
            code = pending.pop()
            if code in seen:
                continue
            seen.add(code)
            concept_id = self.code_concept_id_map.get(code)
            if concept_id is None and code not in self.parents_map:
                parent = self._icd_code_without_padded_zero(code)
                if parent:
                    self.parents_map[code] = {parent}
                    self.concept_domain_map[code] = self.concept_domain_map[
                        self.code_concept_id_map[parent]
                    ]
            if concept_id is not None:
                self.concept_domain_map[code] = self.concept_domain_map[concept_id]
                self.concept_vocabulary_map[code] = self.concept_vocabulary_map[concept_id]
                if code not in self.parents_map:
                    self.parents_map[code] = {
                        self.concept_code_map.get(parent, parent)
                        for parent in self.parents_map.get(concept_id, ())
                    }
            pending.extend(self.parents_map.get(code, ()))
        # The nodes are all the dataset needs, and the pickled ontology has to stay small
        self.concept_code_map, self.code_concept_id_map = {}, {}

    def prune_to_dataset(
        self,
        dataset: Dataset,
        remove_ontologies: Optional[Set[str]] = None,
        num_proc: int = 4,
        batch_size: int = 1024,
    ) -> None:
        remove_ontologies = remove_ontologies or set()
        concept_dataset = dataset.select_columns(["concept_ids"])
        mapped_dataset = concept_dataset.map(
            _get_all_codes_map,
            batched=True,
            batch_size=batch_size,
            remove_columns=concept_dataset.column_names,
            num_proc=num_proc,
            # No cache file is left next to the dataset
            keep_in_memory=True,
        )
        valid_concept_ids = set(mapped_dataset["unique_concept_ids"])
        self._add_code_nodes(valid_concept_ids)
        self.dataset_concept_ids = valid_concept_ids
        all_parents = set()
        for concept_id in valid_concept_ids:
            all_parents |= self.get_all_parents(concept_id)

        def is_valid(c: str):
            ontology = self.concept_vocabulary_map.get(c, "")
            return (c in valid_concept_ids) or (
                (ontology not in remove_ontologies) and (c in all_parents)
            )

        retained_concept_ids = valid_concept_ids | {
            concept_id for concept_id in all_parents if is_valid(concept_id)
        }

        # Prune each map according to its value type. The previous implementation treated
        # vocabulary-name strings as collections of concept IDs and replaced them with sets of
        # characters. Besides corrupting the metadata, that made subsequent is_valid calls depend
        # on the unordered iteration order of parents_map.
        self.parents_map = collections.defaultdict(
            set,
            {
                concept_id: {
                    parent
                    for parent in parents
                    if parent in retained_concept_ids
                }
                for concept_id, parents in self.parents_map.items()
                if concept_id in retained_concept_ids
            },
        )
        self.concept_vocabulary_map = collections.defaultdict(
            str,
            {
                concept_id: vocabulary
                for concept_id, vocabulary in self.concept_vocabulary_map.items()
                if concept_id in retained_concept_ids
            },
        )
        self.concept_domain_map = collections.defaultdict(
            str,
            {
                concept_id: domain
                for concept_id, domain in self.concept_domain_map.items()
                if concept_id in retained_concept_ids
            },
        )

        self.all_parents_map = {}

        # Prime the pump
        for concept_id in self.parents_map.keys():
            self.get_all_parents(concept_id)

    def get_parents(self, code: str) -> Iterable[str]:
        """Get the parents for a given code."""
        return self.parents_map.get(code, set())

    def get_all_parents(self, code: str) -> Set[str]:
        """Get all parents, including through the ontology."""
        if code not in self.all_parents_map:
            result = {code}
            for parent in self.parents_map.get(code, set()):
                result |= self.get_all_parents(parent)
            self.all_parents_map[code] = result

        return self.all_parents_map[code]
