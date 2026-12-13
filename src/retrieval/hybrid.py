import re
from collections import defaultdict
from difflib import SequenceMatcher

from src.graph.neo4j_store import (
    ENTITY_LABELS,
    FULLTEXT_INDEX_NAME,
    RELATIONSHIP_TYPES,
    VECTOR_INDEXES,
)
from src.retrieval.embeddings import EMBEDDING_DIMENSIONS, load_sentence_transformer


ROOT_LABELS = {"Disease", "Workflow", "Guideline"}
GRAPH_LABELS = tuple(dict.fromkeys((
    *(label for label in ENTITY_LABELS if label not in ROOT_LABELS),
    "ClinicalChunk",
)))
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "of", "on", "or", "should",
    "the", "to", "what", "when", "where", "which", "who", "with", "you",
}
INTENT_TERMS = {
    "diagnosis", "diagnose", "diagnostic", "test", "tests", "investigation",
    "investigations", "treat", "treatment", "treatments", "management",
    "manage", "referral", "refer", "contraindication", "contraindications",
    "symptoms", "symptom", "red", "flags", "screening", "therapy", "managed",
    "emergency", "urgent", "urgently", "danger", "sign", "signs",
}
POPULATION_TERMS = {
    "pediatric": ("pediatric", "paediatric", "child", "children", "infant"),
    "pregnancy": ("pregnancy", "pregnant", "antenatal", "gestational", "postpartum"),
    "neonatal": ("neonatal", "newborn", "newborns", "neonate", "neonates"),
    "adult": ("adult", "adults"),
    "elderly": ("elderly", "older adult", "geriatric"),
}
INTENT_PATTERNS = {
    "diagnosis": re.compile(
        r"\b(diagnos|investigat|test|screen|workup|work-up|evaluat|assess)\w*\b"
    ),
    "treatment": re.compile(r"\b(treat|management|manage|therapy|regimen|dose)\w*\b"),
    "referral": re.compile(r"\b(referr?al|refer|transfer|tertiary care)\w*\b"),
    "contraindication": re.compile(r"\b(contraindicat|avoid|unsafe)\w*\b"),
    "red_flag": re.compile(r"\b(red flag|danger sign|emergency|urgent)\w*\b"),
    "presentation": re.compile(r"\b(symptom|present|sign|clinical finding)\w*\b"),
}
SYNONYMS = {
    "heart attack": ("myocardial infarction",),
    "myocardial infarction": ("heart attack",),
    "st elevation": ("stemi",),
    "non st elevation": ("nstemi",),
    "high blood pressure": ("hypertension",),
    "high bp": ("hypertension",),
    "blood pressure": ("hypertension",),
    "tb": ("tuberculosis",),
    "tuberculosis": ("tb",),
    "fits": ("epilepsy", "seizures"),
    "seizure": ("epilepsy", "fits"),
    "kidney stones": ("renal stones", "ureteric stones"),
    "kidney stone": ("renal stones", "ureteric stones"),
    "uti": ("urinary tract infection",),
    "loose stools": ("diarrhea", "diarrhoea"),
    "diarrhoea": ("diarrhea",),
    "high sugar": ("diabetes",),
    "heart failure": ("cardiac failure", "congestive heart failure"),
    "postpartum bleeding": ("post partum haemorrhage", "postpartum haemorrhage", "pph"),
    "itchy wheals": ("urticaria",),
    "hives": ("urticaria",),
    "acne and rosacea": ("acne rosacea", "acne roseacea"),
    "gastrointestinal bleeding": ("gastrointestinal bleed", "gi bleed"),
    "gi bleeding": ("gastrointestinal bleed",),
    "heart attack with st elevation": ("stemi",),
    "antibiotics": ("antimicrobial use",),
    "dermatophyte": ("dermatophytosis",),
    "feeding": ("feeds",),
    "newborns": ("newborn", "neonatal"),
    "common clinical syndromes": ("common syndromes",),
    "antenatal diagnostic": ("antenatal diagnosis",),
    "bradyarythmia": ("bradyarrythmias",),
    "drug doses": ("drug dosages",),
    "obsessive compulsive": ("ocd",),
}
QUERY_CONTEXT_TERMS = {
    "adult", "adults", "child", "children", "clinical", "guideline", "guidelines",
    "icmr", "patient", "patients", "workflow", "workflows", "care", "pathway",
    "approach", "assessment", "assess", "find", "provide", "available", "used",
    "use", "recommend", "recommended", "recommendation", "recognition", "initial",
    "strategy", "applies", "disease", "based", "according", "indication",
    "indications", "during", "suspected", "diagnosed", "evaluated", "evaluate",
    "require", "requires", "provided", "covers", "continued", "recognized",
    "treated", "monitoring", "guidance",
    "acute", "chronic", "syndrome", "syndromes",
    "symptomatic", "dizziness", "recommendations", "initiating", "correction",
}
GENERIC_POPULATION_TOKENS = {
    "adult", "adults", "child", "children", "infant", "pediatric", "paediatric",
    "neonatal", "elderly", "geriatric", "older",
}
NON_HUMAN_TERMS = {
    "animal", "animals", "canine", "cat", "cats", "dog", "dogs", "equine",
    "feline", "veterinary",
}
INTENT_LABELS = {
    "diagnosis": {"Disease", "ClinicalFinding", "DiagnosticTest", "ICD10Code"},
    "treatment": {"Medication", "Treatment", "Recommendation"},
    "referral": {"ReferralCriteria", "RedFlag"},
    "contraindication": {"Contraindication"},
    "red_flag": {"RedFlag", "ReferralCriteria"},
    "presentation": {"Symptom", "ClinicalFinding"},
}
TRAVERSAL_QUERY = """
UNWIND $seeds AS seed_row
MATCH (seed)
WHERE seed.id = seed_row.id
MATCH path = (seed)-[rels*1..2]-(matched)
WHERE all(rel IN rels WHERE type(rel) IN $relationship_types)
  AND any(label IN labels(matched) WHERE label IN $target_labels)
OPTIONAL MATCH (matched)-[:SUPPORTED_BY]-(supported:ClinicalChunk)
WITH seed, matched, rels, seed_row.score AS seed_score,
     collect(DISTINCT supported)[0..5] AS supports
RETURN seed.id AS seed_id, labels(seed) AS seed_labels, seed.name AS seed_name,
       matched.id AS matched_id, labels(matched) AS matched_labels,
       matched.name AS matched_name,
       [rel IN rels | {
           type: type(rel),
           source_id: startNode(rel).id,
           target_id: endNode(rel).id
       }] AS relationships,
       [chunk IN supports | chunk.id] AS supported_ids,
       seed_score
ORDER BY seed_score DESC
LIMIT $limit
"""
DETAILS_QUERY = """
UNWIND $ids AS node_id
MATCH (n)
WHERE n.id = node_id
OPTIONAL MATCH (guideline:Guideline {document_id: n.document_id})
WITH n, head(collect(guideline)) AS guideline
OPTIONAL MATCH (guideline)-[:BELONGS_TO_SPECIALTY]-(specialty:Specialty)
WITH n, guideline, head(collect(specialty)) AS specialty
RETURN n.id AS id, labels(n) AS labels,
       properties(n)["name"] AS name,
       properties(n)["document_id"] AS document_id,
       coalesce(properties(n)["guideline_title"], properties(guideline)["name"]) AS document_title,
       properties(n)["page_number"] AS page,
       coalesce(properties(n)["text"], properties(n)["name"]) AS text,
       coalesce(properties(n)["specialty"], properties(guideline)["specialty"], specialty.name) AS specialty,
       coalesce(properties(n)["source_url"], properties(guideline)["source_url"]) AS source_url,
       coalesce(properties(n)["original_filename"], properties(guideline)["original_filename"]) AS filename,
       properties(guideline)["id"] AS guideline_id,
       properties(guideline)["name"] AS linked_guideline_title
"""
DOCUMENT_CHUNKS_QUERY = """
MATCH (chunk:ClinicalChunk)
WHERE chunk.document_id IN $document_ids
RETURN chunk.id AS id
ORDER BY chunk.document_id, chunk.page_number, chunk.id
LIMIT $limit
"""


def _normalize(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def analyze_question(question: str) -> dict:
    normalized = _normalize(question)
    tokens = re.findall(r"[a-z0-9]+", normalized)
    population = [
        qualifier for qualifier, terms in POPULATION_TERMS.items()
        if any(term in normalized for term in terms)
    ]
    intents = [
        intent for intent, pattern in INTENT_PATTERNS.items()
        if pattern.search(normalized)
    ]
    content_terms = [
        term for term in tokens
        if len(term) > 1 and term not in STOP_WORDS and term not in INTENT_TERMS
    ]
    entity_phrases = [
        f"{left} {right}"
        for left, right in zip(tokens, tokens[1:])
        if left not in STOP_WORDS
        and right not in STOP_WORDS
        and left not in INTENT_TERMS
        and right not in INTENT_TERMS
    ]
    synonym_phrases = []
    synonym_expansions = []
    for phrase, expansions in SYNONYMS.items():
        if phrase == "st elevation" and "non st elevation" in normalized:
            continue
        if phrase in normalized:
            synonym_phrases.append(phrase)
            synonym_expansions.extend(expansions)
    terms = [
        *content_terms,
        *(
            token
            for expansion in synonym_expansions
            for token in _normalize(expansion).split()
        ),
    ]
    topic_terms = [
        term for term in content_terms
        if term not in GENERIC_POPULATION_TOKENS and term not in QUERY_CONTEXT_TERMS
    ]
    search_terms = list(dict.fromkeys(
        [
            *entity_phrases,
            *synonym_phrases,
            *synonym_expansions,
            *content_terms,
            *(term for term in terms if len(term) > 1),
        ]
    ))
    return {
        "normalized_question": normalized,
        "entity_terms": list(dict.fromkeys([*entity_phrases, *terms])),
        "entity_phrases": list(dict.fromkeys(entity_phrases)),
        "synonym_phrases": synonym_phrases,
        "synonym_expansions": list(dict.fromkeys(synonym_expansions)),
        "topic_terms": list(dict.fromkeys(topic_terms)),
        "corrected_terms": [],
        "search_terms": search_terms,
        "population_qualifiers": population,
        "clinical_intents": intents,
    }


def _fulltext_expression(terms: list[str]) -> str:
    safe_terms = []
    for term in terms:
        normalized = _normalize(term)
        if normalized and normalized not in safe_terms:
            safe_terms.append(normalized)
    return " OR ".join(f'"{term}"' for term in safe_terms[:24])


def _root_phrases(analysis: dict) -> list[str]:
    ignored = STOP_WORDS | INTENT_TERMS | QUERY_CONTEXT_TERMS | GENERIC_POPULATION_TOKENS
    phrases = [
        _normalize(raw_phrase)
        for raw_phrase in analysis["entity_phrases"]
        if any(term in analysis["topic_terms"] for term in _normalize(raw_phrase).split())
    ]
    for raw_phrase in (*analysis["synonym_phrases"], *analysis["synonym_expansions"]):
        phrase = _normalize(raw_phrase)
        if any(term not in ignored for term in phrase.split()):
            phrases.append(phrase)
    return list(dict.fromkeys(phrases))


def _node_exact_match(node: dict, analysis: dict) -> bool:
    name = _normalize(node.get("name") or "")
    if not name:
        return False
    return any(phrase in name for phrase in _root_phrases(analysis)) or any(
        len(term) >= 5 and term in name.split()
        for term in analysis["topic_terms"]
    )


def _is_fuzzy_typo(term: str, word: str) -> bool:
    return (
        term != word
        and term.rstrip("s") != word.rstrip("s")
        and SequenceMatcher(None, term, word).ratio() >= 0.86
    )


def _root_match_score(node: dict, analysis: dict) -> float:
    name = _normalize(node.get("name") or "")
    if not name:
        return 0.0
    query = analysis["normalized_question"]
    if "type 1" in query or "type1" in query:
        if "type 2" in name or "type2" in name or "type ii" in name:
            return 0.0
    if "type 2" in query or "type2" in query:
        type_one_roman = re.search(r"\btype i\b", name) and not re.search(
            r"\btype ii\b", name
        )
        if "type 1" in name or "type1" in name or type_one_roman:
            return 0.0
    phrases = list(dict.fromkeys((
        *_root_phrases(analysis),
        *analysis.get("corrected_terms", []),
    )))
    score = 0.0
    name_words = name.split()
    for raw_phrase in phrases:
        phrase = _normalize(raw_phrase)
        if not phrase:
            continue
        if (
            phrase == "st elevation"
            and "non st elevation" in analysis["normalized_question"]
        ):
            continue
        if name == phrase:
            score = max(score, 1.0)
        elif name.startswith(phrase + " "):
            score = max(score, 0.95 - 0.005 * max(0, len(name_words) - len(phrase.split())))
        elif phrase in name:
            score = max(score, 0.88 - 0.005 * max(0, len(name_words) - len(phrase.split())))
    topic_terms = analysis["topic_terms"]
    if topic_terms:
        matched = sum(term in name_words for term in topic_terms)
        fuzzy_matched = sum(
            any(
                _is_fuzzy_typo(term, word)
                for word in name_words
                if len(term) >= 5 and len(word) >= 4
            )
            and term not in name_words
            for term in topic_terms
        )
        coverage = (matched + fuzzy_matched) / len(topic_terms)
        if coverage >= 0.50:
            score = max(
                score,
                0.68 + 0.22 * coverage - 0.005 * max(0, len(name_words) - len(topic_terms)),
            )
    if "non st elevation" in analysis["normalized_question"]:
        if "stemi" in name and "nstemi" not in name:
            score = min(score, 0.2)
    elif "st elevation" in analysis["normalized_question"]:
        if "nstemi" in name or "non st elevation" in name:
            score = min(score, 0.2)
    if "pediatric" not in analysis["population_qualifiers"] and any(
        term in name_words for term in ("pediatric", "paediatric", "neonatal")
    ):
        score = max(0.0, score - 0.10)
    if "pediatric" in analysis["population_qualifiers"]:
        if "neonatal" in name_words and "neonatal" not in analysis["population_qualifiers"]:
            return 0.0
        elif any(term in name_words for term in ("pediatric", "paediatric", "children")):
            score += 0.04
    if "neonatal" in analysis["population_qualifiers"] and "neonatal" in name_words:
        score += 0.04
    return score


def _matches_relevant_source(node: dict, document_ids: set[str], root_names: list[str]) -> bool:
    if node.get("document_id") in document_ids:
        return True
    phrases = [phrase for phrase in (_normalize(name) for name in root_names) if phrase]
    title = _normalize(node.get("document_title") or "")
    if any(phrase in title for phrase in phrases):
        return True
    if (node.get("document_id") or "").startswith("ICMR_STW_Volume_"):
        text = _normalize(node.get("text") or "")
        return any(phrase in text for phrase in phrases)
    return False


def _lexical_root_hits(session, analysis: dict, limit: int = 20) -> list[dict]:
    terms = [term for term in analysis["topic_terms"] if len(term) >= 4]
    if not terms and not _root_phrases(analysis):
        return []
    roots = session.run(
        "MATCH (n) WHERE n:Workflow OR n:Disease OR n:Guideline "
        "RETURN n.id AS id, labels(n) AS labels, n.name AS name"
    )
    hits = []
    for record in roots:
        row = dict(record)
        name = _normalize(row.get("name") or "")
        name_words = name.split()
        if not name_words:
            continue
        exact_terms = sum(term in name_words for term in terms)
        typo_match = any(
            _is_fuzzy_typo(term, word)
            for term in terms
            for word in name_words
            if len(term) >= 5 and len(word) >= 4
        )
        exact_phrase = any(
            phrase in name for phrase in _root_phrases(analysis)
        )
        row_score = _root_match_score(row, analysis)
        if row_score:
            row["score"] = row_score
            row["typo_match"] = typo_match and not exact_phrase and exact_terms < len(terms)
            hits.append(row)
    hits.sort(key=lambda hit: (hit["score"], hit["id"]), reverse=True)
    return hits[:limit]


class HybridRetriever:
    def __init__(self, store, model=None, allow_model_download: bool = False):
        if not hasattr(store, "driver") or not hasattr(store, "database"):
            raise TypeError("HybridRetriever requires a live Neo4jStore; SQLite fallback is disabled.")
        self.store = store
        self.model = model
        self.allow_model_download = allow_model_download

    def _query_vector(self, question: str) -> list[float]:
        if self.model is None:
            self.model = load_sentence_transformer(
                allow_download=self.allow_model_download
            )
        encoded = self.model.encode(
            [question],
            batch_size=1,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        vector = encoded[0].tolist()
        if len(vector) != EMBEDDING_DIMENSIONS:
            raise ValueError(
                f"Query encoder returned {len(vector)} dimensions; "
                f"expected {EMBEDDING_DIMENSIONS}."
            )
        return vector

    def _fulltext_hits(self, session, expression: str, limit: int) -> list[dict]:
        if not expression:
            return []
        query = """
        CALL db.index.fulltext.queryNodes($index_name, $query_text) YIELD node, score
        WITH node, score ORDER BY score DESC
        RETURN node.id AS id, score
        LIMIT $limit
        """
        return [
            dict(record)
            for record in session.run(
                query,
                index_name=FULLTEXT_INDEX_NAME,
                query_text=expression,
                limit=limit,
            )
        ]

    def _vector_hits(self, session, vector: list[float], limit: int) -> list[dict]:
        query = """
        CALL db.index.vector.queryNodes($index_name, $limit, $embedding)
        YIELD node, score
        RETURN node.id AS id, score
        ORDER BY score DESC
        LIMIT $limit
        """
        hits = {}
        for index_name in VECTOR_INDEXES:
            for record in session.run(
                query, index_name=index_name, limit=limit, embedding=vector
            ):
                row = dict(record)
                hits[row["id"]] = max(float(row["score"]), hits.get(row["id"], 0.0))
        return [
            {"id": node_id, "score": score}
            for node_id, score in sorted(hits.items(), key=lambda item: item[1], reverse=True)
        ]

    def _graph_hits(self, session, seeds: list[dict], limit: int) -> list[dict]:
        if not seeds:
            return []
        return [
            dict(record)
            for record in session.run(
                TRAVERSAL_QUERY,
                seeds=seeds,
                relationship_types=list(RELATIONSHIP_TYPES),
                target_labels=list(GRAPH_LABELS),
                limit=limit,
            )
        ]

    def _details(self, session, ids: list[str]) -> dict[str, dict]:
        if not ids:
            return {}
        return {
            record["id"]: dict(record)
            for record in session.run(DETAILS_QUERY, ids=list(dict.fromkeys(ids)))
        }

    def _document_chunk_ids(self, session, document_ids: set[str], limit: int) -> list[str]:
        if not document_ids:
            return []
        return [
            record["id"]
            for record in session.run(
                DOCUMENT_CHUNKS_QUERY,
                document_ids=sorted(document_ids),
                limit=limit,
            )
        ]

    def search(self, question: str, limit: int = 5) -> dict:
        question = question.strip()
        if not question:
            raise ValueError("A non-empty clinical question is required.")
        if limit < 1:
            raise ValueError("Retrieval limit must be positive.")
        analysis = analyze_question(question)
        if NON_HUMAN_TERMS.intersection(analysis["normalized_question"].split()):
            return {
                "question_analysis": analysis,
                "matched_guideline": None,
                "matched_workflows": [],
                "graph_context": {"clinical_entities": [], "relationships": [], "paths": []},
                "evidence": [],
                "abstained": True,
                "abstention_reason": "The requested population is outside the human ICMR clinical corpus.",
            }
        query_vector = self._query_vector(question)
        candidate_limit = max(30, limit * 8)

        with self.store.driver.session(database=self.store.database) as session:
            lexical_hits = _lexical_root_hits(session, analysis)
            has_exact_root = any(
                not hit.get("typo_match") and _root_match_score(hit, analysis) >= 0.90
                for hit in lexical_hits
            )
            corrected_terms = [] if has_exact_root else [
                hit["name"] for hit in lexical_hits if hit.get("typo_match")
            ]
            analysis["corrected_terms"] = list(dict.fromkeys(corrected_terms))
            analysis["entity_terms"].extend(analysis["corrected_terms"])
            analysis["search_terms"].extend(analysis["corrected_terms"])
            analysis["entity_terms"] = list(dict.fromkeys(analysis["entity_terms"]))
            analysis["search_terms"] = list(dict.fromkeys(analysis["search_terms"]))
            expression = _fulltext_expression(analysis["search_terms"])
            fulltext_hits = self._fulltext_hits(session, expression, candidate_limit)
            vector_hits = self._vector_hits(session, query_vector, candidate_limit)
            initial_ids = list(dict.fromkeys(
                [hit["id"] for hit in lexical_hits]
                + [hit["id"] for hit in fulltext_hits]
                + [hit["id"] for hit in vector_hits]
            ))
            initial_details = self._details(session, initial_ids)
            channel_scores = defaultdict(float)
            for channel in (lexical_hits, fulltext_hits, vector_hits):
                for rank, hit in enumerate(channel, start=1):
                    channel_scores[hit["id"]] += 1.0 / (60 + rank)
            root_candidates = [
                initial_details[node_id]
                for node_id in initial_ids
                if node_id in initial_details
                and ROOT_LABELS.intersection(initial_details[node_id]["labels"])
            ]
            root_candidates = [
                node for node in root_candidates
                if _root_match_score(node, analysis) >= 0.60
            ]
            if not root_candidates:
                return {
                    "question_analysis": analysis,
                    "matched_guideline": None,
                    "matched_workflows": [],
                    "graph_context": {"clinical_entities": [], "relationships": [], "paths": []},
                    "evidence": [],
                    "abstained": True,
                    "abstention_reason": "No sufficiently relevant official graph evidence was found.",
                }
            root_candidates.sort(
                key=lambda node: (
                    _root_match_score(node, analysis),
                    channel_scores[node["id"]],
                    node["id"],
                ),
                reverse=True,
            )
            root_selection_pool = root_candidates
            best_match_score = max(
                _root_match_score(node, analysis) for node in root_selection_pool
            )
            root_selection_pool = [
                node for node in root_selection_pool
                if _root_match_score(node, analysis) >= max(0.60, best_match_score - 0.10)
            ]
            structural_roots = [
                node for node in root_selection_pool
                if {"Workflow", "Guideline"}.intersection(node["labels"])
            ]
            selected_roots = (structural_roots or root_selection_pool)[:4]
            relevant_roots = [
                node for node in selected_roots
                if {"Workflow", "Guideline"}.intersection(node["labels"])
                and _root_match_score(node, analysis) >= 0.75
            ]
            relevant_document_ids = {
                node["document_id"] for node in relevant_roots if node.get("document_id")
            }
            relevant_root_names = list(dict.fromkeys(
                node["name"] for node in relevant_roots if node.get("name")
            ))
            document_chunk_ids = self._document_chunk_ids(
                session, relevant_document_ids, limit=max(100, candidate_limit * 2)
            )
            seeds = [
                {
                    "id": node["id"],
                    "score": channel_scores[node["id"]] + 0.05 * _root_match_score(node, analysis),
                }
                for node in selected_roots
            ]
            graph_hits = self._graph_hits(session, seeds, limit=max(100, candidate_limit * 4))

            graph_ranked_ids = []
            graph_node_ids = []
            graph_evidence_ids = []
            supported_chunk_scores = defaultdict(float)
            for graph_hit in graph_hits:
                matched_id = graph_hit.get("matched_id")
                if matched_id:
                    graph_ranked_ids.append(matched_id)
                    graph_node_ids.append(matched_id)
                    if "ClinicalChunk" in graph_hit.get("matched_labels", []):
                        graph_evidence_ids.append(matched_id)
                        supported_chunk_scores[matched_id] = max(
                            supported_chunk_scores[matched_id],
                            float(graph_hit.get("seed_score") or 0.0),
                        )
                for chunk_id in graph_hit.get("supported_ids") or []:
                    if chunk_id:
                        graph_ranked_ids.append(chunk_id)
                        graph_evidence_ids.append(chunk_id)
                        supported_chunk_scores[chunk_id] = max(
                            supported_chunk_scores[chunk_id],
                            float(graph_hit.get("seed_score") or 0.0),
                        )
            for rank, node_id in enumerate(dict.fromkeys(graph_ranked_ids), start=1):
                channel_scores[node_id] += 1.0 / (60 + rank)
            all_ids = list(dict.fromkeys(
                initial_ids + graph_node_ids + graph_evidence_ids + document_chunk_ids
            ))
            details = self._details(session, all_ids)

        relevant_evidence_ids = {
            node_id for node_id in set(graph_evidence_ids).union(document_chunk_ids)
            if node_id in details
            and _matches_relevant_source(
                details[node_id], relevant_document_ids, relevant_root_names
            )
        }
        filtered_graph_hits = []
        filtered_graph_node_ids = []
        filtered_graph_evidence_ids = []
        supported_chunk_scores = defaultdict(float)
        for graph_hit in graph_hits:
            matched_id = graph_hit.get("matched_id")
            matched_node = details.get(matched_id, {})
            matched_is_chunk = (
                matched_id in relevant_evidence_ids
                and "ClinicalChunk" in matched_node.get("labels", [])
            )
            matched_is_relevant_entity = (
                bool(set(matched_node.get("labels", [])).intersection(ENTITY_LABELS))
                and _matches_relevant_source(
                    matched_node, relevant_document_ids, relevant_root_names
                )
            )
            supported_ids = [
                node_id for node_id in graph_hit.get("supported_ids") or []
                if node_id in relevant_evidence_ids
            ]
            if not matched_is_chunk and not matched_is_relevant_entity and not supported_ids:
                continue
            filtered_hit = dict(graph_hit)
            filtered_hit["supported_ids"] = supported_ids
            filtered_graph_hits.append(filtered_hit)
            if matched_id:
                filtered_graph_node_ids.append(matched_id)
            if matched_is_chunk:
                filtered_graph_evidence_ids.append(matched_id)
            for chunk_id in supported_ids:
                filtered_graph_evidence_ids.append(chunk_id)
                supported_chunk_scores[chunk_id] = max(
                    supported_chunk_scores[chunk_id],
                    float(graph_hit.get("seed_score") or 0.0),
                )
        graph_hits = filtered_graph_hits
        graph_node_ids = list(dict.fromkeys(filtered_graph_node_ids))
        graph_evidence_ids = list(dict.fromkeys(filtered_graph_evidence_ids))

        vector_score = max((float(hit["score"]) for hit in vector_hits), default=0.0)
        exact_root = any(_node_exact_match(node, analysis) for node in root_candidates)
        if not fulltext_hits and not lexical_hits and vector_score < 0.30 and not exact_root:
            return {
                "question_analysis": analysis,
                "matched_guideline": None,
                "matched_workflows": [],
                "graph_context": {"clinical_entities": [], "relationships": [], "paths": []},
                "evidence": [],
                "abstained": True,
                "abstention_reason": "No sufficiently relevant official graph evidence was found.",
            }

        entity_labels_by_chunk = defaultdict(set)
        paths = []
        graph_relationships = {}
        for graph_hit in graph_hits:
            seed = details.get(graph_hit.get("seed_id"))
            matched = details.get(graph_hit.get("matched_id"))
            if not seed or not matched:
                continue
            rel_path = graph_hit.get("relationships") or []
            paths.append({
                "from": {"id": seed["id"], "label": seed["labels"][0], "name": seed["name"]},
                "to": {"id": matched["id"], "label": matched["labels"][0], "name": matched["name"]},
                "relationships": rel_path,
            })
            for relationship in rel_path:
                key = (
                    relationship["type"],
                    relationship["source_id"],
                    relationship["target_id"],
                )
                graph_relationships[key] = relationship
            for chunk_id in graph_hit.get("supported_ids") or []:
                if chunk_id:
                    entity_labels_by_chunk[chunk_id].update(matched["labels"])
            if "ClinicalChunk" in matched["labels"]:
                entity_labels_by_chunk[matched["id"]].update(seed["labels"])

        evidence_ids = set(graph_evidence_ids)
        evidence_ids.update(relevant_evidence_ids)
        if not evidence_ids:
            evidence_ids.update(
                node_id for node_id in initial_ids
                if "ClinicalChunk" in details.get(node_id, {}).get("labels", [])
                and _matches_relevant_source(
                    details[node_id], relevant_document_ids, relevant_root_names
                )
            )
        intent_labels = set().union(*(
            INTENT_LABELS[intent] for intent in analysis["clinical_intents"]
            if intent in INTENT_LABELS
        )) if analysis["clinical_intents"] else set()
        evidence = []
        for node_id in evidence_ids:
            node = details.get(node_id)
            if not node or "ClinicalChunk" not in node["labels"]:
                continue
            if not _matches_relevant_source(
                node, relevant_document_ids, relevant_root_names
            ):
                continue
            text = node.get("text") or ""
            if len(text.strip()) < 50:
                continue
            score = channel_scores[node_id]
            score += 0.25 * supported_chunk_scores[node_id]
            document_text = _normalize(
                f"{node.get('document_title') or ''} {node.get('name') or ''} {text}"
            )
            document_words = set(document_text.split())
            if analysis["topic_terms"]:
                score += 0.02 * (
                    sum(term in document_words for term in analysis["topic_terms"])
                    / len(analysis["topic_terms"])
                )
            title_match_score = _root_match_score(
                {"name": node.get("document_title") or ""}, analysis
            )
            if title_match_score >= 0.90:
                score += 0.05
            if node.get("document_id") in relevant_document_ids:
                score += 0.06
            else:
                score -= 0.01
            if _node_exact_match(node, analysis):
                score += 0.03
            if node["document_id"].startswith("ICMR_STW_Volume_"):
                score -= 0.04
            if (
                "pediatric" in analysis["population_qualifiers"]
                and "neonatal" not in analysis["population_qualifiers"]
                and re.search(r"\b(neonatal sepsis|sepsis in neonates)\b", _normalize(text))
            ):
                score -= 0.08
            if intent_labels.intersection(entity_labels_by_chunk[node_id]):
                score += 0.006
            if any(
                qualifier in _normalize(text)
                for qualifier in analysis["population_qualifiers"]
            ):
                score += 0.002
            evidence.append({
                "id": node["id"],
                "document_id": node["document_id"],
                "document_title": node["document_title"],
                "filename": node.get("filename") or f"{node['document_id']}.pdf",
                "specialty": node.get("specialty"),
                "source_url": node.get("source_url"),
                "page": node.get("page"),
                "text": text,
                "score": round(score, 6),
                "matched_entities": sorted(entity_labels_by_chunk[node_id]),
            })
        evidence.sort(key=lambda item: (item["score"], item["document_id"], item["page"] or 0), reverse=True)

        selected_root_ids = {node["id"] for node in selected_roots}
        matched_guidelines = {}
        matched_workflows = {}
        clinical_entities = {}
        for node in details.values():
            if node["id"] not in selected_root_ids:
                continue
            if "Guideline" in node["labels"]:
                matched_guidelines[node["id"]] = node
            if "Workflow" in node["labels"]:
                matched_workflows[node["id"]] = node
        for node_id in graph_node_ids:
            node = details.get(node_id)
            if node and set(node["labels"]).intersection(ENTITY_LABELS):
                clinical_entities[node_id] = node
        for item in evidence:
            guideline_id = details.get(item["id"], {}).get("guideline_id")
            if guideline_id and guideline_id not in matched_guidelines:
                matched_guidelines[guideline_id] = {
                    "id": guideline_id,
                    "labels": ["Guideline"],
                    "name": details[item["id"]].get("linked_guideline_title"),
                    "document_id": item["document_id"],
                    "document_title": item["document_title"],
                    "source_url": item["source_url"],
                    "specialty": item["specialty"],
                }

        ranked_roots = sorted(
            (
                node for node in details.values()
                if node["id"] in selected_root_ids
                and ROOT_LABELS.intersection(node["labels"])
            ),
            key=lambda node: (
                channel_scores[node["id"]] + (0.03 if _node_exact_match(node, analysis) else 0),
                node["id"],
            ),
            reverse=True,
        )
        for node in ranked_roots:
            if "Guideline" in node["labels"]:
                matched_guidelines.setdefault(node["id"], node)
            if "Workflow" in node["labels"]:
                matched_workflows.setdefault(node["id"], node)
            if "Disease" in node["labels"]:
                clinical_entities.setdefault(node["id"], node)
        matched_guideline = next(iter(matched_guidelines.values()), None)
        if evidence and not matched_guideline:
            top_document = evidence[0]["document_id"]
            matched_guideline = next(
                (node for node in matched_guidelines.values()
                 if node.get("document_id") == top_document),
                matched_guideline,
            )
        return {
            "question_analysis": analysis,
            "matched_guideline": matched_guideline,
            "matched_workflows": list(matched_workflows.values())[:10],
            "graph_context": {
                "clinical_entities": list(clinical_entities.values())[:40],
                "relationships": list(graph_relationships.values())[:100],
                "paths": paths[:100],
            },
            "evidence": evidence[:limit],
            "abstained": not bool(evidence),
            "abstention_reason": None if evidence else "No page-cited evidence was found for the matched graph nodes.",
        }
