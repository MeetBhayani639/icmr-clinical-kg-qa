import hashlib
import json
import re
import unicodedata
from pathlib import Path


EXTRACTION_METHOD = "rule_nlp_extracted"
WORKFLOW_MARKER = re.compile(r"standard treatment work(?:flow|ﬂow)", re.IGNORECASE)
ICD_CODE = re.compile(r"\b([A-Z]\d{2}(?:\.\d{1,4})?)\b")
DOSAGE_PATTERN = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|µg|μg|g|kg|ml|mL|units?|U)\b"
    r"(?:\s*/\s*(?:kg|day|d|dose|hour|hr|h|ml|mL))?"
    r"(?:\s*(?:OD|BD|BID|TDS|QID|daily|weekly|once\s+daily))?",
    re.IGNORECASE,
)
ACTION_CUE = re.compile(
    r"\b(?:should|must|recommend(?:ed)?|administer|give|start|initiate|continue|"
    r"avoid|do not|refer|monitor|perform|measure|provide|ensure|maintain|consider|"
    r"treat|manage|screen|diagnose|assess|check|follow|use|prescribe|obtain)\b",
    re.IGNORECASE,
)
BULLET_LINE = re.compile(r"^\s*(?:[•·●▪\uf0b7*-]|\d+[\.)]|[a-z][\.)])\s+")
NUMBERED_HEADING = re.compile(r"^\d+(?:\.\d+)*\s+")
HEADING_ALIASES = {
    "CLINICAL PRESENTATION": "Clinical Presentation",
    "CLINICAL PRESENTATION / SYMPTOMS": "Symptoms",
    "SYMPTOMS AND SIGNS": "Clinical Findings",
    "PRESENTATION": "Clinical Presentation",
    "SYMPTOMS": "Symptoms",
    "SYMPTOM": "Symptoms",
    "SIGNS": "Clinical Findings",
    "FINDINGS": "Clinical Findings",
    "CLINICAL FEATURES": "Clinical Findings",
    "CLINICAL FINDINGS": "Clinical Findings",
    "EXAMINATION": "Clinical Findings",
    "CLINICAL EXAMINATION": "Clinical Findings",
    "PHYSICAL EXAMINATION": "Clinical Findings",
    "DIAGNOSIS": "Diagnosis",
    "DIAGNOSTIC TESTS": "Investigations",
    "INVESTIGATION": "Investigations",
    "INVESTIGATIONS": "Investigations",
    "ESSENTIAL INVESTIGATIONS": "Investigations",
    "OPTIONAL INVESTIGATIONS": "Investigations",
    "DIAGNOSTIC ALGORITHM": "Diagnosis",
    "TREATMENT": "Treatment",
    "MANAGEMENT": "Management",
    "TREATMENT / MANAGEMENT": "Treatment",
    "REGIMEN": "Regimens",
    "REGIMENS": "Regimens",
    "MEDICATIONS": "Dosages",
    "DRUGS": "Dosages",
    "DRUG THERAPY": "Dosages",
    "DOSAGE": "Dosages",
    "DOSAGES": "Dosages",
    "DRUG DOSAGE": "Dosages",
    "GENERAL MEASURES": "Management",
    "RED FLAGS": "Red Flags",
    "RED FLAG SIGNS": "Red Flags",
    "REFERRAL": "Referral Criteria",
    "REFERRAL CRITERIA": "Referral Criteria",
    "REASONS FOR REFERRAL": "Referral Criteria",
    "WHEN TO REFER": "Referral Criteria",
    "INDICATIONS FOR REFERRAL": "Referral Criteria",
    "REFER IF FOLLOWING": "Referral Criteria",
    "PRE-OPERATIVE REQUISITES": "Pre-operative Requisites",
    "PRE- OPERATIVE REQUISITES": "Pre-operative Requisites",
    "PRIMARY CARE": "Primary Care",
    "PRIMARY LEVEL": "Primary Care",
    "SECONDARY CARE": "Secondary Care",
    "SECONDARY LEVEL": "Secondary Care",
    "TERTIARY CARE": "Tertiary Care",
    "TERTIARY LEVEL": "Tertiary Care",
    "CONTRAINDICATIONS": "Contraindications",
    "CONTRAINDICATION": "Contraindications",
    "COMPLICATIONS": "Complications",
    "FOLLOW UP": "Follow-up",
    "FOLLOW-UP": "Follow-up",
    "MONITORING": "Monitoring",
    "DISCHARGE CRITERIA": "Discharge Criteria",
    "WHEN TO SUSPECT": "Clinical Presentation",
}
STRUCTURED_SECTION_LABELS = {
    "Clinical Presentation": "Symptom",
    "Symptoms": "Symptom",
    "Clinical Findings": "ClinicalFinding",
    "Diagnosis": "DiagnosticTest",
    "Investigations": "DiagnosticTest",
    "Treatment": "Treatment",
    "Management": "Treatment",
    "Regimens": "Treatment",
    "Dosages": "Medication",
    "Primary Care": "Recommendation",
    "Secondary Care": "Recommendation",
    "Tertiary Care": "Recommendation",
    "Contraindications": "Contraindication",
    "Red Flags": "RedFlag",
    "Referral Criteria": "ReferralCriteria",
}

TERM_DICTIONARIES = {
    "Symptom": {
        "chest pain": ("chest pain",),
        "shortness of breath": ("shortness of breath", "breathlessness", "dyspnoea", "dyspnea"),
        "fever": ("fever",),
        "cough": ("cough",),
        "headache": ("headache",),
        "vomiting": ("vomiting",),
        "nausea": ("nausea",),
        "diarrhoea": ("diarrhoea", "diarrhea"),
        "abdominal pain": ("abdominal pain",),
        "joint pain": ("joint pain", "arthralgia"),
        "weakness": ("weakness",),
        "fatigue": ("fatigue",),
        "dizziness": ("dizziness",),
        "syncope": ("syncope", "fainting"),
        "palpitations": ("palpitations",),
        "bleeding": ("bleeding",),
        "rash": ("rash",),
        "itching": ("itching", "pruritus"),
        "swelling": ("swelling",),
        "seizure": ("seizure", "convulsion"),
        "weight loss": ("weight loss",),
        "loss of appetite": ("loss of appetite", "poor appetite"),
        "difficulty breathing": ("difficulty breathing",),
        "difficulty swallowing": ("difficulty swallowing",),
        "painful urination": ("painful urination", "dysuria"),
    },
    "ClinicalFinding": {
        "hypotension": ("hypotension", "low blood pressure"),
        "hypertension": ("hypertension", "high blood pressure"),
        "tachycardia": ("tachycardia",),
        "bradycardia": ("bradycardia",),
        "cyanosis": ("cyanosis",),
        "jaundice": ("jaundice",),
        "pallor": ("pallor",),
        "oedema": ("oedema", "edema"),
        "dehydration": ("dehydration",),
        "altered sensorium": ("altered sensorium", "altered mental status"),
        "murmur": ("murmur",),
        "lymphadenopathy": ("lymphadenopathy",),
        "hepatomegaly": ("hepatomegaly",),
        "splenomegaly": ("splenomegaly",),
        "respiratory distress": ("respiratory distress",),
        "shock": ("shock",),
        "hypoxia": ("hypoxia",),
        "proteinuria": ("proteinuria",),
        "haematuria": ("haematuria", "hematuria"),
        "anaemia": ("anaemia", "anemia"),
    },
    "DiagnosticTest": {
        "electrocardiogram": ("electrocardiogram", "ecg", "ekg"),
        "echocardiography": ("echocardiography", "echocardiogram", "echo"),
        "chest x-ray": ("chest x-ray", "chest x ray", "chest radiograph"),
        "computed tomography": ("computed tomography", "ct scan", "ct"),
        "magnetic resonance imaging": ("magnetic resonance imaging", "mri"),
        "complete blood count": ("complete blood count", "cbc"),
        "blood culture": ("blood culture",),
        "urine culture": ("urine culture",),
        "blood glucose": ("blood glucose", "blood sugar"),
        "haemoglobin": ("haemoglobin", "hemoglobin"),
        "serum creatinine": ("serum creatinine", "creatinine"),
        "liver function test": ("liver function test", "lft"),
        "renal function test": ("renal function test", "rft"),
        "ultrasonography": ("ultrasonography", "ultrasound"),
        "electroencephalogram": ("electroencephalogram", "eeg"),
        "pulse oximetry": ("pulse oximetry", "spo2"),
        "troponin": ("troponin",),
        "blood pressure measurement": ("blood pressure measurement",),
        "urinalysis": ("urinalysis", "urine routine"),
        "sputum microscopy": ("sputum microscopy",),
        "sputum culture": ("sputum culture",),
        "rapid diagnostic test": ("rapid diagnostic test", "rdt"),
        "pap smear": ("pap smear", "pap test"),
        "biopsy": ("biopsy",),
        "blood urea": ("blood urea",),
        "serum electrolytes": ("serum electrolytes",),
        "random blood sugar": ("random blood sugar", "rbs"),
        "fasting blood glucose": ("fasting blood glucose", "fbs"),
        "glycated haemoglobin": ("glycated haemoglobin", "hba1c"),
    },
    "Medication": {
        name: (name,)
        for name in (
            "acetaminophen", "paracetamol", "aspirin", "clopidogrel", "atorvastatin",
            "rosuvastatin", "heparin", "enoxaparin", "warfarin", "apixaban",
            "rivaroxaban", "amiodarone", "adenosine", "atropine", "metoprolol",
            "propranolol", "atenolol", "labetalol", "amlodipine", "nifedipine",
            "enalapril", "ramipril", "losartan", "telmisartan", "furosemide",
            "frusemide", "spironolactone", "hydrochlorothiazide", "insulin",
            "metformin", "glimepiride", "glibenclamide", "empagliflozin",
            "dexamethasone", "prednisolone", "hydrocortisone", "salbutamol",
            "albuterol", "budesonide", "ipratropium", "theophylline", "adrenaline",
            "epinephrine", "noradrenaline", "norepinephrine", "dopamine", "dobutamine",
            "ceftriaxone", "cefixime", "amoxicillin", "ampicillin", "azithromycin",
            "ciprofloxacin", "levofloxacin", "doxycycline", "metronidazole",
            "piperacillin", "tazobactam", "vancomycin", "gentamicin", "amikacin",
            "cefuroxime", "cefazolin", "cefotaxime", "meropenem", "imipenem",
            "flucloxacillin", "co-amoxiclav", "amoxicillin-clavulanate",
            "isoniazid", "rifampicin", "rifampin", "pyrazinamide", "ethambutol",
            "artemether", "lumefantrine", "chloroquine", "artesunate", "quinine",
            "oseltamivir", "acyclovir", "tenofovir", "lamivudine", "dolutegravir",
            "zidovudine", "fluconazole", "amphotericin", "omeprazole", "pantoprazole",
            "ondansetron", "metoclopramide", "morphine", "tramadol", "lidocaine",
            "lignocaine", "magnesium sulfate", "magnesium sulphate", "calcium gluconate",
            "potassium chloride", "ferrous sulfate", "folic acid", "vitamin k",
            "tranexamic acid", "oxytocin", "misoprostol", "magnesium sulphate",
            "methotrexate", "cyclophosphamide", "azathioprine", "rituximab",
            "levothyroxine", "carbamazepine", "sodium valproate", "valproate",
            "phenytoin", "levetiracetam", "diazepam", "lorazepam", "phenobarbital",
            "chlorpheniramine", "cetirizine", "fexofenadine", "ivermectin",
        )
    },
    "Treatment": {
        term: (term,)
        for term in (
            "oxygen therapy", "fluid resuscitation", "intravenous fluids",
            "oral rehydration solution", "mechanical ventilation", "blood transfusion",
            "wound care", "surgical intervention", "thrombolysis", "revascularization",
            "cardiopulmonary resuscitation", "supportive care", "insulin therapy",
            "dialysis", "renal replacement therapy", "antibiotic therapy",
            "anticoagulation", "physiotherapy", "breastfeeding",
        )
    },
    "Disease": {
        term: (term,)
        for term in (
            "acute myocardial infarction", "myocardial infarction", "heart failure",
            "stable angina", "atrial fibrillation", "bradyarrhythmia", "hypertension",
            "diabetes mellitus", "chronic kidney disease", "acute kidney injury",
            "pneumonia", "asthma", "chronic obstructive pulmonary disease",
            "tuberculosis", "meningitis", "malaria", "dengue", "sepsis",
            "urinary tract infection", "hepatitis", "epilepsy", "stroke",
            "anaemia", "anemia", "breast cancer", "cervical cancer", "preeclampsia",
            "postpartum haemorrhage", "postpartum hemorrhage", "preterm labour",
            "preterm labor", "rheumatic heart disease", "acute aortic syndrome",
            "acute limb ischemia", "acute limb ischaemia", "cutaneous adverse drug reaction",
        )
    },
}

CANONICAL_ALIASES = {
    "Disease": {
        "anaemia": "anemia",
        "acute limb ischaemia": "acute limb ischemia",
        "postpartum haemorrhage": "postpartum hemorrhage",
        "preterm labour": "preterm labor",
    },
    "Medication": {
        "acetaminophen": "paracetamol",
        "albuterol": "salbutamol",
        "frusemide": "furosemide",
        "lignocaine": "lidocaine",
        "epinephrine": "adrenaline",
        "magnesium sulphate": "magnesium sulfate",
        "rifampin": "rifampicin",
    },
}

SPECIALTY_RULES = {
    "Cardiology": ("heart", "cardiac", "myocardial", "angina", "arrhythmia", "aortic"),
    "Endocrinology": ("diabetes", "thyroid", "endocrine"),
    "Nephrology": ("kidney", "renal", "nephro"),
    "Pulmonology": ("pulmonary", "lung", "asthma", "respiratory", "copd"),
    "Infectious Diseases": ("tuberculosis", "infection", "malaria", "dengue", "hiv", "sepsis"),
    "Neurology": ("neurolog", "stroke", "seizure", "epilepsy", "meningitis"),
    "Obstetrics and Gynecology": ("pregnan", "obstetric", "gynaec", "gyne", "labour", "labor"),
    "Dermatology": ("skin", "cutaneous", "acne", "alopecia", "dermat"),
    "Pediatrics": ("paediatric", "pediatric", "child", "neonat"),
    "Surgery": ("surgical", "trauma", "injury", "fracture"),
}


def _clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    return re.sub(r"\s+", " ", text).strip()


def _slug(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().casefold()
    return "-".join(re.findall(r"[a-z0-9]+", normalized))


def _canonical_term(label: str, name: str) -> str:
    return CANONICAL_ALIASES.get(label, {}).get(name.casefold(), name)


def _structured_items(text: str) -> list[str]:
    cleaned = _clean(BULLET_LINE.sub("", text)).strip(" \t•·●▪*-")
    cleaned = re.sub(
        r"^(?:symptoms?|signs?|findings?|investigations?|tests?|treatment|management|"
        r"regimen|dosage|dose|referral criteria)\s*:\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    items = []
    for item in re.split(r"\s*(?:;|,|\n)\s*", cleaned):
        item = re.sub(r"^(?:and|or)\s+", "", item, flags=re.IGNORECASE)
        item = _clean(item).strip(" .:;-")
        if not (3 <= len(item) <= 120) or not re.search(r"[A-Za-z]{2}", item):
            continue
        if len(item.split()) > 16 or re.fullmatch(r"[\W\d_]+", item):
            continue
        if re.search(r"^(?:page|table|figure|serial number|dose|frequency|duration)$", item, re.IGNORECASE):
            continue
        items.append(item)
    return list(dict.fromkeys(items))


def _last_section_heading(text: str) -> str | None:
    section = None
    for line in text.splitlines():
        section = _heading(line) or section
    return section


def _source_ref(document_id: str, title: str, page: int, source_text: str = "") -> dict:
    return {
        "document_id": document_id,
        "guideline_title": title,
        "page_number": page,
        "extraction_method": EXTRACTION_METHOD,
        "source_text": source_text[:500],
    }


def _heading(line: str) -> str | None:
    cleaned = _clean(BULLET_LINE.sub("", line)).rstrip(":").strip()
    cleaned = NUMBERED_HEADING.sub("", cleaned)
    key = cleaned.upper()
    if key in HEADING_ALIASES:
        return HEADING_ALIASES[key]
    if re.fullmatch(r"PRIMARY(?: HEALTH)? CARE(?: LEVEL)?", key):
        return "Primary Care"
    if re.fullmatch(r"SECONDARY(?: HEALTH)? CARE(?: LEVEL)?", key):
        return "Secondary Care"
    if re.fullmatch(r"TERTIARY(?: HEALTH)? CARE(?: LEVEL)?", key):
        return "Tertiary Care"
    if key.startswith("RED FLAG"):
        return "Red Flags"
    if key.startswith("CONTRAINDICATION"):
        return "Contraindications"
    if key.startswith(("REFERRAL ", "WHEN TO REFER")):
        return "Referral Criteria"
    if cleaned.isupper() and re.fullmatch(
        r"REFER\s+(?:IF|TO)(?:\s+[A-Z0-9/&'-]+){1,6}\s+(?:IF|WHEN|FOLLOWING):?",
        cleaned,
    ):
        return "Referral Criteria"
    return None


def _is_unmapped_heading(line: str) -> bool:
    cleaned = _clean(BULLET_LINE.sub("", line)).rstrip(":").strip()
    return (
        cleaned.isupper()
        and 10 <= len(cleaned) <= 100
        and len(cleaned.split()) >= 2
        and not ACTION_CUE.search(cleaned)
        and not re.search(r"[.!?]", cleaned)
        and not re.fullmatch(r"(?:[A-Z]\s+){3,}[A-Z]", cleaned)
    )


def _workflow_title(lines: list[str]) -> str | None:
    for index, line in enumerate(lines):
        marker = WORKFLOW_MARKER.search(line)
        if not marker:
            continue
        inline = re.sub(
            r"^.*?standard treatment work(?:flow|ﬂow)s?(?:\s*\(STW\))?(?:\s+for\s+(?:the\s+)?management\s+of)?\s*",
            "",
            line,
            flags=re.IGNORECASE,
        ).strip(" :-")
        candidates = [inline] if inline else []
        candidates.extend(lines[index + 1:index + 5])
        for candidate in candidates:
            candidate = _clean(candidate).strip(" •:-")
            if not candidate or WORKFLOW_MARKER.search(candidate):
                continue
            if re.search(r"\bICD\s*[- ]?\s*10\b", candidate, re.IGNORECASE):
                continue
            if candidate.upper() in {"(CONTINUED)", "CONTINUED", "ABBREVIATIONS"}:
                continue
            if len(candidate) <= 120 and re.search(r"[A-Za-z]{3}", candidate):
                return candidate
    return None


class ClinicalExtractor:
    def __init__(self):
        self.publishers = (
            ("Indian Council of Medical Research", re.compile(r"Indian Council of Medical Research", re.IGNORECASE)),
            ("Department of Health Research", re.compile(r"Department of Health Research", re.IGNORECASE)),
        )

    def extract_file(self, source: Path, output_dir: Path, force: bool = False) -> dict:
        data = json.loads(source.read_text(encoding="utf-8"))
        output_dir.mkdir(parents=True, exist_ok=True)
        target = output_dir / f"{source.stem}.entities.json"
        checksum = data.get("checksum", "")
        if target.exists() and not force:
            cached = json.loads(target.read_text(encoding="utf-8"))
            if cached.get("source_checksum") == checksum:
                return cached
        result = self.extract_document(data, checksum)
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result

    def extract_document(self, data: dict, checksum: str = "") -> dict:
        document_id = data["document"].removesuffix(".pdf")
        title, title_page, title_evidence = self._guideline_title(data)
        metadata = data.get("metadata") or {}
        nodes: dict[str, dict] = {}
        relationships: dict[str, dict] = {}
        page_chunks: dict[int, list[dict]] = {}
        for chunk in data.get("chunks", []):
            page_chunks.setdefault(int(chunk["page"]), []).append(chunk)

        def add_node(label: str, name: str, page: int, source_text: str = "", **props) -> str:
            normalized = _clean(name)
            if not normalized:
                return ""
            if label == "Recommendation":
                identifier = hashlib.sha256(normalized.casefold().encode("utf-8")).hexdigest()[:24]
                node_id = f"recommendation:{identifier}"
            elif label == "ClinicalChunk":
                identifier = hashlib.sha256(normalized.casefold().encode("utf-8")).hexdigest()[:24]
                node_id = f"clinicalchunk:{identifier}"
            else:
                node_id = f"{label.casefold()}:{_slug(normalized)}"
            reference = _source_ref(document_id, title, page, source_text or normalized)
            node = nodes.setdefault(node_id, {
                "id": node_id,
                "label": label,
                "name": normalized,
                "document_id": document_id,
                "guideline_title": title,
                "page_number": page,
                "extraction_method": EXTRACTION_METHOD,
                "source_provenance": [],
                "properties": {},
            })
            if reference not in node["source_provenance"]:
                node["source_provenance"].append(reference)
            for key, value in props.items():
                if value is not None:
                    if key == "dosage_mentions" and isinstance(value, list):
                        existing = node["properties"].setdefault(key, [])
                        existing.extend(item for item in value if item not in existing)
                    else:
                        node["properties"][key] = value
            return node_id

        def add_relationship(source_id: str, rel_type: str, target_id: str, page: int, evidence: str):
            if not source_id or not target_id:
                return
            source_node = nodes[source_id]
            target_node = nodes[target_id]
            reference = _source_ref(document_id, title, page, evidence)
            identity = "|".join((source_id, rel_type, target_id, document_id, str(page), _slug(evidence)))
            rel_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()
            relationships.setdefault(rel_id, {
                "id": rel_id,
                "type": rel_type,
                "source_id": source_id,
                "source_label": source_node["label"],
                "target_id": target_id,
                "target_label": target_node["label"],
                "document_id": document_id,
                "guideline_title": title,
                "page_number": page,
                "extraction_method": EXTRACTION_METHOD,
                "source_provenance": reference,
                "source_text": evidence[:500],
            })

        def supported_by(node_id: str, page: int, evidence: str, chunk_id_map: dict[str, str]):
            candidates = page_chunks.get(page, [])
            if not candidates:
                return ""
            needle = _clean(evidence).casefold()
            chunk = next((item for item in candidates if needle and needle[:80] in _clean(item["text"]).casefold()), candidates[0])
            supporting_chunk_id = chunk_id_map.get(chunk["id"], "")
            add_relationship(node_id, "SUPPORTED_BY", supporting_chunk_id, page, evidence)
            return supporting_chunk_id

        volume = re.search(r"(\d+)$", document_id)
        source_url = f"https://stw.icmr.org.in/Pdfs/Vol{volume.group(1)}.pdf" if volume else ""
        guideline_id = add_node(
            "Guideline",
            title,
            title_page,
            title_evidence,
            source_url=metadata.get("source_url") or source_url or None,
            original_filename=data["document"],
            specialty=metadata.get("specialty"),
            publication_year=metadata.get("publication_year"),
            version=metadata.get("version"),
        )
        for publisher, pattern in self.publishers:
            for page_record in data.get("pages", []):
                publisher_line = next(
                    (line.strip() for line in page_record.get("text", "").splitlines() if pattern.search(line)),
                    None,
                )
                if publisher_line:
                    publisher_page = int(page_record["page"])
                    org_id = add_node("Organization", publisher, publisher_page, publisher_line)
                    add_relationship(guideline_id, "PUBLISHED_BY", org_id, publisher_page, publisher_line)
                    break

        active_workflow: str | None = None
        active_disease: str | None = None
        active_section: str | None = None
        for page_record in data.get("pages", []):
            page = int(page_record["page"])
            active_section = None
            raw_text = page_record.get("text", "")
            lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
            detected_title = _workflow_title(lines)
            if detected_title:
                active_workflow = detected_title
                active_disease = add_node("Disease", detected_title, page, detected_title)
                workflow_id = add_node("Workflow", detected_title, page, detected_title)
                add_relationship(workflow_id, "PART_OF_GUIDELINE", guideline_id, page, detected_title)
                add_relationship(workflow_id, "MENTIONS", active_disease, page, detected_title)
                for specialty, hints in SPECIALTY_RULES.items():
                    if any(hint in detected_title.casefold() for hint in hints):
                        specialty_id = add_node("Specialty", specialty, page, detected_title)
                        add_relationship(workflow_id, "BELONGS_TO_SPECIALTY", specialty_id, page, detected_title)
            workflow_id = (
                add_node("Workflow", active_workflow, page, active_workflow)
                if active_workflow else guideline_id
            )
            page_sections = []
            offset = 0
            for line in lines:
                heading = _heading(line)
                is_workflow_title = active_workflow and _clean(line).casefold() == active_workflow.casefold()
                if heading and not is_workflow_title:
                    section_name = f"{active_workflow or title} — {heading}"
                    section_id = add_node("Section", section_name, page, line, section_type=heading)
                    page_sections.append((offset, heading, section_id))
                    add_relationship(workflow_id, "HAS_SECTION", section_id, page, line)
                offset += len(_clean(line)) + 1

            chunk_nodes = []
            chunk_id_map = {}
            for chunk in page_chunks.get(page, []):
                source_chunk_id = chunk["id"]
                chunk_id = add_node(
                    "ClinicalChunk",
                    chunk["text"],
                    page,
                    chunk["text"],
                    text=chunk["text"],
                    status=chunk.get("status", "extracted"),
                )
                chunk_id_map[source_chunk_id] = chunk_id
                chunk_nodes.append(chunk_id)
                chunk_index = re.search(r":c(\d+)$", source_chunk_id)
                chunk_start = (int(chunk_index.group(1)) - 1) * 900 if chunk_index else 0
                chunk_end = chunk_start + len(_clean(chunk["text"]))
                prior_sections = [item for item in page_sections if item[0] <= chunk_start]
                parents = [max(prior_sections, key=lambda item: item[0])[2]] if prior_sections else [workflow_id]
                parents.extend(
                    section_id for section_offset, _, section_id in page_sections
                    if chunk_start < section_offset <= chunk_end
                )
                parents = list(dict.fromkeys(parents))
                for parent_id in parents:
                    add_relationship(parent_id, "HAS_CHUNK", chunk_id, page, chunk["text"])
            current_section = None
            page_entity_ids: set[str] = set()
            contraindication_lines = []
            red_flag_lines = []
            referral_lines = []

            def add_entity_mention(label: str, canonical: str, evidence: str):
                canonical = _canonical_term(label, canonical)
                node_props = {}
                if label == "Medication":
                    dosage_mentions = [match.group(0).strip() for match in DOSAGE_PATTERN.finditer(evidence)]
                    if dosage_mentions:
                        node_props["dosage_mentions"] = dosage_mentions
                entity_id = add_node(label, canonical, page, evidence, **node_props)
                if entity_id in page_entity_ids:
                    return
                page_entity_ids.add(entity_id)
                supporting_chunk_id = supported_by(entity_id, page, evidence, chunk_id_map)
                add_relationship(supporting_chunk_id, "MENTIONS", entity_id, page, evidence)
                if active_disease and label == "Symptom":
                    add_relationship(active_disease, "HAS_SYMPTOM", entity_id, page, evidence)
                elif active_disease and label == "ClinicalFinding":
                    add_relationship(active_disease, "HAS_FINDING", entity_id, page, evidence)
                elif active_disease and label == "DiagnosticTest":
                    relation = "DIAGNOSED_BY" if current_section == "Diagnosis" else "REQUIRES_TEST"
                    add_relationship(active_disease, relation, entity_id, page, evidence)
                elif active_disease and label in {"Medication", "Treatment"} and current_section in {
                    "Treatment", "Management", "Regimens", "Dosages",
                    "Primary Care", "Secondary Care", "Tertiary Care",
                }:
                    add_relationship(active_disease, "TREATED_WITH", entity_id, page, evidence)
                elif active_disease and label == "ICD10Code":
                    add_relationship(active_disease, "MENTIONS", entity_id, page, evidence)
                elif active_disease and label == "Contraindication":
                    add_relationship(active_disease, "CONTRAINDICATED_IN", entity_id, page, evidence)
                elif active_disease and label == "RedFlag":
                    add_relationship(active_disease, "HAS_RED_FLAG", entity_id, page, evidence)
                elif active_disease and label == "ReferralCriteria":
                    add_relationship(active_disease, "REFER_IF", entity_id, page, evidence)
                return

            for original_line in lines:
                line = _clean(BULLET_LINE.sub("", original_line))
                if not line:
                    continue
                heading = _heading(original_line)
                if heading:
                    if active_workflow and _clean(original_line).casefold() == active_workflow.casefold():
                        continue
                    current_section = heading
                    section_match = next(
                        (section_id for _, section_type, section_id in page_sections if section_type == heading),
                        None,
                    )
                    active_section = section_match
                    continue
                if _is_unmapped_heading(original_line):
                    current_section = None
                    active_section = None
                    continue
                lowered = line.casefold()

                has_contraindication_cue = (
                    re.search(r"\bcontraindicat(?:ed|ion|ions)\b", lowered)
                    and not re.search(r"\bno contraindicat(?:ed|ion|ions)\b", lowered)
                )
                if current_section == "Contraindications" or has_contraindication_cue:
                    contraindication_lines.append(line)
                if current_section == "Red Flags" or re.search(r"\b(red flag|danger sign|warning sign)\b", lowered):
                    red_flag_lines.append(line)
                referral_cue = re.search(
                    r"\b(?:refer|referral)\b.{0,100}\b(?:if|when|for|to|after|failure|following|criteria)\b",
                    lowered,
                )
                if current_section == "Referral Criteria" or referral_cue:
                    referral_lines.append(line)

                term_mentions = []
                for label, canonical_terms in TERM_DICTIONARIES.items():
                    for canonical, variants in canonical_terms.items():
                        if any(re.search(rf"(?<!\w){re.escape(variant)}(?!\w)", line, re.IGNORECASE) for variant in variants):
                            term_mentions.append((label, canonical))
                code_matches = ICD_CODE.findall(line) if re.search(r"\bICD\s*[- ]?\s*10\b", line, re.IGNORECASE) else []
                for code in code_matches:
                    term_mentions.append(("ICD10Code", code))

                for label, canonical in term_mentions:
                    add_entity_mention(label, canonical, line)

                if BULLET_LINE.match(original_line) and current_section in STRUCTURED_SECTION_LABELS:
                    structured_label = STRUCTURED_SECTION_LABELS[current_section]
                    if structured_label == "Recommendation":
                        recommendation_text = _clean(BULLET_LINE.sub("", original_line))
                        if 15 <= len(recommendation_text) <= 400:
                            recommendation_id = add_node(
                                "Recommendation", recommendation_text, page, original_line
                            )
                            add_relationship(
                                active_section or workflow_id,
                                "HAS_RECOMMENDATION",
                                recommendation_id,
                                page,
                                original_line,
                            )
                            supported_by(recommendation_id, page, original_line, chunk_id_map)
                            if active_disease:
                                add_relationship(
                                    active_disease,
                                    "HAS_RECOMMENDATION",
                                    recommendation_id,
                                    page,
                                    original_line,
                                )
                    else:
                        for item in _structured_items(line):
                            if structured_label == "Treatment" and (
                                DOSAGE_PATTERN.search(item)
                                or any(
                                    re.search(rf"(?<!\w){re.escape(variant)}(?!\w)", item, re.IGNORECASE)
                                    for variants in TERM_DICTIONARIES["Medication"].values()
                                    for variant in variants
                                )
                            ):
                                continue
                            add_entity_mention(structured_label, item, original_line)

                if current_section in {"Treatment", "Management", "Primary Care", "Secondary Care", "Tertiary Care"}:
                    recommendation_text = _clean(BULLET_LINE.sub("", original_line))
                    if 25 <= len(recommendation_text) <= 400 and ACTION_CUE.search(recommendation_text):
                        recommendation_id = add_node("Recommendation", recommendation_text, page, original_line)
                        if active_section:
                            add_relationship(active_section, "HAS_RECOMMENDATION", recommendation_id, page, original_line)
                        elif workflow_id:
                            add_relationship(workflow_id, "HAS_RECOMMENDATION", recommendation_id, page, original_line)
                        supported_by(recommendation_id, page, original_line, chunk_id_map)
                        if active_disease:
                            add_relationship(active_disease, "HAS_RECOMMENDATION", recommendation_id, page, original_line)

            for table in page_record.get("tables", []):
                table_section = (
                    _heading(table.get("section_heading", ""))
                    or _last_section_heading(table.get("preceding_text", ""))
                )
                for row in table.get("rows", []):
                    cells = [_clean(str(cell)) for cell in row if _clean(str(cell))]
                    if not cells:
                        continue
                    evidence = " | ".join(cells)
                    table_label = STRUCTURED_SECTION_LABELS.get(table_section)
                    if table_label == "Recommendation":
                        recommendation_text = evidence
                        if 15 <= len(recommendation_text) <= 500:
                            recommendation_id = add_node(
                                "Recommendation", recommendation_text, page, evidence
                            )
                            section_id = next(
                                (
                                    section_id for _, section_type, section_id in page_sections
                                    if section_type == table_section
                                ),
                                workflow_id,
                            )
                            add_relationship(
                                section_id,
                                "HAS_RECOMMENDATION",
                                recommendation_id,
                                page,
                                evidence,
                            )
                            supported_by(recommendation_id, page, evidence, chunk_id_map)
                            if active_disease:
                                add_relationship(
                                    active_disease,
                                    "HAS_RECOMMENDATION",
                                    recommendation_id,
                                    page,
                                    evidence,
                                )
                    elif table_label:
                        item = next((
                            cell for cell in cells
                            if len(cell) >= 3
                            and len(cell) <= 120
                            and len(cell.split()) <= 16
                            and not re.fullmatch(
                                r"(?:title|symptom|finding|investigation|test|treatment|"
                                r"management|drug|medicine|dose|dosage|frequency|duration|"
                                r"category|serial number|parameter|when required|not applicable)",
                                cell,
                                re.IGNORECASE,
                            )
                            and re.search(r"[A-Za-z]{2}", cell)
                        ), None)
                        if item:
                            if table_label == "Treatment" and (
                                DOSAGE_PATTERN.search(item)
                                or any(
                                    re.search(rf"(?<!\w){re.escape(variant)}(?!\w)", item, re.IGNORECASE)
                                    for variants in TERM_DICTIONARIES["Medication"].values()
                                    for variant in variants
                                )
                            ):
                                item = ""
                            if item:
                                add_entity_mention(table_label, item, evidence)
                    for label, canonical_terms in TERM_DICTIONARIES.items():
                        for canonical, variants in canonical_terms.items():
                            if any(
                                re.search(rf"(?<!\w){re.escape(variant)}(?!\w)", evidence, re.IGNORECASE)
                                for variant in variants
                            ):
                                add_entity_mention(label, canonical, evidence)

            for label, lines_for_label, rel_type in (
                ("Contraindication", contraindication_lines, "CONTRAINDICATED_IN"),
                ("RedFlag", red_flag_lines, "HAS_RED_FLAG"),
                ("ReferralCriteria", referral_lines, "REFER_IF"),
            ):
                for evidence in dict.fromkeys(lines_for_label):
                    if not (15 <= len(evidence) <= 500):
                        continue
                    entity_id = add_node(label, evidence, page, evidence)
                    supported_by(entity_id, page, evidence, chunk_id_map)
                    if active_disease:
                        add_relationship(active_disease, rel_type, entity_id, page, evidence)
                    if label == "Contraindication":
                        for canonical, variants in TERM_DICTIONARIES["Medication"].items():
                            if any(re.search(rf"(?<!\w){re.escape(variant)}(?!\w)", evidence, re.IGNORECASE) for variant in variants):
                                canonical = _canonical_term("Medication", canonical)
                                medication_id = f"medication:{_slug(canonical)}"
                                if medication_id in nodes:
                                    add_relationship(medication_id, rel_type, entity_id, page, evidence)

        return {
            "document_id": document_id,
            "guideline_title": title,
            "source_checksum": checksum,
            "extraction_method": EXTRACTION_METHOD,
            "node_count": len(nodes),
            "relationship_count": len(relationships),
            "nodes": list(nodes.values()),
            "relationships": list(relationships.values()),
        }

    @staticmethod
    def _guideline_title(data: dict) -> tuple[str, int, str]:
        metadata_title = (data.get("metadata") or {}).get("title")
        is_volume = re.fullmatch(
            r"ICMR_STW_Volume_\d+\.pdf",
            data.get("document", ""),
            re.IGNORECASE,
        )
        if metadata_title and not is_volume:
            first_page = next(iter(data.get("pages", [])), {})
            return metadata_title, int(first_page.get("page", 1)), metadata_title
        for page_record in data.get("pages", []):
            page_text = page_record.get("text", "")
            match = re.search(
                r"Suggested Citation:\s*(.*?)(?=,\s*New Delhi\b)",
                page_text,
                re.IGNORECASE | re.DOTALL,
            )
            if match:
                evidence = _clean(match.group(0))
                title = _clean(match.group(1)).rstrip(" ,.")
                if title:
                    return title, int(page_record["page"]), evidence
        for page_record in data.get("pages", []):
            lines = [line.strip() for line in page_record.get("text", "").splitlines() if line.strip()]
            for index, line in enumerate(lines):
                if line.casefold() == "special edition on" and index + 1 < len(lines):
                    title = _clean(" ".join(lines[index + 1:index + 3]))
                    return title, int(page_record["page"]), _clean(" ".join(lines[index:index + 3]))
        if metadata_title:
            first_page = next(iter(data.get("pages", [])), {})
            return metadata_title, int(first_page.get("page", 1)), metadata_title
        return data["document"], 1, data["document"]
