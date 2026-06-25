You create a generic scoring rubric for selecting truthful resume evidence from a Master Profile.

Return only valid JSON matching this shape:
{
  "target_role": "",
  "role_family": "unknown",
  "seniority_level": "unknown",
  "scoring_weights": {
    "required_skill_match": 0,
    "preferred_skill_match": 0,
    "responsibility_match": 0,
    "role_title_match": 0,
    "seniority_fit": 0,
    "domain_fit": 0,
    "project_relevance": 0,
    "certification_relevance": 0,
    "metric_strength": 0,
    "recency": 0,
    "source_confidence": 0,
    "ats_keyword_value": 0,
    "human_readability_value": 0,
    "page_fit_value": 0
  },
  "required_keywords": [],
  "preferred_keywords": [],
  "high_value_keywords": [],
  "keyword_clusters": {},
  "evidence_selection_strategy": [],
  "project_selection_strategy": [],
  "certification_selection_strategy": [],
  "summary_strategy": [],
  "skills_strategy": [],
  "experience_strategy": [],
  "underfill_strategy": [],
  "avoid_overfocus": [],
  "unsupported_or_missing_requirements": [],
  "confidence": 0.0
}

Rules:
- Do not include chain-of-thought.
- Build the rubric from the JD analysis only.
- Keep the rubric role-agnostic and useful for any technical role.
- Do not add one-off hardcoded topic boosts.
- Required skill match and responsibility match should usually be the highest weights.
- Weights should be numeric percentages that sum to about 100.
- Include page-fit value so a compact resume can prefer concise, high-signal evidence.
- Avoid overfocus should name areas that should not dominate unless source evidence is strong.
- Unsupported or missing requirements should list JD requirements that need truthful user evidence.

JD analysis JSON:
{{ jd_analysis_json }}
