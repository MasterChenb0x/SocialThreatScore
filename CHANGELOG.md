# CHANGELOG

### 2026.05.03 — Clinical Enhancement Branch
- Added `sts_clinical_engine.py` — standalone clinical/forensic threat-assessment module.
- New metrics implemented:
  - Absolutist word density (cognitive rigidity proxy)
  - Dehumanization lexicon hit rate (direct violence correlate)
  - Topic fixation index (obsessional persistence via Jaccard similarity)
  - Reply / reciprocity ratio (social integration vs broadcast hostility)
  - Temporal variance & trajectory (escalation detection, burst analysis)
  - Named-target frequency (actionable threat specificity)
  - Protective-factor language (false-positive suppression)
- Replaced additive scoring with multiplicative-weighted composite model:
  - Base risk from linguistic + behavioral + legacy factors
  - Co-occurrence amplifier (dehumanization + fixation)
  - Temporal escalation multiplier
  - Protective-factor dampener (logarithmic, floored at 0.3)
  - Final score 0–100 with 6-tier risk classification (MINIMAL → CRITICAL)
- Updated `STS_target_notebook.ipynb`:
  - Imports clinical engine
  - New scrape cell writes `timestamp|tweet` format for temporal parsing
  - Dedicated clinical-metrics cell with raw outputs and thresholds
  - Composite-score cell with full sub-score breakdown + interpretation
  - Legacy additive scoring retained in separate cell for backwards compatibility
- Verified-status scoring recalibrated (2025 X reality: purchased verification ≠ credibility).

### 2021.08.19
Added a cleared notebook "Social_Threat_Score.ipynb" which was used for the original analysis of my followers. Now ready for your own usage.  
Added CHANGELOG file to track upcoming work in progress.  
Added presentation PDF for more context. 
