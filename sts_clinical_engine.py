"""
Social Threat Score — Clinical/Forensic Enhancement Engine
==========================================================
Implements psychological and behavioral risk markers absent from
the original DEF CON 29 pipeline.

Metrics added (priority-ranked):
1. Absolutist word density         — cognitive rigidity proxy
2. Topic fixation index            — obsessional persistence
3. Reply/reciprocity ratio         — social integration vs broadcast hostility
4. Dehumanization lexicon hit rate — direct violence correlate
5. Temporal variance & trajectory  — escalation detection
6. Named-target frequency          — actionable threat specificity
7. Protective-factor language      — false-positive suppression

Author: clinical-enhancement branch
License: GPL-3.0
"""

import re
import math
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Optional

# =============================================================================
# STATIC LEXICA
# =============================================================================

ABSOLUTIST_WORDS = {
    "always", "never", "everyone", "everybody", "no one", "nobody",
    "all", "none", "everything", "nothing", "completely", "totally",
    "absolutely", "entirely", "utterly", "forever", "constantly",
    "inevitable", "impossible", "perfect", "worst", "best",
    "must", "have to", "need to", "should", "ought", "required",
    "definitely", "certainly", "without doubt", "undoubtedly"
}

DEHUMANIZATION_LEXICON = {
    # Animals / vermin
    "vermin", "rodent", "rat", "roach", "parasite", "leech", "pest",
    "insect", "bug", "snake", "dog", "pig", "swine", "ape", "monkey",
    # Objects / waste
    "trash", "garbage", "scum", "filth", "sewage", "waste", "debris",
    "object", "thing", "it", "creature", "specimen",
    # Disease / contamination
    "cancer", "tumor", "plague", "virus", "infection", "disease",
    "infestation", "contamination", "pollution",
    # Subhuman / historical
    "subhuman", "lesser", "primitive", "savage", "barbarian",
    "inferior", "degenerate", "mutant", "abomination", "monster",
    # Threat-conflation
    "enemy", "invader", "infiltrator", "predator"
}

PROTECTIVE_FACTOR_LEXICON = {
    # Help-seeking / care
    "therapy", "therapist", "counseling", "counselor", "medication",
    "meds", "doctor", "psychiatrist", "support group", "aa", "na",
    "rehab", "recovery", "healing", "getting help", "need help",
    "asking for help", "reaching out",
    # Future orientation / goals
    "looking forward", "excited for", "planning", "goal", "dream",
    "career", "school", "degree", "graduation", "promotion",
    "future", "tomorrow", "next year", "someday", "hope",
    # Social tethering / obligations
    "kids", "children", "family", "mom", "dad", "wife", "husband",
    "partner", "girlfriend", "boyfriend", "pet", "dog", "cat",
    "obligations", "responsibilities", "duties", "commitments",
    # Emotional granularity (beyond angry/hate)
    "disappointed", "sad", "lonely", "anxious", "worried", "scared",
    "hurt", "betrayed", "frustrated", "overwhelmed", "tired",
    "exhausted", "numb", "empty", "conflicted", "torn",
    # Conflict resolution / de-escalation intent
    "let it go", "move on", "forgive", "forgiveness", "apologize",
    "sorry", "my fault", "i was wrong", "reflecting", "learning"
}

# =============================================================================
# LINGUISTIC METRICS
# =============================================================================

def absolutist_density(texts: List[str]) -> float:
    """
    Ratio of absolutist tokens to total meaningful tokens.
    Range: 0.0 – ~0.15+.  >0.04 is elevated; >0.08 is clinical concern.
    """
    total_tokens = 0
    abs_hits = 0
    for t in texts:
        tokens = re.findall(r"\b[a-z']+\b", t.lower())
        total_tokens += len(tokens)
        for w in ABSOLUTIST_WORDS:
            abs_hits += len(re.findall(rf"\b{re.escape(w)}\b", t.lower()))
    return abs_hits / total_tokens if total_tokens else 0.0


def dehumanization_rate(texts: List[str]) -> float:
    """
    Dehumanization lexicon hits per 1000 words.
    >2.0 is notable; >5.0 is high concern.
    """
    total_tokens = 0
    dh_hits = 0
    for t in texts:
        tokens = re.findall(r"\b[a-z]+\b", t.lower())
        total_tokens += len(tokens)
        for w in DEHUMANIZATION_LEXICON:
            dh_hits += len(re.findall(rf"\b{re.escape(w)}\b", t.lower()))
    return (dh_hits / total_tokens * 1000) if total_tokens else 0.0


def protective_factor_rate(texts: List[str]) -> float:
    """
    Protective-factor hits per 1000 words.
    Higher = lower estimated risk (used as dampener in final score).
    """
    total_tokens = 0
    pf_hits = 0
    for t in texts:
        tokens = re.findall(r"\b[a-z]+\b", t.lower())
        total_tokens += len(tokens)
        for w in PROTECTIVE_FACTOR_LEXICON:
            pf_hits += len(re.findall(rf"\b{re.escape(w)}\b", t.lower()))
    return (pf_hits / total_tokens * 1000) if total_tokens else 0.0


def named_target_frequency(texts: List[str]) -> Tuple[float, List[str]]:
    """
    Returns (rate of @-mentions per tweet, list of unique handles).
    High rate + repeated targets = targeted threat vs. generalized hostility.
    """
    at_mentions = []
    for t in texts:
        at_mentions.extend(re.findall(r"@([A-Za-z0-9_]+)", t))
    unique_targets = list(set(at_mentions))
    rate = len(at_mentions) / len(texts) if texts else 0.0
    return rate, unique_targets


# =============================================================================
# TEMPORAL / BEHAVIORAL METRICS
# =============================================================================

def temporal_variance_and_trajectory(tweets: List[Tuple[str, datetime]]) -> Dict:
    """
    tweets: list of (text, created_at) tuples, oldest first.
    Returns dict with interval stats, trajectory slope, and cadence flags.
    """
    if len(tweets) < 3:
        return {
            "mean_interval_hours": None,
            "interval_std": None,
            "trajectory_slope": None,
            "cadence_flag": "insufficient_data",
            "burst_count": 0,
        }

    timestamps = [t[1] for t in tweets]
    intervals = [(timestamps[i] - timestamps[i-1]).total_seconds() / 3600.0
                 for i in range(1, len(timestamps))]

    mean_interval = sum(intervals) / len(intervals)
    std_interval = (sum((x - mean_interval) ** 2 for x in intervals) / len(intervals)) ** 0.5

    # Trajectory: split timeline in half, compare post density
    mid = len(tweets) // 2
    first_half_days = max(1, (timestamps[mid-1] - timestamps[0]).total_seconds() / 86400)
    second_half_days = max(1, (timestamps[-1] - timestamps[mid]).total_seconds() / 86400)
    first_density = mid / first_half_days
    second_density = (len(tweets) - mid) / second_half_days
    trajectory_slope = second_density / first_density if first_density else 1.0

    # Burst detection: >3 posts within 1 hour (anywhere in timeline)
    burst_count = 0
    for i in range(len(timestamps)):
        window_end = timestamps[i] + timedelta(hours=1)
        count = sum(1 for ts in timestamps if timestamps[i] <= ts <= window_end)
        if count >= 4:
            burst_count += 1

    cadence_flag = "stable"
    if trajectory_slope > 2.0 and second_density > 5:
        cadence_flag = "escalating"
    elif std_interval / mean_interval > 2.0 if mean_interval else False:
        cadence_flag = "erratic"
    elif mean_interval < 1.0:
        cadence_flag = "high_frequency"

    return {
        "mean_interval_hours": round(mean_interval, 2),
        "interval_std": round(std_interval, 2),
        "trajectory_slope": round(trajectory_slope, 2),
        "cadence_flag": cadence_flag,
        "burst_count": burst_count,
    }


def reply_reciprocity_ratio(texts: List[str]) -> float:
    """
    Fraction of tweets that are replies (start with @) vs broadcast.
    Very low ratio = broadcasting into void (higher risk marker).
    Very high ratio with no back-and-forth = harassment pattern.
    """
    if not texts:
        return 0.0
    replies = sum(1 for t in texts if re.match(r"^\s*@", t))
    return replies / len(texts)


# =============================================================================
# TOPIC FIXATION
# =============================================================================

def topic_fixation_index(texts: List[str], window_size: int = 50, overlap: int = 25) -> float:
    """
    Measures obsessional persistence by Jaccard similarity of top-N words
    across sliding windows of tweets.
    Range 0–1.  >0.35 indicates strong fixation; >0.55 is clinical concern.
    """
    if len(texts) < window_size * 2:
        return 0.0

    def top_words(chunk, n=20):
        tokens = re.findall(r"\b[a-z']+\b", " ".join(chunk).lower())
        # filter stopwords + short words
        filtered = [w for w in tokens if len(w) > 3 and w not in {
            "this", "that", "with", "from", "they", "have", "been", "were",
            "what", "when", "where", "there", "their", "would", "could",
            "should", "about", "after", "before", "being", "over", "under",
            "more", "most", "some", "many", "much", "very", "just", "only",
            "also", "back", "other", "than", "then", "them", "these", "those"
        }]
        counts = Counter(filtered)
        return set([w for w, _ in counts.most_common(n)])

    similarities = []
    i = 0
    while i + window_size <= len(texts):
        window_a = texts[i:i + window_size]
        window_b = texts[i + overlap:i + overlap + window_size]
        if len(window_b) < window_size:
            break
        words_a = top_words(window_a)
        words_b = top_words(window_b)
        union = words_a | words_b
        inter = words_a & words_b
        sim = len(inter) / len(union) if union else 0.0
        similarities.append(sim)
        i += overlap

    return sum(similarities) / len(similarities) if similarities else 0.0


# =============================================================================
# COMPOSITE SCORING MODEL
# =============================================================================

def normalize(value: float, low: float, high: float) -> float:
    """Clamp-normalize to 0.0–1.0 range."""
    if high == low:
        return 0.0
    return max(0.0, min(1.0, (value - low) / (high - low)))


def compute_clinical_threat_score(
    texts: List[str],
    tweets_with_ts: Optional[List[Tuple[str, datetime]]] = None,
    follow_ratio: float = 1.0,
    verified: bool = False,
) -> Dict:
    """
    Multiplicative-weighted composite score (0–100) with sub-scores.

    Weights reflect clinical violence-risk literature:
    - Dehumanization & fixation are multiplicative amplifiers.
    - Protective factors logarithmically dampen.
    - Temporal escalation is a force-multiplier.
    """

    # --- Linguistic sub-scores (0–10 each, then normalized) ---
    abs_dens = absolutist_density(texts)
    dehum = dehumanization_rate(texts)
    prot = protective_factor_rate(texts)
    fix = topic_fixation_index(texts)
    at_rate, unique_targets = named_target_frequency(texts)
    reply_ratio = reply_reciprocity_ratio(texts)

    # Normalize each to 0–1 using empirically-informed thresholds
    s_abs = normalize(abs_dens, 0.0, 0.08)          # >8% = max
    s_dehum = normalize(dehum, 0.0, 5.0)            # >5 per 1k = max
    s_fix = normalize(fix, 0.0, 0.55)               # >0.55 = max
    s_at = normalize(at_rate, 0.0, 0.5)             # >50% tweets contain @ = max
    s_reply = normalize(reply_ratio, 0.0, 1.0)      # linear

    # --- Protective dampener (0–1, inverted so high = protective) ---
    protective_dampener = 1.0 - normalize(prot, 0.0, 8.0)  # >8 per 1k = max dampening
    protective_dampener = max(0.3, protective_dampener)      # floor at 0.3 (never fully erased)

    # --- Behavioral / temporal (0–1) ---
    temporal = temporal_variance_and_trajectory(tweets_with_ts or [])
    cadence_mult = 1.0
    if temporal["cadence_flag"] == "escalating":
        cadence_mult = 1.35
    elif temporal["cadence_flag"] == "erratic":
        cadence_mult = 1.15
    elif temporal["cadence_flag"] == "high_frequency":
        cadence_mult = 1.10
    if temporal.get("burst_count", 0) > 2:
        cadence_mult += 0.10

    # --- Legacy factors (recalibrated) ---
    # Follow ratio: 0–1, with very low being riskier
    if follow_ratio > 2.0:
        s_follow = 0.2   # follow-far-more-than-followed = spam/bot
    elif follow_ratio > 1.0:
        s_follow = 0.4
    elif follow_ratio > 0.1:
        s_follow = 0.6
    elif follow_ratio > 0.01:
        s_follow = 0.85
    else:
        s_follow = 1.0   # near-zero = anonymous / throwaway

    # Verified: in 2025 X, purchased verification ≠ credibility.
    # Historically verified (journalist/celebrity) slightly lower risk.
    # We treat unverified as baseline; verified only adds modestly.
    s_verified = 0.15 if verified else 0.0

    # --- Weighted composite ---
    # Base risk = linguistic + behavioral + legacy
    # Amplifiers: dehumanization & fixation multiply
    # Dampener: protective factors
    # Multiplier: temporal escalation

    base_risk = (
        s_abs * 1.0 +
        s_dehum * 1.5 +
        s_fix * 1.25 +
        s_at * 0.75 +
        s_follow * 0.75 +
        s_verified * 0.25 +
        s_reply * 0.50          # low reply ratio = broadcast hostility
    ) / 6.0                     # normalize to ~0–1

    # Multiplicative amplifier for dehumanization + fixation co-occurrence
    if s_dehum > 0.3 and s_fix > 0.3:
        amplifier = 1.4
    elif s_dehum > 0.3 or s_fix > 0.3:
        amplifier = 1.2
    else:
        amplifier = 1.0

    # Final score
    raw_score = base_risk * amplifier * cadence_mult * protective_dampener
    final_score = round(raw_score * 100, 1)

    return {
        "clinical_threat_score": final_score,
        "risk_tier": _risk_tier(final_score),
        "sub_scores": {
            "absolutist_density": round(abs_dens, 4),
            "absolutist_score": round(s_abs * 10, 2),
            "dehumanization_rate": round(dehum, 2),
            "dehumanization_score": round(s_dehum * 10, 2),
            "topic_fixation": round(fix, 4),
            "fixation_score": round(s_fix * 10, 2),
            "at_mention_rate": round(at_rate, 4),
            "target_specificity_score": round(s_at * 10, 2),
            "reply_ratio": round(reply_ratio, 4),
            "broadcast_score": round(s_reply * 10, 2),
            "follow_ratio": round(follow_ratio, 4),
            "follow_score": round(s_follow * 10, 2),
            "verified": verified,
            "verified_score": round(s_verified * 10, 2),
            "protective_factor_rate": round(prot, 2),
            "protective_dampener": round(protective_dampener, 2),
        },
        "temporal_profile": temporal,
        "unique_targets": unique_targets,
        "interpretation": _interpretation(final_score, temporal["cadence_flag"]),
    }


def _risk_tier(score: float) -> str:
    if score < 15:
        return "MINIMAL"
    if score < 30:
        return "LOW"
    if score < 50:
        return "MODERATE"
    if score < 70:
        return "ELEVATED"
    if score < 85:
        return "HIGH"
    return "CRITICAL"


def _interpretation(score: float, cadence: str) -> str:
    lines = []
    if score < 15:
        lines.append("Minimal risk indicators. Profile shows normative language patterns, social reciprocity, and/or protective-factor expression.")
    elif score < 30:
        lines.append("Low risk. Some isolated linguistic markers may be present, but offset by protective factors or low persistence.")
    elif score < 50:
        lines.append("Moderate risk. Observable fixation and/or dehumanization language, but without temporal escalation or targeted specificity. Monitoring warranted.")
    elif score < 70:
        lines.append("Elevated risk. Co-occurrence of rigid cognition, dehumanization, and/or fixation. Protective factors are weak or absent.")
    elif score < 85:
        lines.append("High risk. Multiple clinical red flags present: probable obsessional fixation, dehumanization, and declining protective buffers.")
    else:
        lines.append("CRITICAL. All major risk amplifiers active. Escalation trajectory, dehumanization, fixation, and low protective factors co-occur.")

    if cadence == "escalating":
        lines.append("Temporal trajectory shows accelerating post density — a known near-term escalation marker.")
    elif cadence == "erratic":
        lines.append("Erratic posting cadence may indicate sleep disruption, substance use, or cognitive instability.")
    elif cadence == "high_frequency":
        lines.append("Sustained high-frequency posting suggests reduced offline engagement / social tethering.")

    return " ".join(lines)
