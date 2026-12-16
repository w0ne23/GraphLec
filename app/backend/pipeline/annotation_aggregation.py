"""Rebuild structural handwriting aggregates from existing scored observations."""
from collections import defaultdict
import json

from .fusion import annotate_evidence_scores


def annotation_aggregates(annotations):
    groups = {'scene': defaultdict(list), 'slide': defaultdict(list)}
    for annotation in annotations:
        for scope in groups:
            identifier = annotation.get(scope + '_id')
            if identifier:
                groups[scope][identifier].append(annotation)
    result = {'scene': {}, 'slide': {}}
    for scope, nodes in groups.items():
        for identifier, observations in nodes.items():
            scored = annotate_evidence_scores(observations)
            result[scope][identifier] = {
                'annotation_emphasis_total': round(sum(max(0.0, a['score_contribution']) for a in scored), 6),
                'annotation_observation_count': len(scored),
                'annotation_event_count': len({a['evidence_event_id'] for a in scored}),
                'annotation_event_ids': sorted({a['evidence_event_id'] for a in scored}),
                'annotation_aggregation_method': 'max_per_evidence_event',
            }
    return result


def aggregate_properties(scope, original, aggregate=None):
    fields = dict(aggregate or {
        'annotation_emphasis_total': 0.0, 'annotation_observation_count': 0,
        'annotation_event_count': 0, 'annotation_event_ids': [],
        'annotation_aggregation_method': 'max_per_evidence_event',
    })
    if scope == 'scene':
        score = original.get('emphasis_score') or {}
        if isinstance(score, str):
            score = json.loads(score)
        score = dict(score)
        # Preserve fusion's configurable W_ANNOT when a weighted score exists.
        # Profiles without derived scores use the default annotation weight (1).
        if 'annotation' not in score:
            other = max(0.0, float(score.get('context', score.get('total', 0))))
            score['annotation'] = fields['annotation_emphasis_total']
            score['total'] = round(other + score['annotation'], 6)
        elif 'total' not in score:
            score['total'] = round(float(score.get('context', 0)) + float(score['annotation']), 6)
        fields.update(emphasis_score=score, emphasis_total=score['total'])
    return fields
