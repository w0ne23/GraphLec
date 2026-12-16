"""Evidence of a named mark immediately preceding speech, not of simultaneous writing."""
import math
import re
import unicodedata
from collections import defaultdict

RELATION = 'INK_BEFORE_NAMED_SPEECH'
MAX_LEAD_SEC = 1.0
PRECISE = {'localized_stroke_growth_v2', 'persistent_color_onset_v1', 'persistent_color_frame_v1',
           'nested_ink_growth_v1',
           'finished_stroke_backtrack_v1', 'forward_ink_growth_v1', 'source_reviewed_interval_v1'}


def _time(v):
    return not isinstance(v,bool) and isinstance(v,(float,int)) and math.isfinite(v) and v>=0


def precise_onset(mark):
    lo, hi = mark.get('ink_onset_lo'), mark.get('ink_onset_hi')
    if (mark.get('ink_onset_method') in PRECISE and _time(lo) and _time(hi)
            and 0 < hi-lo <= .500001):
        return lo, hi
    return None


def ordered_onsets(strokes):
    """Only order distinct, nonoverlapping (last absent, first visible] intervals."""
    if len(strokes) < 2:
        return {}
    by_time = sorted(strokes, key=lambda rec: rec[1])
    if any(left[2] > right[1] for left, right in zip(by_time, by_time[1:])):
        return {}
    events = [event for _, _, _, event in by_time if event]
    if len(set(events)) != len(events):
        return {}
    return {aid: i for i, (aid, *_) in enumerate(by_time, 1)}


def _phrase(mark):
    field = 'handwritten_content' if mark.get('type')=='handwritten_text' else 'target_content'
    phrase=' '.join(unicodedata.normalize('NFC',str(mark.get(field) or '')).split())
    # Do not use the inferred speech interpretation as evidence of a match.
    if not 2<=len(phrase)<=60 or not re.search(r'[^\W\d_]',phrase):
        return None
    return phrase


def _mentions(text,phrase,leading):
    text=unicodedata.normalize('NFC',text or '')
    words=r'\s+'.join(map(re.escape,phrase.split()))
    particle=r'(?:에서는|에서|으로|이란|라는|에는|은|는|이|가|을|를|의|에|와|과|로|도|란)?'
    prefix=r'^\s*(?:(?:자|네|이제|그럼|그러면|다음은)[,\s]+){0,2}' if leading else r'(?<!\w)'
    return bool(re.search(prefix+words+particle+r'(?!\w)',text,re.IGNORECASE))


def gap_decisions(segments, annotations):
    scenes=defaultdict(list)
    for sid,s in segments.items():
        if s.get('scene_id') and _time(s.get('start')) and _time(s.get('end')) and s['start']<s['end']:
            scenes[s['scene_id']].append((sid,s))
    decisions={}
    for aid,m in annotations.items():
        bounds = precise_onset(m)
        if not bounds or not m.get('scene_id'):
            continue
        lo,hi = bounds
        seq=scenes[m['scene_id']]
        if any(s['start']<hi and lo<s['end'] for _,s in seq):
            continue
        row=decisions[aid]={'onset_lo':lo,'onset_hi':hi}
        future=sorted(((sid,s) for sid,s in seq if s['start']>=hi),key=lambda pair:pair[1]['start'])
        if not future:
            row['reason']='no_next_speech';continue
        sid,s=future[0]
        row.update(segment_id=sid,speech_start=s['start'],gap_sec=round(s['start']-hi,6))
        if s['start']<=hi or s['start']-lo>MAX_LEAD_SEC:
            row['reason']='outside_lead_window';continue
        if len(future)>1 and future[1][1]['start']<s['end']:
            row['reason']='overlapping_transcripts';continue
        phrase=_phrase(m)
        if not phrase or not _mentions(s.get('text'),phrase,True):
            row['reason']='target_not_named_at_start';continue
        if any(0<=lo-prev['end']<=MAX_LEAD_SEC and _mentions(prev.get('text'),phrase,False)
               for _,prev in seq):
            row['reason']='also_named_immediately_before';continue
        row.update(reason='matched',named_target=phrase)
    # Do not assign a single utterance to multiple visually ambiguous marks.
    matched=defaultdict(list)
    for row in decisions.values():
        if row['reason']=='matched':matched[row['segment_id']].append(row)
    for rows in matched.values():
        if len(rows)>1:
            for row in rows:row['reason']='competing_marks'
    return decisions
