"""Materialize spatial observations, not semantic equivalences between concepts."""
import math


LINK_PROMPT = """For a hand-drawn arrow/connector only, include screen_link, otherwise omit it.
Inspect the ink in the snapshot, not the transcript. Identify both ends of the SAME continuous stroke.
Use null if either end is unclear, not near a readable object, or connects to empty space outside a meaningful cell.
For a blank table cell name its visible row and column headers; never invent cell contents.
Use the slide language. Coordinates are relative to the FULL frame, not the enclosing ink box.
Schema: {"ends":[{"label":"short visible object or cell name","point":[x,y],"row":"","column":""},
{"label":"...","point":[x,y],"row":"","column":""}],"head":null,"confidence":"high"}.
head is 0 or 1 ONLY for a visible arrowhead at that end; otherwise null (undirected).
The point must be on the stroke at the corresponding endpoint. Do not infer an arrow direction from text order."""


def _box(b):
    if not isinstance(b, dict):
        return None
    v = [b.get(k) for k in ('x', 'y', 'w', 'h')]
    if not all(type(n) in (int, float) and math.isfinite(n) for n in v):
        return None
    x, y, w, h = v
    return v if min(x,y) >= 0 and min(w,h) > 0 and x+w <= 1.002 and y+h <= 1.002 else None


def _distance(pt, box):
    x,y,w,h = box
    return math.hypot(max(x-pt[0], pt[0]-x-w, 0), max(y-pt[1], pt[1]-y-h, 0))


def endpoints(mark):
    link = mark.get('screen_link')
    if mark.get('type') != 'arrow' or not isinstance(link, dict) or link.get('confidence') != 'high':
        return None
    stamp = mark.get('source_snapshot_timestamp_sec')
    if not mark.get('source_snapshot_path') or type(stamp) not in (int,float) or not math.isfinite(stamp) or stamp < 0:
        return None
    ink = _box(mark.get('annotation_bbox'))
    ends, head = link.get('ends'), link.get('head')
    if not ink or not isinstance(ends, list) or len(ends) != 2 or (
            head is not None and (type(head) is not int or head not in (0,1))):
        return None
    clean = []
    for end in ends:
        if not isinstance(end, dict):
            return None
        label = end.get('label')
        pt = end.get('point')
        if not isinstance(label,str) or not 0 < len(label.strip()) <= 120 or not isinstance(pt,list) or len(pt)!=2:
            return None
        if not all(type(n) in (int,float) and 0 <= n <= 1 for n in pt) or _distance(pt,ink) > .04:
            return None
        clean.append(dict(label=label.strip(), point=pt, **{k:end[k].strip() for k in ('row','column')
                          if isinstance(end.get(k),str) and 0 < len(end[k].strip()) <= 80}))
    if math.dist(clean[0]['point'],clean[1]['point']) < .035:
        return None
    target = _box(mark.get('target_bbox'))
    if target and all(_distance(end['point'], target) > .045 for end in clean):
        return None
    return clean, head


def build_screen_targets(marks, collector):
    for aid, mark in marks.items():
        link = endpoints(mark)
        if not link:
            continue
        ends, head = link
        for i, end in enumerate(ends):
            tid = f"{aid}/endpoint/{i}"
            collector.add(tid, 'type', 'ScreenTarget', dict(**end, scene_id=mark['scene_id'],
                          slide_id=mark['slide_id'], source_annotation=aid, method='snapshot_endpoint_v1'))
            collector.add(aid, 'CONNECTS_ENDPOINT', tid,
                          {'index':i, 'role':'end' if head is None else 'head' if i==head else 'tail'})
            # Link a second visible mark only on the same observed frame, using both label and geometry.
            snapshot = mark.get('source_snapshot_path')
            candidates = [mid for mid,m in marks.items() if snapshot and m.get('source_snapshot_path')==snapshot
                          and m['scene_id']==mark['scene_id'] and m.get('type') in ('circle','underline')
                          and ''.join(str(m.get('target_content') or '').split())==''.join(end['label'].split())
                          and (box:=_box(m.get('target_bbox'))) and _distance(end['point'],box)<=.05]
            if len(candidates)==1:
                collector.add(candidates[0], 'MARKS_TARGET', tid, {'method':'same_snapshot_label_and_position'})
