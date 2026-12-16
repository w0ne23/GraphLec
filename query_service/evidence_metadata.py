"""Presentation metadata for answer evidence, collected after ranking. No model calls."""
import math
import re


def load_slides(session, stem):
    if session is None:
        return {}
    rows = session.run("""
        MATCH (s:Slide {stem:$stem})
        WHERE s.slide_number IS NOT NULL AND NOT coalesce(s.is_synthetic,s.synthetic,false)
        RETURN s.slide_number AS number, s.emphasis_total AS emphasis,
               s.annotation_emphasis_total AS ink_score, s.annotation_event_count AS ink_count,
               s.annotation_observation_count AS observations,
               properties(s).annotation_analysis_complete AS analysis_complete
    """, stem=stem)
    baseline = re.search(r'(?:^|[-_])L[123]$', stem, re.I) is not None
    result = {}
    for r in rows:
        # Empty legacy aggregates alone cannot prove the slide was analyzed.
        observed = not baseline and ((r['observations'] or 0)>0 or r['analysis_complete'] is True)
        result[int(r['number'])] = dict(emphasis=None if baseline else r['emphasis'],
            ink_score=r['ink_score'] if observed else None, ink_count=r['ink_count'] if observed else None,
            status='미측정' if baseline else '집계됨' if observed else '관측 여부 미확인')
    return result


def _number(v):
    return v if type(v) in (int,float) and math.isfinite(v) else None


def load_annotation_frames(session, stem, ids):
    keys = sorted({k for k in ids if isinstance(k,str) and k.startswith('annotation/')})
    if not keys:
        return {}
    records = session.run("""
        MATCH (a:AnnotationEmphasis {stem:$stem}) WHERE a.id IN $ids
        RETURN a.id AS id, properties(a).source_snapshot_timestamp_sec AS frame
    """,stem=stem,ids=keys)
    return {r['id']:r['frame'] for r in records if _number(r['frame']) is not None and r['frame'] >= 0}


def evidence_catalog(slides, items=(), chunks=(), rows=(), screen_refs=(), annotation_frames=None,
                     *, question=None):
    entries = {}

    def add(key, kind, text, slide=None, related=(), row=None, score=None, uid=None, start=None):
        row = row or {}
        numbers = sorted({int(n) for n in ([slide] if slide is not None else related or [])
                          if _number(n) is not None and n>0})
        identity = (uid or key,tuple(numbers))
        if identity in entries:
            return
        entry = entries[identity] = dict(id=key,kind=kind,text=str(text or '')[:900 if question else 240],slide_numbers=numbers,
                            start_sec=_number(start),
                            retrieval_score=_number(score),title_match=_number(row.get('title_relevance')),
                            search_match=_number(row.get('relevance')))
        optional = {'표시 점수': row.get('score') if kind=='annotation' else None,
                    '개념 강조 가중치': row.get('emphasis_boost_local'),
                    '개념 최종 가중치': row.get('final_weight'), '관계 가중치': row.get('weight'),
                    '강조 반영 관계 가중치': row.get('emphasis_edge_weight')}
        entry['extra'] = {k:_number(v) for k,v in optional.items() if _number(v) is not None}
        if kind == 'annotation' or str(key).startswith('annotation/'):
            # An approximate pixel onset is not a frame showing the recognized shape.
            frame = (annotation_frames or {}).get(key, row.get('source_snapshot_timestamp_sec'))
            entry['playback_sec'] = frame if _number(frame) is not None and frame >= 0 else None

    for it in items:
        row = it.row or {}
        key = it.linked_node_id or (f"{row['src_id']} → {row['tgt_id']}" if row.get('src_id') and row.get('tgt_id') else it.uid)
        text = it.passage(question, 900) if question else it.text
        add(key,it.kind,text,it.slide_number,row.get('slide_numbers'),row,
            it.retrieval_score if it.retrieval_score is not None else it.lance_score,uid=it.uid,start=it.start_sec)
    row_index = {r[k]:r for r in rows for k in ('segment_id','annotation_id','visual_asset_id','slide_id')
                 if r.get(k) and (k!='slide_id' or not any(r.get(i) for i in ('segment_id','annotation_id','visual_asset_id')))}
    for i,c in enumerate(chunks):
        key = c.linked_node_id or c.chunk_id
        row = rows[i] if c.chunk_type=='structural_row' and i<len(rows) else row_index.get(key)
        kind = 'visual_asset' if row and row.get('visual_asset_id') else c.chunk_type
        add(key,kind,c.text,c.slide_number,row=row,score=c.score,start=getattr(c,'start_sec',None))
    for ref in screen_refs:
        existing = {e['id'] for e in entries.values()}
        for key in ref['annotation_ids']:
            if key not in existing:
                add(key,'annotation',ref['description'],ref['slide_number'])
        quote=ref.get('paired_utterance')
        if quote and quote['id'] not in existing:
            add(quote['id'],'segment',quote['text'],ref['slide_number'],start=quote.get('start'))
    used = {n for entry in entries.values() for n in entry['slide_numbers']}
    return {'items':list(entries.values()),'slides':{n:slides[n] for n in sorted(used) if n in slides}}


def metadata_context(catalog):
    if not catalog['items']:
        return ''
    def fmt(v):
        return '—' if v is None else f'{v:.4g}' if isinstance(v,float) else str(v)
    lines=['[근거별 메타데이터: 강의 원문 아님. 점수는 내용이나 표시의 존재를 증명하지 않는다. '
           '—는 미제공이며 0이 아니다. 슬라이드 전체 집계를 개별 근거 점수로 해석하지 않는다.]',
           '슬라이드 | 전체 강조 점수 | 필기 집계 점수 | 필기 이벤트 수 | 필기 관측 상태']
    for n,v in catalog['slides'].items():
        lines.append(' | '.join(map(fmt,(n,v['emphasis'],v['ink_score'],v['ink_count'],v['status']))))
    lines.append('근거 ID | 슬라이드 | 검색 점수 | 제목 일치 | 검색 일치')
    for e in catalog['items']:
        lines.append(' | '.join((e['id'],','.join(map(str,e['slide_numbers'])) or '—',
            fmt(e['retrieval_score']),fmt(e['title_match']),fmt(e['search_match']))) +
            ''.join(f' | {k}: {fmt(v)}' for k,v in e['extra'].items()))
    return '\n'.join(lines)
