import assert from 'node:assert/strict'
import test from 'node:test'
import { inlineEvidence, splitEvidence, slideRanges } from '../src/lib/compareEvidence.mjs'

test('only a matching slide source can resolve a slash-form citation', () => {
  const evidence_metadata = {items: [{id:'slide_026', kind:'slide_text', slide_numbers:[26], start_sec:2045}]}
  const result = {answer:'설명 (slide/026)', evidence_metadata}
  assert.deepEqual(splitEvidence(result).cited.map(s => s.id), ['slide_026'])
  assert.equal(inlineEvidence(result).find(p => p.sources).sources[0].start_sec, 2045)
  for (const answer of ['(slide/027)', '(slide/0260)', '(other/slide/026)']) {
    assert.equal(splitEvidence({...result, answer}).cited.length, 0)
    assert.deepEqual(inlineEvidence({...result, answer}), [{text:answer}])
  }
})

test('a graph edge is one source, not a citation to the two endpoint texts', () => {
  const src='graphrag/entity/aaaa', dst='graphrag/entity/bbbb', edge=src+' → '+dst
  const evidence_metadata={items:[{id:src},{id:dst},{id:edge,kind:'graphrag_relationship'}]}
  assert.deepEqual(splitEvidence({answer:'('+edge+')',evidence_metadata}).cited.map(x=>x.id),[edge])
  assert.deepEqual(splitEvidence({answer:'('+edge+', '+src+')',evidence_metadata}).cited.map(x=>x.id),[edge,src])
})

test('a supplied original frame is a timed source, not an implicit citation', () => {
  const id='frame/0123456789ab-321-0123456789abcdef'
  const metadata={items:[{id,kind:'frame',start_sec:10.70},{id:'segment/0001',kind:'segment'}]}
  assert.equal(splitEvidence({answer:'발화 (segment/0001)',evidence_metadata:metadata}).other[0].id,id)
  const cited=inlineEvidence({answer:'화면 ('+id+').',evidence_metadata:metadata}).find(p=>p.sources)
  assert.equal(cited.sources[0].start_sec,10.70)
  assert.deepEqual(splitEvidence({answer:'('+id+')',evidence_metadata:{items:[]}}).unresolved,[id])
})

const items = [
  { id:'segment/0242', slide_numbers:[21] },
  { id:'graphrag/entity/ab12', kind:'graphrag_entity', text:'유사어\n설명', slide_numbers:[9,17,21] },
  { id:'segment/0217', slide_numbers:[17] },
  { id:'slide_017', kind:'slide_text', slide_numbers:[17] },
  ...[83,84,85].map(n => ({ id:'annotation/00'+n, slide_numbers:[17] })),
]
test('ink links seek to the interpreted frame, never the first pixel or chunk fallback', () => {
  for (const frame of [415.5, 0, null, -1, undefined]) {
    const result = splitEvidence({answer:'관측 (annotation/0191, segment/0082).',
      evidence_metadata:{items:[{id:'annotation/0191',kind:'annotation',start_sec:405.5,playback_sec:frame}]},
      retrieved_chunks:[{linked_node_id:'annotation/0191',start_sec:405.5},{linked_node_id:'segment/0082',start_sec:394.6}]})
    assert.equal(result.cited[0].start_sec, Number.isFinite(frame) && frame>=0 ? frame : null)
    assert.equal(result.cited[1].start_sec,394.6)
  }
})
function split(answer, extra={}) {
  return splitEvidence({ answer, evidence_metadata:{items}, ...extra })
}
test('inline links stay with their claim and do not imply another nearby mark was cited', () => {
  const parts = inlineEvidence({answer:'첫 설명 (segment/0217, annotation/0084). 둘째 (음성 구간 0242). 식 (x+1).',evidence_metadata:{items}})
  assert.deepEqual(parts.filter(p=>p.sources).map(p=>p.sources.map(s=>s.id)),
    [['segment/0217','annotation/0084'],['segment/0242']])
  assert.deepEqual(parts.filter(p=>p.text).map(p=>p.text),['첫 설명 ','. 둘째 ','. 식 (x+1).'])
  for (const answer of ['근거 없음.', '확인 (annotation/9999).', '발화 (segment/0217에서 언급).']) {
    assert.deepEqual(inlineEvidence({answer,evidence_metadata:{items}}),[{text:answer}])
  }
})
test('citations follow answer order independently of retrieval and screen pairing', () => {
  const r = split('설명 (segment/0217, annotation/0084, annotation/0085). 추가 설명 (segment/0242).',
    { retrieved_chunks:[{linked_node_id:'segment/0217', start_sec:1685.3}] })
  assert.deepEqual(r.cited.map(i=>i.id), ['segment/0217','annotation/0084','annotation/0085','segment/0242'])
  assert.equal(r.cited[0].start_sec,1685.3)
  assert.equal(r.other.length,3)
})
test('a slide mention is not a citation and a slide citation does not cite every source on it', () => {
  const r = split('슬라이드 21에 이어서 설명한다 (슬라이드 17 본문).')
  assert.deepEqual(r.cited.map(i=>i.id),['slide_017'])
  assert.deepEqual(split('자료 부족', {related_slides:[{slide_number:17}]}).cited,[])
  assert.deepEqual(split('(슬라이드 21)').unresolved,['슬라이드 21'])
})
test('reference formats, missing IDs and deduplication', () => {
  for (const answer of ['[필기 기록 0083–0085]', '【annotation/0083~annotation/0085】']) {
    assert.deepEqual(split(answer).cited.map(i=>i.id), ['annotation/0083','annotation/0084','annotation/0085'])
  }
  const r = split('유사어는 ... (유사어 개념); segment/02420; (음성 구간 0217), segment/0217.')
  assert.deepEqual(r.cited.map(i=>i.id),['graphrag/entity/ab12','segment/0217'])
  assert.deepEqual(r.unresolved,['segment/02420'])
  assert.equal(slideRanges([9,10,11,12,13,14,18,19,20]),'9~14, 18~20')
})
