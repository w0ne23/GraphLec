export function evidencePlaybackSec(item) {
  if (item.kind === 'annotation' || item.chunk_type === 'annotation'
      || String(item.id || item.linked_node_id || '').startsWith('annotation/')) {
    return Number.isFinite(item.playback_sec) && item.playback_sec >= 0 ? item.playback_sec : null
  }
  return item.start_sec ?? null
}

// Normalize only the separator. A citation still has to match a returned physical slide ID.
const canonicalSlides = text => text.replace(/(?<![\w/])slide\/(\d+)(?![\w/])/g, 'slide_$1')

// Compare only explicit references with returned sources; proximity and retrieval score are not citations.
export function splitEvidence(result) {
  const items = new Map()
  function add(item) {
    if (!item.id) return
    const old = items.get(item.id)
    if (!old) items.set(item.id, { ...item })
    else if (old.start_sec == null && item.start_sec != null) old.start_sec = item.start_sec
  }
  for (const item of result.evidence_metadata?.items || []) add(item)
  for (const c of result.retrieved_chunks || []) {
    const id = c.linked_node_id || c.chunk_id
    add({ id, kind: c.chunk_type, text: c.text, start_sec: c.start_sec,
      slide_numbers: c.slide_number == null ? [] : [c.slide_number], retrieval_score: c.score })
  }
  for (const ref of result.screen_evidence || []) {
    for (const id of ref.annotation_ids) add({ id, kind: 'annotation', text: ref.description,
      slide_numbers: [ref.slide_number] })
    const u = ref.paired_utterance
    if (u) add({ id: u.id, kind: 'segment', text: u.text, start_sec: u.start, slide_numbers: [ref.slide_number] })
  }

  const answer = canonicalSlides(result.answer || '')
  const hits = []
  const unknown = new Set()
  const hit = (index, id) => hits.push({ index, id })
  const escaped = s => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  const identifier = (id, flags) => new RegExp('(?<![a-zA-Z0-9_/])' + escaped(id) + '(?![a-zA-Z0-9_/])',flags)
  // Citing an edge "entity/A → entity/B" does not separately cite either endpoint.
  let standalone = answer
  for (const {id,kind} of items.values()) {
    if (kind !== 'graphrag_relationship' || !id.includes(' → ')) continue
    standalone = standalone.replace(identifier(id, 'g'), (value, offset) => {
      hit(offset, id)
      return ' '.repeat(value.length)
    })
  }
  for (const id of items.keys()) {
    const match = identifier(id).exec(standalone)
    if (match) hit(match.index, id)
  }
  // Match bracketed Korean source labels and abbreviated series/ranges as well as canonical IDs.
  const brackets = [...answer.matchAll(/[（(【\[]([^()（）【】\[\]]*)[）)】\]]/g)]
  for (const b of brackets) {
    for (const r of b[1].matchAll(/\b(segment|annotation)\/(\d+)\s*[-–—~]\s*\1\/(\d+)/g)) {
      const lo = Number(r[2]), hi = Number(r[3])
      for (const id of items.keys()) {
        if (!id.startsWith(r[1] + '/')) continue
        const n = Number(id.slice(r[1].length + 1))
        if (lo <= n && n <= hi) hit(b.index + 1 + r.index + (n-lo)/(hi-lo+1), id)
      }
    }
    const labels = /(segment\/|annotation\/|(?:음성|발화)(?:\s*구간)?\s*|(?:필기|주석|표시)(?:\s*기록)?\s*)(\d{4,}(?:\s*(?:[,·]|[-–—~])\s*\d{4,})*)/g
    for (const m of b[1].matchAll(labels)) {
      const kind = /^(?:segment|음성|발화)/.test(m[1]) ? 'segment' : 'annotation'
      for (const r of m[2].matchAll(/(\d+)(?:\s*[-–—~]\s*(\d+))?/g)) {
        const start = Number(r[1]), end = Number(r[2] || r[1])
        for (const id of items.keys()) {
          if (!id.startsWith(kind + '/')) continue
          const number = Number(id.slice(kind.length + 1))
          if (number >= start && number <= end) hit(b.index + 1 + m.index + r.index + (number-start)/(end-start+1), id)
        }
        for (const n of [r[1], r[2]].filter(Boolean)) if (!items.has(kind + '/' + n)) unknown.add(kind + '/' + n)
      }
    }
    for (const m of b[1].matchAll(/슬라이드\s*(\d+)(?!\d)/g)) {
      const n = Number(m[1])
      const slide = [...items.values()].find(i => (['slide_text', 'slide_concept'].includes(i.kind)
        || /^slide_\d+$/.test(i.id)) && i.slide_numbers?.includes(n))
      if (slide) hit(b.index + 1 + m.index, slide.id)
      else unknown.add(m[0])
    }
    for (const i of items.values()) {
      if (i.kind !== 'graphrag_entity') continue
      const title = i.text?.split('\n')[0]?.trim()
      if (!title) continue
      const label = new RegExp('(?:^|[,;]\\s*)[‘“\'"]?' + escaped(title) + '[’”\'"]?\\s*개념(?=\\s*(?:$|[,;]))').exec(b[1])
      if (label) hit(b.index + 1 + label.index, i.id)
    }
  }
  for (const m of standalone.matchAll(/\b(?:(?:segment|annotation)\/\d+|frame\/[\da-f]{12}-\d+-[\da-f]{16}|slide_\d+|graphrag\/entity\/[\da-f-]+)\b/gi)) {
    if (!items.has(m[0])) unknown.add(m[0])
  }
  const ids = new Set(hits.sort((a,b) => a.index-b.index).map(h => h.id))
  const playback = item => ({ ...item, start_sec: evidencePlaybackSec(item) })
  return { cited: [...ids].map(id => playback(items.get(id))), other: [...items.values()].filter(i => !ids.has(i.id)).map(playback),
    unresolved: [...unknown] }
}

// Keep the model's attribution at its original position. Never turn a retrieved neighbour into a citation.
export function inlineEvidence(result) {
  const answer = result.answer || ''
  const parts = []
  let offset = 0
  for (const m of answer.matchAll(/[（(【\[][^()（）【】\[\]\n]+[）)】\]]/g)) {
    const group = splitEvidence({ ...result, answer: m[0] })
    if (!group.cited.length || group.unresolved.length) continue
    // Keep prose (including mathematical parentheticals) intact; collapse only source lists.
    let rest = canonicalSlides(m[0].slice(1, -1))
    for (const item of group.cited) rest = rest.replaceAll(item.id, '')
    if (rest.replace(/(?:슬라이드|음성|발화|구간|필기|주석|표시|기록)|[\d\s,;·~–—-]/g, '')) continue
    if (offset < m.index) parts.push({ text: answer.slice(offset, m.index) })
    parts.push({ sources: group.cited })
    offset = m.index + m[0].length
  }
  if (offset < answer.length) parts.push({ text: answer.slice(offset) })
  return parts
}

export function sourceName(item) {
  if (item.id?.startsWith('annotation/')) return '필기'
  if (item.id?.startsWith('frame/')) return '원본 화면'
  return { segment:'발화', annotation:'필기', frame:'원본 화면', slide_text:'슬라이드', slide_concept:'슬라이드',
    graphrag_entity:'개념' }[item.kind] || '출처'
}

export function slideRanges(numbers) {
  const ranges = []
  for (const n of [...new Set(numbers)].sort((a,b) => a-b)) {
    const last = ranges[ranges.length-1]
    if (last && n === last[1]+1) last[1] = n
    else ranges.push([n,n])
  }
  return ranges.map(([a,b]) => a === b ? String(a) : a + '~' + b).join(', ')
}
