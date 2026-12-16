import '../styles/evidence-metadata.css'
import { evidencePlaybackSec, slideRanges } from '../lib/compareEvidence.mjs'

const kinds = {
  segment: '발화', annotation: '필기', slide: '슬라이드', slide_text: '슬라이드',
  slide_concept: '슬라이드·개념', visual_asset: '시각자료', graphrag_entity: '개념',
  graphrag_relationship: '개념 관계', sub_concept: '하위 개념', structural_row: '구조 조회',
  lance_strict: '벡터 검색', lance_soft: '보조 검색',
}

function fmt(value) {
  return typeof value === 'number' ? Number(value.toFixed(4)).toString() : '—'
}

function SlideMetrics({ item, slides }) {
  const numbers = item.slide_numbers || []
  if (!numbers.length) return <p className="em-slide">연결된 슬라이드 없음</p>
  const concept = item.kind === 'graphrag_entity' || item.kind === 'graphrag_relationship'
  const unmeasured = numbers.every(n => slides?.[n]?.status === '미측정')
  const label = (concept ? '개념 관련 슬라이드 ' : '슬라이드 ') + slideRanges(numbers)
  if (unmeasured) return <p className="em-slide"><b>{label}</b> · 이 단계는 강조·필기 점수를 사용하지 않음</p>
  const metrics = numbers.map(n => {
    const s = slides?.[n] || {}
    return <p className="em-slide" key={n}><b>슬라이드 {n} 전체</b>
      {' · 강조 점수 '}{fmt(s.emphasis)}{' · 필기 점수 '}{fmt(s.ink_score)}
      {' · 필기 이벤트 '}{s.ink_count == null ? (s.status || '미확인') : `${s.ink_count}개`}</p>
  })
  return concept ? <details><summary>{label}</summary>{metrics}</details> : metrics
}

export default function EvidenceMetadata({ data, title='근거별 메타데이터', expanded, onSeek, timeLabel }) {
  if (!data?.items?.length) return null
  return (
    <details className="evidence-metrics" open={expanded}>
      <summary>{title} ({data.items.length})</summary>
      <ol>{data.items.map((item, index) => (
        <li key={`${item.id}:${index}`}>
          <strong>{kinds[item.kind] || item.kind}</strong> <code>{item.id}</code>
          {onSeek && evidencePlaybackSec(item) != null && <button type="button" className="lc-seek" onClick={() => onSeek(evidencePlaybackSec(item))}>
            {timeLabel(evidencePlaybackSec(item))} 영상 보기</button>}
          {item.text && <p>{item.text}</p>}
          <dl>
            {Object.entries({'검색 점수': item.retrieval_score, '제목 일치': item.title_match,
              '검색 일치': item.search_match, ...item.extra}).map(([label, value]) =>
              <div key={label}><dt>{label}</dt><dd>{fmt(value)}</dd></div>)}
          </dl>
          <SlideMetrics item={item} slides={data.slides} />
        </li>
      ))}</ol>
    </details>
  )
}
