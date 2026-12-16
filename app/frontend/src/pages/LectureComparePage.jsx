import { useEffect, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { askQa, getLectureDetail } from '../lib/api'
import EvidenceMetadata from '../components/EvidenceMetadata'
import { inlineEvidence, sourceName, splitEvidence } from '../lib/compareEvidence.mjs'
import '../styles/lecture-compare.css'

const inputsByLevel = {
  L1: '원시 전사문',
  L2: '전사문 + 슬라이드 텍스트',
  L3: '전사문 + 슬라이드 텍스트·시각자료',
  L4: 'L3 + 필기·강조와 시간 연결',
}

function formatTime(seconds) {
  if (seconds == null || !Number.isFinite(Number(seconds)) || Number(seconds) < 0) return ''
  const total = Math.floor(Number(seconds))
  return `${String(Math.floor(total / 60)).padStart(2, '0')}:${String(total % 60).padStart(2, '0')}`
}

export function LevelResult({ level, result, onRetry, videoUrl, selection, onSelect, evaluation, status }) {
  const ready = result?.status === 'ready'
  const pending = result?.status === 'pending'
  const groups = ready ? splitEvidence(result.data) : null
  const slides = result?.data?.evidence_metadata?.slides
  const seek = videoUrl ? sec => onSelect(level, sec) : undefined
  const screens = ready ? result.data.screen_evidence || [] : []
  const paired = screens.find(ref => ref.jointly_cited && ref.paired_utterance)

  return (
    <section className={`lc-level${level === 'L4' ? ' lc-level--graphlec' : ''}`} aria-label={level} aria-busy={pending}>
      <div className="lc-level-header">
        <h2>{level}{level === 'L4' && <span className="lc-brand">GraphLec</span>}</h2>
        {evaluation ? status : <Link to={`/lectures/${encodeURIComponent(level)}`}>강의 보기</Link>}
      </div>
      <p className="lc-input-type">{inputsByLevel[level]}</p>
      <div className="lc-answer" aria-live="polite">
        {ready ? (result.data.answer ? inlineEvidence(result.data).map((part,i) => part.sources
          ? part.sources.map(src => <details key={i + ':' + src.id} style={{display:'inline-block',verticalAlign:'top'}}
              onToggle={e => { if (e.currentTarget.open && src.start_sec != null) seek?.(src.start_sec) }}>
              <summary>{sourceName(src)} {formatTime(src.start_sec)}</summary>
              <span>{src.text || src.id}</span>
            </details>)
          : part.text) : '답변이 비어 있습니다.')
          : pending ? '답변 생성 중…'
          : result?.status === 'error' ? (
            <div className="lc-error">
              {result.message}<button type="button" onClick={onRetry}>다시 시도</button>
            </div>
          ) : evaluation ? null : '—'}
      </div>
      {ready && (groups.cited.length ?
        <EvidenceMetadata title="답변이 인용한 근거" expanded={!evaluation} data={{ items: groups.cited, slides }}
          onSeek={seek} timeLabel={formatTime} />
        : <p className="lc-evidence">답변에서 자료와 대조되는 명시적 인용을 찾지 못했습니다.</p>)}
      {ready && groups.unresolved.length > 0 && <p className="lc-evidence">
        반환 자료와 연결되지 않은 인용: {groups.unresolved.join(', ')}</p>}
      {paired && (
        <div className="lc-evidence">
          <span>함께 인용한 발화·필기</span>
          {videoUrl ? <button type="button" className="lc-seek" title={paired.description}
            onClick={() => onSelect(level, paired.paired_utterance.start)}>
            슬라이드 {paired.slide_number} <span className="lc-time">{formatTime(paired.paired_utterance.start)}~{formatTime(Math.max(paired.paired_utterance.end, paired.snapshot_sec))}</span>
          </button> : <strong>슬라이드 {paired.slide_number} {formatTime(paired.paired_utterance.start)}</strong>}
        </div>
      )}
      {selection?.level === level && videoUrl && (
        <video key={selection.click} className="lc-evidence-video" controls playsInline preload="auto"
          aria-label={`${level} 근거 영상`} src={videoUrl}
          onLoadedMetadata={event => { event.currentTarget.currentTime = Number(selection.start) }} />
      )}
      {ready && <EvidenceMetadata title="검색 자료 · 명시적 인용 미확인" data={{ items: groups.other, slides }}
        onSeek={seek} timeLabel={formatTime} />}
    </section>
  )
}

export default function LectureComparePage() {
  const { id } = useParams()
  const [lecture, setLecture] = useState(null)
  const [loadError, setLoadError] = useState(false)
  const [question, setQuestion] = useState('')
  const [submitted, setSubmitted] = useState('')
  const [results, setResults] = useState({})
  const [selection, setSelection] = useState(null)

  useEffect(() => {
    let active = true
    getLectureDetail(id).then(data => { if (active) setLecture(data) })
      .catch(() => { if (active) setLoadError(true) })
    return () => { active = false }
  }, [id])

  async function loadAnswer(level, text) {
    try {
      const data = await askQa(level, text)
      setResults(prev => ({ ...prev, [level]: { status: 'ready', data } }))
    } catch (error) {
      setResults(prev => ({ ...prev, [level]: { status: 'error', message: error.message } }))
    }
  }

  const levels = lecture?.comparison_levels || []
  const busy = levels.some(level => results[level]?.status === 'pending')

  function submit(event) {
    event.preventDefault()
    const text = question.trim()
    if (!text || busy || levels.length < 2) return
    setSubmitted(text)
    setSelection(null)
    setResults(Object.fromEntries(levels.map(level => [level, { status: 'pending' }])))
    for (const level of levels) void loadAnswer(level, text)
  }

  function retry(level) {
    setResults(prev => ({ ...prev, [level]: { status: 'pending' } }))
    void loadAnswer(level, submitted)
  }

  return (
    <div className="lc-shell">
      <header className="lc-header">
        <div>
          <h1>L1~L4 답변 비교</h1>
          {lecture && <p>{lecture.title}</p>}
        </div>
        <Link to={`/lectures/${encodeURIComponent(id)}`}>강의로 돌아가기</Link>
      </header>
      {!lecture || levels.length < 2 ? (
        <p>{loadError || lecture ? '이 강의는 비교할 수 없습니다.' : '강의 불러오는 중…'}</p>
      ) : (
        <>
          <form className="lc-form" onSubmit={submit}>
            <input aria-label="비교 질문" placeholder="강의 내용에 대해 질문해보세요" value={question}
              onChange={event => setQuestion(event.target.value)} />
            <button type="submit" disabled={busy || !question.trim()}>질의</button>
          </form>
          {submitted && <p className="lc-question">{submitted}</p>}
          <div className="lc-grid">
            {levels.map(level => (
              <LevelResult key={level} level={level} result={results[level]} onRetry={() => retry(level)}
                videoUrl={lecture.video_url} selection={selection}
                onSelect={(value, start) => setSelection(prev => ({ level: value, start, click: (prev?.click || 0) + 1 }))} />
            ))}
          </div>
        </>
      )}
    </div>
  )
}
