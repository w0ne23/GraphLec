import { useEffect, useRef, useState } from 'react'
import { CheckCircle2, ChevronLeft, ChevronRight, Circle, FileVideo2, LoaderCircle, Network, RefreshCw, Send, Upload, X } from 'lucide-react'
import { LevelResult } from './LectureComparePage'
import '../styles/evaluation.css'

const levels = ['L1', 'L2', 'L3', 'L4']
const api = '/api/evaluation'
const building = job => ['queued', 'running', 'checking'].includes(job?.status)

async function request(path = '', body, stream = false) {
  const file = body instanceof File
  const response = await fetch(api + path, body === undefined ? { cache: 'no-store' } : {
    method: 'POST',
    headers: { 'Content-Type': file ? 'video/mp4' : 'application/json', 'X-GraphLec-Evaluation': '1' },
    body: file ? body : JSON.stringify(body),
  })
  if (!response.ok) {
    const error = await response.json().catch(() => null)
    throw new Error(typeof error?.detail === 'string' ? error.detail : '처리하지 못했습니다. 다시 시도해 주세요.')
  }
  return stream ? response.body : response.json()
}

async function readBatch(body, receive) {
  const reader = body.pipeThrough(new TextDecoderStream()).getReader()
  let pending = ''
  try {
    while (true) {
      const { value, done } = await reader.read()
      if (done) break
      const lines = (pending + value).split('\n')
      pending = lines.pop()
      for (const line of lines) if (line.trim()) receive(JSON.parse(line))
    }
    if (pending.trim()) receive(JSON.parse(pending))
  } finally {
    reader.releaseLock()
  }
}

const completed = row => levels.filter(level => row.results[level].status !== 'pending').length

function Comparison({ job, history, setHistory }) {
  const video = useRef(null)
  const [draft, setDraft] = useState('')
  const [multi, setMulti] = useState(false)
  const [active, setActive] = useState(0)
  const questions = multi ? draft.split(/\r?\n/).map(s => s.trim()).filter(Boolean) : [draft.trim()].filter(Boolean)
  const invalid = questions.length > 100 || questions.some(text => text.length > 2000)
  const selected = history[active]
  const results = selected?.results || {}
  const ready = job?.status === 'ready'
  const videoUrl = job ? api + '/' + job.id + '/video' : ''

  function update(fn) {
    setHistory(prev => ({ ...prev, [job.id]: fn(prev[job.id] || []) }))
  }

  function setResult(index, level, result) {
    update(rows => {
      const row = rows[index]
      const next = rows.slice()
      next[index] = { ...row, results: { ...row.results, [level]: result } }
      return next
    })
  }

  function finish(index, level, data, error) {
    const message = error || (!data?.answer?.trim() && '답변이 비어 있습니다.')
    setResult(index, level, message ? { status: 'error', message } : { status: 'ready', data })
  }

  async function retry(level) {
    setResult(active, level, { status: 'pending' })
    try {
      const data = await request('/' + job.id + '/ask/' + level, { question: selected.text })
      finish(active, level, data)
    } catch (error) {
      finish(active, level, null, error.message)
    }
  }

  async function submit(event) {
    event.preventDefault()
    if (!ready || invalid || !questions.length) return
    const start = history.length
    const rows = questions.map(text => ({
      text, results: Object.fromEntries(levels.map(l => [l, { status: 'pending' }])),
    }))
    update(prev => [...prev, ...rows])
    setActive(start)
    setDraft('')
    const missing = rows.map(() => new Set(levels))
    let error = '응답이 도착하기 전에 연결이 끊겼습니다.'
    try {
      const stream = await request('/' + job.id + '/batch', {
        questions: questions.map(question => ({ question })),
      }, true)
      await readBatch(stream, item => {
        if (!missing[item.index]?.delete(item.level)) return
        finish(start + item.index, item.level, item.data, item.error)
      })
    } catch (err) {
      error = err.message
    } finally {
      missing.forEach((remaining, i) => remaining.forEach(l => finish(start + i, l, null, error)))
    }
  }

  function seek(_, seconds) {
    if (!video.current || !Number.isFinite(seconds)) return
    video.current.currentTime = seconds
    if (window.innerWidth <= 900) video.current.scrollIntoView({ block: 'center' })
  }

  return <div className="ev-columns">
    <aside>
      {job ? <video ref={video} aria-label="강의 영상" src={videoUrl} controls playsInline preload="metadata" />
        : <label className="ev-blank" htmlFor="ev-file"><FileVideo2 size={38} />MP4 강의 선택</label>}
      <h2>{job?.title || '등록된 강의 없음'}</h2>
      {job && <div className="ev-progress">
        <div className="ev-row"><strong>그래프 구축</strong><span>{Object.keys(job.levels).length} / 4</span></div>
        {levels.map(level => {
          const item = job.levels[level]
          const active = building(job) && job.stage.startsWith(level)
          return <div className="ev-row" key={level}>
            {active ? <LoaderCircle className="ev-spin" size={16} /> : item ? <CheckCircle2 size={16} /> : <Circle size={16} />}
            <b>{level}</b>
            <span>{active ? job.status === 'checking' ? '확인 중' : '구축 중' :
              item ? '개념 ' + item.concepts + '개 · 원문 조각 ' + item.text_units + '개' : '대기'}</span>
          </div>
        })}
      </div>}
    </aside>
    <section className="ev-answers">
      <div className="ev-row ev-mode">
        <label><input type="checkbox" checked={multi} onChange={e => setMulti(e.target.checked)} /> 여러 질문 · 한 줄에 한 문항</label>
        {history.length > 0 && <span aria-live="polite">처리 {history.reduce((n, row) => n + completed(row), 0)} / {history.length * 4}건</span>}
      </div>
      <form onSubmit={submit}>
        <textarea aria-label="비교 질문" rows={multi ? 5 : 2} value={draft}
          onChange={event => setDraft(event.target.value)} placeholder="강의 내용에 대해 질문하세요" />
        <button className="ev-primary" disabled={!ready || invalid || !questions.length}>
          <Send size={17} /> {multi ? questions.length + '문항 보내기' : '질문 보내기'}
        </button>
      </form>
      {invalid && <p role="alert">한 번에 최대 100문항, 문항당 2,000자까지 가능합니다.</p>}
      {history.length > 1 && <div className="ev-row ev-nav">
        <button aria-label="이전 질문" disabled={!active} onClick={() => setActive(active - 1)}><ChevronLeft size={18} /></button>
        <select aria-label="질문 선택" value={active} onChange={e => setActive(Number(e.target.value))}>
          {history.map((row, i) => <option key={i} value={i}>
            {i + 1}. [{completed(row)}/4{levels.some(l => row.results[l].status === 'error') ? ' · 오류' : ''}] {row.text}
          </option>)}
        </select>
        <button aria-label="다음 질문" disabled={active >= history.length - 1} onClick={() => setActive(active + 1)}><ChevronRight size={18} /></button>
      </div>}
      {selected && <p className="ev-submitted">{selected.text}</p>}
      <div className="lc-grid">
        {levels.map(level => <LevelResult key={active + level} evaluation level={level} result={results[level]}
          videoUrl={videoUrl} onSelect={seek} onRetry={() => retry(level)}
          status={<span className="ev-result-state">{
            results[level]?.status === 'ready' ? '응답 완료' : results[level]?.status === 'error' ? '오류' :
            results[level]?.status === 'pending' ? '답변 생성 중' : ready ? '질문 대기' : job?.levels[level] ? '구축 완료' : '준비 전'
          }</span>} />)}
      </div>
    </section>
  </div>
}

export default function EvaluationPage() {
  const [jobs, setJobs] = useState([])
  const [historyByJob, setHistoryByJob] = useState({})
  const [selected, setSelected] = useState(() => location.hash.slice(1))
  const [file, setFile] = useState(null)
  const [working, setWorking] = useState(false)
  const [error, setError] = useState('')
  const [offline, setOffline] = useState(false)
  const job = jobs.find(j => j.id === selected) || jobs[0]
  const picker = useRef(null)
  const modal = useRef(null)

  useEffect(() => {
    let stopped = false, timer
    async function refresh() {
      let wait = 3000
      try {
        const data = await request()
        if (stopped) return
        setOffline(false)
        setJobs(data)
        if (!data.some(building)) wait = 15000
      } catch {
        if (!stopped) setOffline(true)
      }
      if (!stopped) timer = setTimeout(refresh, wait)
    }
    if (!working) refresh()
    return () => { stopped = true; clearTimeout(timer) }
  }, [working])

  function select(id) {
    setSelected(id)
    history.replaceState(null, '', '#' + id)
    setError('')
  }

  async function start(retry) {
    setWorking(true)
    setError('')
    try {
      const next = retry ? await request('/' + job.id + '/retry', {}) :
        await request('?title=' + encodeURIComponent(file.name.replace(/\.mp4$/i, '')), file)
      setJobs(prev => [next, ...prev.filter(row => row.id !== next.id)])
      select(next.id)
      modal.current.close()
    } catch (err) {
      setError(err.message)
    } finally {
      setWorking(false)
    }
  }

  return <main className="ev">
    <header><div className="ev-wrap ev-bar">
      <Network size={22} /><strong>GraphLec</strong><span>성능평가</span>
      <button className="ev-primary" onClick={() => picker.current.click()} disabled={working}>
        <Upload size={17} /> 강의 업로드
      </button>
      <input type="file" hidden id="ev-file" ref={picker} accept="video/mp4,.mp4"
        onChange={e => {
          const chosen = e.target.files[0]
          if (!chosen) return
          e.target.value = ''
          setError('')
          setFile(chosen)
          modal.current.showModal()
        }} />
    </div></header>
    <div className="ev-wrap">
      <div className="ev-toolbar">
        <h1>L1~L4 답변 비교</h1>
        {job && <select value={job.id} aria-label="강의 선택" onChange={e => select(e.target.value)}>
          {jobs.map(j => <option key={j.id} value={j.id}>{j.title} · {j.status === 'error' ? '실패' : j.stage}</option>)}
        </select>}
      </div>
      {offline && <p role="alert">서버에 연결할 수 없습니다. 연결을 다시 시도하고 있습니다.</p>}
      {error && !file && <p role="alert">{error}</p>}
      {job && job.status !== 'ready' && <div role="status" className="ev-state">
        {job.status === 'error' ? <>{job.stage} 단계에서 중단됐습니다.
          <button onClick={() => start(true)} disabled={working}><RefreshCw size={15} /> 다시 시도</button></>
          : <><LoaderCircle size={18} className="ev-spin" />{job.stage}</>}
      </div>}
      <Comparison key={job?.id || 'empty'} job={job}
        history={historyByJob[job?.id] || []} setHistory={setHistoryByJob} />
    </div>
    <dialog ref={modal} onClose={() => { setFile(null); setError('') }} onCancel={e => { if (working) e.preventDefault() }}>
      <div className="ev-row"><h2>강의 분석</h2><button aria-label="닫기" disabled={working} onClick={() => modal.current.close()}><X size={18} /></button></div>
      <p>{file?.name}</p>
      <p>전사와 L1~L4 그래프 생성에 Groq와 OpenAI API를 사용하며 비용이 발생합니다.</p>
      {error && <p role="alert">{error}</p>}
      <button disabled={working || !file} className="ev-primary" onClick={() => start(false)}>
        {working ? '업로드 중' : '업로드 및 분석 시작'}
      </button>
    </dialog>
  </main>
}
