import { useEffect, useRef, useState } from 'react'
import { CheckCircle2, Circle, FileVideo2, LoaderCircle, Network, RefreshCw, Send, Upload, X } from 'lucide-react'
import { LevelResult } from './LectureComparePage'
import '../styles/evaluation.css'

const levels = ['L1', 'L2', 'L3', 'L4']
const api = '/api/evaluation'
const building = job => ['queued', 'running', 'checking'].includes(job?.status)

async function request(path = '', body) {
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
  return response.json()
}

function Comparison({ job }) {
  const video = useRef(null)
  const [draft, setDraft] = useState('')
  const [question, setQuestion] = useState('')
  const [results, setResults] = useState({})
  const ready = job?.status === 'ready'
  const busy = Object.values(results).some(r => r.status === 'pending')
  const videoUrl = job ? api + '/' + job.id + '/video' : ''

  async function answer(level, text) {
    setResults(prev => ({ ...prev, [level]: { status: 'pending' } }))
    try {
      const data = await request('/' + job.id + '/ask/' + level, { question: text })
      setResults(prev => ({ ...prev, [level]: { status: 'ready', data } }))
    } catch (error) {
      setResults(prev => ({ ...prev, [level]: { status: 'error', message: error.message } }))
    }
  }

  function submit(event) {
    event.preventDefault()
    if (!ready || busy || !draft.trim()) return
    const text = draft.trim()
    setQuestion(text)
    levels.forEach(level => answer(level, text))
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
      <form onSubmit={submit}>
        <textarea aria-label="비교 질문" rows={2} maxLength={2000} value={draft}
          onChange={event => setDraft(event.target.value)} placeholder="강의 내용에 대해 질문하세요" />
        <button className="ev-primary" disabled={!ready || busy || !draft.trim()}>
          {busy ? <LoaderCircle className="ev-spin" size={17} /> : <Send size={17} />} {busy ? '질의 중' : '질문 보내기'}
        </button>
      </form>
      {question && <p className="ev-submitted">{question}</p>}
      <div className="lc-grid">
        {levels.map(level => <LevelResult key={level} evaluation level={level} result={results[level]}
          videoUrl={videoUrl} onSelect={seek} onRetry={() => answer(level, question)}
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
      <Comparison key={job?.id || 'empty'} job={job} />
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
