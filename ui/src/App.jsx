import { useEffect, useRef, useState } from 'react'
import { AnimatePresence, motion } from 'framer-motion'

const API_BASE = import.meta.env.VITE_API_BASE || 'http://127.0.0.1:8000'
const GOOGLE_CLIENT_ID = import.meta.env.VITE_GOOGLE_CLIENT_ID
const TOKEN_KEY = 'vm_token'
const USER_KEY = 'vm_user'
const IS_DEMO = window.location.pathname.startsWith('/demo') || new URLSearchParams(window.location.search).get('demo') === '1'

const fadeUp = {
  hidden: { opacity: 0, y: 16 },
  show: { opacity: 1, y: 0, transition: { duration: 0.35 } },
}

function App() {
  const [token, setToken] = useState(() => localStorage.getItem(TOKEN_KEY) || '')
  const [user, setUser] = useState(() => {
    const raw = localStorage.getItem(USER_KEY)
    return raw ? JSON.parse(raw) : null
  })

  const [question, setQuestion] = useState('')
  const [answer, setAnswer] = useState('')
  const [citations, setCitations] = useState([])
  const [askLoading, setAskLoading] = useState(false)
  const [askError, setAskError] = useState('')

  const [recordings, setRecordings] = useState([])
  const [recLoading, setRecLoading] = useState(false)
  const [recError, setRecError] = useState('')

  const [file, setFile] = useState(null)
  const [language, setLanguage] = useState('')
  const [recordedAt, setRecordedAt] = useState('')
  const [enableDiarization, setEnableDiarization] = useState(false)
  const [uploadLoading, setUploadLoading] = useState(false)
  const [uploadError, setUploadError] = useState('')
  const [uploadResult, setUploadResult] = useState(null)

  const [dateFrom, setDateFrom] = useState('')
  const [dateTo, setDateTo] = useState('')

  const [deletingId, setDeletingId] = useState('')
  const [authError, setAuthError] = useState('')
  const [audioUrl, setAudioUrl] = useState('')
  const [audioTitle, setAudioTitle] = useState('')
  const [audioLabel, setAudioLabel] = useState('')
  const [audioError, setAudioError] = useState('')
  const [audioLoadingId, setAudioLoadingId] = useState('')
  const audioRef = useRef(null)
  const audioObjectUrlRef = useRef('')
  const googleBtnRef = useRef(null)

  function logout() {
    localStorage.removeItem(TOKEN_KEY)
    localStorage.removeItem(USER_KEY)
    setToken('')
    setUser(null)
    setRecordings([])
    setAnswer('')
    setCitations([])
    if (audioObjectUrlRef.current) URL.revokeObjectURL(audioObjectUrlRef.current)
    audioObjectUrlRef.current = ''
    setAudioUrl('')
    setAudioTitle('')
    setAudioLabel('')
  }

  async function apiFetch(path, options = {}) {
    const headers = { ...(options.headers || {}) }
    if (token) headers.Authorization = `Bearer ${token}`
    const res = await fetch(`${API_BASE}${path}`, { ...options, headers })
    if (res.status === 401) {
      logout()
      throw new Error('Session expired. Please sign in again.')
    }
    return res
  }

  async function loadRecordings() {
    if (!IS_DEMO && !token) return
    setRecLoading(true)
    setRecError('')
    try {
      const res = await apiFetch(IS_DEMO ? '/demo/recordings' : '/recordings')
      if (!res.ok) throw new Error(`Failed to load recordings (${res.status})`)
      const data = await res.json()
      setRecordings(data.recordings || [])
    } catch (err) {
      setRecError(err.message || 'Failed to load recordings')
    } finally {
      setRecLoading(false)
    }
  }

  useEffect(() => {
    if (IS_DEMO || token) loadRecordings()
  }, [token])

  // Setup Google button when logged out
  useEffect(() => {
    if (token) return
    if (!GOOGLE_CLIENT_ID) {
      setAuthError('Missing VITE_GOOGLE_CLIENT_ID in ui/.env')
      return
    }

    let cancelled = false
    function initGoogle() {
      if (cancelled) return
      if (!window.google?.accounts?.id || !googleBtnRef.current) {
        setTimeout(initGoogle, 200)
        return
      }
      window.google.accounts.id.initialize({
        client_id: GOOGLE_CLIENT_ID,
        callback: async (response) => {
          setAuthError('')
          try {
            const res = await fetch(`${API_BASE}/auth/google`, {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ credential: response.credential }),
            })
            const data = await res.json().catch(() => ({}))
            if (!res.ok) throw new Error(data?.detail || 'Google sign-in failed')
            localStorage.setItem(TOKEN_KEY, data.access_token)
            localStorage.setItem(USER_KEY, JSON.stringify(data.user))
            setToken(data.access_token)
            setUser(data.user)
          } catch (err) {
            setAuthError(err.message || 'Google sign-in failed')
          }
        },
      })
      googleBtnRef.current.innerHTML = ''
      window.google.accounts.id.renderButton(googleBtnRef.current, {
        theme: 'outline',
        size: 'large',
        shape: 'pill',
        text: 'signin_with',
        width: 320,
      })
    }
    initGoogle()
    return () => { cancelled = true }
  }, [token])

  async function handleAsk(e) {
    e.preventDefault()
    if (!question.trim()) return
    setAskLoading(true)
    setAskError('')
    setAnswer('')
    setCitations([])
    try {
      const payload = { question, top_k: 5 }
      if (dateFrom) payload.date_from = dateFrom
      if (dateTo) payload.date_to = dateTo
      const res = await apiFetch(IS_DEMO ? '/demo/ask' : '/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) throw new Error(data?.detail || `Request failed (${res.status})`)
      setAnswer(data.answer || '')
      setCitations(data.citations || [])
    } catch (err) {
      setAskError(err.message || 'Something went wrong')
    } finally {
      setAskLoading(false)
    }
  }

  async function handleUpload(e) {
    e.preventDefault()
    if (!file) {
      setUploadError('Pick an audio file first.')
      return
    }

    setUploadLoading(true)
    setUploadError('')
    setUploadResult(null)

    const form = new FormData()
    form.append('file', file)
    if (language) form.append('language', language)
    if (recordedAt) form.append('recorded_at', new Date(recordedAt).toISOString())
    form.append('enable_diarization', String(enableDiarization))

    try {
      const res = await apiFetch('/upload', { method: 'POST', body: form })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) throw new Error(data?.detail || `Upload failed (${res.status})`)

      if (data.status === 'queued' && data.job_id) {
        setUploadResult({ status: 'Queued... processing in background.' })
        const jobId = data.job_id
        for (let i = 0; i < 600; i++) {
          await new Promise((r) => setTimeout(r, 2000))
          const jr = await apiFetch(`/jobs/${encodeURIComponent(jobId)}`)
          const job = await jr.json().catch(() => ({}))
          if (!jr.ok) throw new Error(job?.detail || `Job check failed (${jr.status})`)
          if (job.status === 'running' || job.status === 'queued') {
            setUploadResult({ status: job.detail || `Processing (${job.stage || 'working'})...` })
            continue
          }
          if (job.status === 'done') {
            const r0 = job.result || {}
            setUploadResult({ recording_id: r0.recording_id || data.filename, num_chunks: r0.num_chunks ?? '?' , status: 'Done' })
            setFile(null)
            await loadRecordings()
            return
          }
          if (job.status === 'failed') throw new Error(job.error || 'Processing failed')
        }
        throw new Error('Processing is taking too long. Refresh recordings in a moment.')
      }

      setUploadResult({ recording_id: data.recording_id, num_chunks: data.num_chunks, status: 'Done' })
      setFile(null)
      await loadRecordings()
    } catch (err) {
      setUploadError(err.message || 'Upload failed')
    } finally {
      setUploadLoading(false)
    }
  }

  async function handleDelete(recordingId) {
    const ok = window.confirm(`Delete "${recordingId}" from your recordings?`)
    if (!ok) return
    setDeletingId(recordingId)
    setRecError('')
    try {
      const res = await apiFetch(`/recordings/${encodeURIComponent(recordingId)}`, { method: 'DELETE' })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) throw new Error(data?.detail || `Delete failed (${res.status})`)
      await loadRecordings()
    } catch (err) {
      setRecError(err.message || 'Delete failed')
    } finally {
      setDeletingId('')
    }
  }

  async function playCitation(citation) {
    setAudioError('')
    setAudioLoadingId(citation.chunk_id)
    try {
      // stop current audio before switching
      if (audioRef.current) {
        audioRef.current.pause()
      }
      const params = new URLSearchParams({
        start: String(citation.start ?? 0),
        end: String(citation.end ?? 0),
      })
      const audioBase = IS_DEMO ? '/demo/audio' : '/audio'
      const res = await apiFetch(`${audioBase}/${encodeURIComponent(citation.recording_id)}?${params.toString()}`)
      if (!res.ok) {
        const data = await res.json().catch(() => ({}))
        throw new Error(data?.detail || `Could not load audio (${res.status})`)
      }
      const blob = await res.blob()
      const url = URL.createObjectURL(blob)
      if (audioObjectUrlRef.current) URL.revokeObjectURL(audioObjectUrlRef.current)
      audioObjectUrlRef.current = url
      setAudioUrl(url)
      setAudioTitle(citation.recording_id)
      setAudioLabel(`${citation.start_label} - ${citation.end_label}`)

      // Clip is already trimmed on backend; just play it.
      setTimeout(() => {
        const el = audioRef.current
        if (!el) return
        el.load()
        el.play().catch(() => {})
      }, 50)
    } catch (err) {
      setAudioError(err.message || 'Could not play audio')
    } finally {
      setAudioLoadingId('')
    }
  }

  if (!IS_DEMO && (!token || !user)) {
    return (
      <div style={styles.page}>
        <div style={styles.loginCard}>
          <p style={styles.eyebrow}>VoiceMemory</p>
          <h1 style={styles.title}>Your voice notes, searchable.</h1>
          <p style={styles.subtitle}>Try the demo with sample recordings, or sign in to use your own private voice memory.</p>

          <div style={{ display: 'grid', gap: 12, marginTop: 18 }}>
            <a href="/?demo=1" style={styles.demoBtn}>Try demo (no sign-in)</a>
            <div style={styles.orRow}><span style={styles.orLine} /><span style={styles.orText}>or</span><span style={styles.orLine} /></div>
            <div style={styles.googleBtnWrap}>
              <div ref={googleBtnRef} />
            </div>
          </div>

          {authError && <p style={styles.error}>{authError}</p>}
        </div>
      </div>
    )
  }

  return (
    <div style={styles.page}>
      <motion.header
        initial={{ opacity: 0, y: -12 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.45 }}
        style={styles.header}
      >
        <div>
          <div style={styles.badge}>AI Voice Memory</div>
          <h1 style={styles.title}>VoiceMemory</h1>
          <p style={styles.subtitle}>
            Upload your recordings, then ask questions and get answers with the exact moments they came from.
          </p>
        </div>
        <div style={styles.headerRight}>
          {IS_DEMO ? (
            <>
              <div style={styles.userCard}>
                <div style={{ minWidth: 0 }}>
                  <div style={styles.userName}>Demo mode</div>
                  <div style={styles.userEmail}>Sample recordings (read-only)</div>
                </div>
              </div>
              <a href="/" style={{ ...styles.secondaryBtn, textDecoration: 'none', display: 'inline-block' }}>Sign in</a>
            </>
          ) : (
            <>
              <div style={styles.userCard}>
                {user?.picture && <img src={user.picture} alt="" style={styles.avatar} />}
                <div style={{ minWidth: 0 }}>
                  <div style={styles.userName}>{user?.name || 'User'}</div>
                  <div style={styles.userEmail}>{user?.email || ''}</div>
                </div>
              </div>
              <button onClick={logout} style={styles.secondaryBtn}>Sign out</button>
            </>
          )}
        </div>
      </motion.header>

      <div style={styles.grid}>
        <motion.section variants={fadeUp} initial="hidden" animate="show" style={styles.card}>
          <div style={styles.cardHeader}>
            <div>
              <h2 style={styles.cardTitle}>{IS_DEMO ? 'Sample recordings' : 'Recordings'}</h2>
              <p style={styles.cardSub}>{IS_DEMO ? 'Read-only demo recordings you can ask questions about.' : 'Upload audio and manage your indexed sources.'}</p>
            </div>
            <button onClick={loadRecordings} disabled={recLoading} style={styles.secondaryBtn}>
              {recLoading ? 'Refreshing...' : 'Refresh'}
            </button>
          </div>

          <form onSubmit={handleUpload} style={styles.uploadBox}>
            <label style={styles.label}>Audio file</label>
            <input
              type="file"
              accept="audio/*,.mp4,.wav,.mp3,.m4a"
              onChange={(e) => setFile(e.target.files?.[0] || null)}
              style={styles.fileInput}
            />
            <label style={styles.label}>Language (optional)</label>
            <input
              value={language}
              onChange={(e) => setLanguage(e.target.value)}
              placeholder="hi, en (leave empty for auto)"
              style={styles.input}
            />

            <label style={styles.label}>When was this recorded? (optional)</label>
            <input
              type="datetime-local"
              value={recordedAt}
              onChange={(e) => setRecordedAt(e.target.value)}
              style={styles.input}
            />

            <label style={styles.checkRow}>
              <input
                type="checkbox"
                checked={enableDiarization}
                onChange={(e) => setEnableDiarization(e.target.checked)}
              />
              <span>
                <div style={styles.checkLabel}>Identify different speakers</div>
                <div style={styles.checkHint}>Helpful when more than one person is talking. Processing may take longer.</div>
              </span>
            </label>
            <motion.button
              whileHover={{ scale: 1.01 }}
              whileTap={{ scale: 0.99 }}
              type="submit"
              disabled={uploadLoading}
              style={{ ...styles.primaryBtn, opacity: uploadLoading ? 0.7 : 1 }}
            >
              {uploadLoading ? 'Uploading & indexing...' : 'Upload & Index'}
            </motion.button>
          </form>

          <AnimatePresence>
            {uploadError && <motion.p initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} style={styles.error}>{uploadError}</motion.p>}
            {uploadResult && (
              <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} style={styles.successBox}>
                {uploadResult.status && uploadResult.status !== 'Done' ? (
                  <><strong>Status:</strong> {uploadResult.status}</>
                ) : (
                  <><strong>Indexed:</strong> {uploadResult.recording_id} <span style={{ color: '#b8c2e0' }}>({uploadResult.num_chunks} chunks)</span></>
                )}
              </motion.div>
            )}
          </AnimatePresence>

          <div style={{ marginTop: 20 }}>
            <div style={styles.listHeader}>
              <h3 style={styles.sectionTitle}>Your recordings</h3>
              <span style={styles.countPill}>{recordings.length}</span>
            </div>
            {recError && <p style={styles.error}>{recError}</p>}
            <div style={styles.recordingList}>
              <AnimatePresence>
                {recordings.length === 0 && !recLoading ? (
                  <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} style={styles.emptyState}>
                    No recordings indexed yet. Upload one to get started.
                  </motion.div>
                ) : (
                  recordings.map((r, i) => (
                    <motion.div
                      key={r.recording_id}
                      initial={{ opacity: 0, y: 10 }}
                      animate={{ opacity: 1, y: 0 }}
                      transition={{ delay: i * 0.03 }}
                      style={styles.recordingItem}
                    >
                      <div style={styles.recordingDot} />
                      <div style={{ minWidth: 0, flex: 1 }}>
                        <div style={styles.recordingTitle}>{r.title || r.recording_id}</div>
                        <div style={styles.recordingMeta}>
                          {r.recorded_at ? `Recorded: ${r.recorded_at}` : r.recorded_ts ? `Recorded ts: ${r.recorded_ts}` : r.recording_id}
                        </div>
                      </div>
                      <button
                        onClick={() => handleDelete(r.recording_id)}
                        disabled={deletingId === r.recording_id}
                        style={styles.deleteBtn}
                        title="Delete recording"
                      >
                        {deletingId === r.recording_id ? 'Deleting...' : 'Delete'}
                      </button>
                    </motion.div>
                  ))
                )}
              </AnimatePresence>
            </div>
          </div>
        </motion.section>

        <motion.section variants={fadeUp} initial="hidden" animate="show" style={styles.card}>
          <div style={styles.cardHeader}>
            <div>
              <h2 style={styles.cardTitle}>Ask your recordings</h2>
              <p style={styles.cardSub}>Get grounded answers with source timestamps.</p>
            </div>
          </div>

          <form onSubmit={handleAsk} style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <div style={styles.askRow}>
              <input
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="e.g. What did we decide about the deadline?"
                style={{ ...styles.input, margin: 0 }}
              />
              <motion.button
                whileHover={{ scale: 1.01 }}
                whileTap={{ scale: 0.99 }}
                type="submit"
                disabled={askLoading}
                style={{ ...styles.primaryBtn, minWidth: 120, opacity: askLoading ? 0.7 : 1 }}
              >
                {askLoading ? 'Thinking...' : 'Ask'}
              </motion.button>
            </div>
            <div style={styles.filterRow}>
              <div style={{ flex: 1 }}>
                <label style={styles.label}>From</label>
                <input type="datetime-local" value={dateFrom} onChange={(e) => setDateFrom(e.target.value)} style={styles.input} />
              </div>
              <div style={{ flex: 1 }}>
                <label style={styles.label}>To</label>
                <input type="datetime-local" value={dateTo} onChange={(e) => setDateTo(e.target.value)} style={styles.input} />
              </div>
            </div>
            <div style={styles.checkHint}>Choose a time range to search only recordings from that period.</div>
          </form>

          {askError && <p style={styles.error}>{askError}</p>}

          <AnimatePresence>
            {answer && (
              <motion.div key="answer" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} style={styles.answerBox}>
                <div style={styles.answerLabel}>Answer</div>
                <p style={styles.answerText}>{answer}</p>
              </motion.div>
            )}
          </AnimatePresence>

          {audioUrl && (
            <div style={styles.playerBox}>
              <div style={styles.answerLabel}>Audio player</div>
              <div style={styles.citationTitle}>{audioTitle}</div>
              <div style={{ ...styles.recordingMeta, marginBottom: 10 }}>Playing from {audioLabel}</div>
              <audio ref={audioRef} src={audioUrl} controls style={{ width: '100%' }} />
            </div>
          )}
          {audioError && <p style={styles.error}>{audioError}</p>}

          <div style={{ marginTop: 20 }}>
            <div style={styles.listHeader}>
              <h3 style={styles.sectionTitle}>Citations</h3>
              <span style={styles.countPill}>{citations.length}</span>
            </div>
            <div style={styles.citationList}>
              <AnimatePresence>
                {citations.length === 0 ? (
                  <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} style={styles.emptyState}>
                    Citations will appear here after you ask a question.
                  </motion.div>
                ) : (
                  citations.map((c, i) => (
                    <motion.div
                      key={`${c.chunk_id}-${c.source}`}
                      initial={{ opacity: 0, y: 10 }}
                      animate={{ opacity: 1, y: 0 }}
                      transition={{ delay: i * 0.04 }}
                      style={styles.citationCard}
                    >
                      <div style={styles.citationTop}>
                        <span style={styles.sourceBadge}>Source {c.source}</span>
                        <span style={styles.timeBadge}>{c.start_label} - {c.end_label}</span>
                      </div>
                      <div style={styles.citationTitle}>{c.recording_id}</div>
                      <div style={styles.recordingMeta}>
                        {c.speakers ? `Speakers: ${c.speakers} • ` : ''}Chunk: {c.chunk_id}
                      </div>
                      <button onClick={() => playCitation(c)} style={styles.playBtn} disabled={audioLoadingId === c.chunk_id}>
                        {audioLoadingId === c.chunk_id ? 'Loading...' : 'Play from this moment'}
                      </button>
                    </motion.div>
                  ))
                )}
              </AnimatePresence>
            </div>
          </div>
        </motion.section>
      </div>
    </div>
  )
}

const styles = {
  page: { maxWidth: 1280, margin: '0 auto', padding: '32px 20px 48px' },
  header: { display: 'flex', justifyContent: 'space-between', gap: 24, alignItems: 'flex-start', marginBottom: 28, flexWrap: 'wrap' },
  headerRight: { display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap' },
  badge: { display: 'inline-block', padding: '6px 10px', borderRadius: 999, background: 'rgba(124,140,255,0.15)', color: '#c7d0ff', fontSize: 12, fontWeight: 600, letterSpacing: 0.3, marginBottom: 12, border: '1px solid rgba(124,140,255,0.25)' },
  title: { margin: 0, fontSize: 42, lineHeight: 1.1, letterSpacing: -0.5 },
  subtitle: { margin: '10px 0 0', color: '#aab3d1', maxWidth: 700, fontSize: 16 },
  userCard: { display: 'flex', alignItems: 'center', gap: 10, padding: '10px 12px', background: 'rgba(255,255,255,0.05)', border: '1px solid rgba(255,255,255,0.1)', borderRadius: 14 },
  avatar: { width: 36, height: 36, borderRadius: 999, border: '1px solid rgba(255,255,255,0.2)' },
  userName: { fontSize: 14, fontWeight: 600 },
  userEmail: { fontSize: 12, color: '#aab3d1' },
  grid: { display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(420px, 1fr))', gap: 20 },
  card: { background: 'rgba(255,255,255,0.05)', border: '1px solid rgba(255,255,255,0.1)', borderRadius: 20, padding: 22, boxShadow: '0 10px 30px rgba(0,0,0,0.25)', backdropFilter: 'blur(10px)' },
  cardHeader: { display: 'flex', justifyContent: 'space-between', gap: 16, alignItems: 'flex-start', marginBottom: 18 },
  cardTitle: { margin: 0, fontSize: 22 },
  cardSub: { margin: '6px 0 0', color: '#aab3d1', fontSize: 14 },
  uploadBox: { display: 'flex', flexDirection: 'column', gap: 10, padding: 16, borderRadius: 14, background: 'rgba(0,0,0,0.18)', border: '1px solid rgba(255,255,255,0.06)' },
  label: { fontSize: 13, color: '#c8d1ea', fontWeight: 500 },
  input: { width: '100%', padding: '12px 14px', borderRadius: 10, border: '1px solid rgba(255,255,255,0.12)', background: 'rgba(255,255,255,0.04)', color: '#eef2ff', outline: 'none' },
  fileInput: { color: '#c8d1ea', fontSize: 14 },
  checkRow: { display: 'flex', gap: 10, alignItems: 'flex-start', padding: '10px 0', color: '#d7def2', fontSize: 14 },
  checkLabel: { fontWeight: 600, color: '#eef2ff' },
  checkHint: { fontSize: 12, color: '#aab3d1', marginTop: 2 },
  primaryBtn: { padding: '12px 16px', borderRadius: 10, border: 'none', background: 'linear-gradient(135deg, #7c8cff, #6a78e8)', color: 'white', fontWeight: 600, cursor: 'pointer' },
  demoBtn: { display: 'block', textAlign: 'center', padding: '12px 14px', borderRadius: 10, border: '1px solid rgba(124,140,255,0.35)', background: 'rgba(124,140,255,0.14)', color: '#e8ebff', textDecoration: 'none', fontWeight: 700 },
  orRow: { display: 'flex', alignItems: 'center', gap: 10, margin: '4px 0' },
  orLine: { flex: 1, height: 1, background: 'rgba(255,255,255,0.10)' },
  orText: { color: '#8e97aa', fontSize: 12, textTransform: 'uppercase', letterSpacing: 1 },
  secondaryBtn: { padding: '10px 14px', borderRadius: 10, border: '1px solid rgba(255,255,255,0.14)', background: 'rgba(255,255,255,0.04)', color: '#eef2ff', cursor: 'pointer' },
  deleteBtn: { padding: '8px 10px', borderRadius: 8, border: '1px solid rgba(255,123,123,0.35)', background: 'rgba(255,123,123,0.08)', color: '#ffb0b0', cursor: 'pointer', fontSize: 12, fontWeight: 600 },
  playBtn: { marginTop: 10, padding: '8px 10px', borderRadius: 8, border: '1px solid rgba(124,140,255,0.35)', background: 'rgba(124,140,255,0.12)', color: '#dbe2ff', cursor: 'pointer', fontSize: 12, fontWeight: 600 },
  playerBox: { marginTop: 18, padding: 16, borderRadius: 14, background: 'rgba(255,255,255,0.04)', border: '1px solid rgba(255,255,255,0.08)' },
  error: { color: '#ff9b9b', marginTop: 12, marginBottom: 0 },
  successBox: { marginTop: 12, padding: '10px 12px', borderRadius: 10, background: 'rgba(126,224,163,0.1)', border: '1px solid rgba(126,224,163,0.2)', color: '#9fe7ba' },
  listHeader: { display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10, marginTop: 8 },
  sectionTitle: { margin: 0, fontSize: 16 },
  countPill: { fontSize: 12, color: '#c8d1ea', background: 'rgba(255,255,255,0.06)', padding: '4px 8px', borderRadius: 999, border: '1px solid rgba(255,255,255,0.08)' },
  recordingList: { display: 'flex', flexDirection: 'column', gap: 10 },
  recordingItem: { display: 'flex', gap: 12, alignItems: 'center', padding: '12px 12px', borderRadius: 12, background: 'rgba(255,255,255,0.03)', border: '1px solid rgba(255,255,255,0.06)' },
  recordingDot: { width: 10, height: 10, borderRadius: 999, background: '#8be9c7', marginTop: 0, boxShadow: '0 0 0 4px rgba(139,233,199,0.08)' },
  recordingTitle: { fontWeight: 600, wordBreak: 'break-word' },
  recordingMeta: { color: '#9aa5c7', fontSize: 12, marginTop: 4, wordBreak: 'break-word' },
  askRow: { display: 'flex', gap: 10, alignItems: 'center' },
  filterRow: { display: 'flex', gap: 10, alignItems: 'flex-end', flexWrap: 'wrap' },
  answerBox: { marginTop: 18, padding: 18, borderRadius: 14, background: 'linear-gradient(180deg, rgba(124,140,255,0.12), rgba(255,255,255,0.03))', border: '1px solid rgba(124,140,255,0.2)' },
  answerLabel: { fontSize: 12, color: '#c7d0ff', textTransform: 'uppercase', letterSpacing: 0.8, fontWeight: 700, marginBottom: 8 },
  answerText: { margin: 0, whiteSpace: 'pre-wrap', lineHeight: 1.7, color: '#eef2ff' },
  citationList: { display: 'flex', flexDirection: 'column', gap: 10 },
  citationCard: { padding: 14, borderRadius: 12, background: 'rgba(255,255,255,0.03)', border: '1px solid rgba(255,255,255,0.07)' },
  citationTop: { display: 'flex', justifyContent: 'space-between', gap: 10, alignItems: 'center', marginBottom: 8, flexWrap: 'wrap' },
  sourceBadge: { fontSize: 12, fontWeight: 700, color: '#dbe2ff', background: 'rgba(124,140,255,0.18)', padding: '4px 8px', borderRadius: 999 },
  timeBadge: { fontSize: 12, color: '#b8c2e0', fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace' },
  citationTitle: { fontWeight: 600, marginBottom: 2 },
  emptyState: { padding: 16, borderRadius: 12, border: '1px dashed rgba(255,255,255,0.14)', color: '#aab3d1', background: 'rgba(255,255,255,0.02)' },
  loginCard: { maxWidth: 520, margin: '10vh auto 0', padding: 28, background: 'rgba(255,255,255,0.05)', border: '1px solid rgba(255,255,255,0.1)', borderRadius: 20, boxShadow: '0 10px 30px rgba(0,0,0,0.25)', backdropFilter: 'blur(10px)' },
}

export default App
