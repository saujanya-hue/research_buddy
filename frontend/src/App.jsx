import { useState } from 'react'
import './App.css'

function App() {
  const [topic, setTopic] = useState('')
  const [loading, setLoading] = useState(false)
  const [results, setResults] = useState(null)
  const [error, setError] = useState(null)

  const handleSearch = async () => {
    if (!topic.trim()) return

    setLoading(true)
    setError(null)
    setResults(null)

    try {
      const response = await fetch(
        `http://127.0.0.1:8000/analyze?topic=${encodeURIComponent(topic)}`
      )

      if (!response.ok) {
        throw new Error(`Server returned status ${response.status}`)
      }

      const data = await response.json()
      setResults(data)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="app">
      <h1>Research Buddy</h1>

      <div className="search-bar">
        <input
          type="text"
          value={topic}
          onChange={(e) => setTopic(e.target.value)}
          placeholder="Enter a research topic..."
          onKeyDown={(e) => e.key === 'Enter' && handleSearch()}
        />
        <button onClick={handleSearch} disabled={loading}>
          {loading ? 'Analyzing...' : 'Search'}
        </button>
      </div>

      {loading && (
        <p className="loading-note">
          This can take 1-2 minutes — we're searching multiple sources and running AI analysis on each paper.
        </p>
      )}

      {error && <p className="error">Error: {error}</p>}

      {results && (
        <div className="results">
          <section>
            <h2>Analyzed Papers ({results.analyzed_papers.length})</h2>
            {results.analyzed_papers.map((paper, i) => (
              <div key={i} className="paper-card">
                <h3>{paper.title} ({paper.published})</h3>
                <p><strong>Objective:</strong> {paper.objective}</p>
                <p><strong>Methodology:</strong> {paper.methodology}</p>
                <p><strong>Dataset:</strong> {paper.dataset}</p>
                <p><strong>Results:</strong> {paper.results}</p>
                <p><strong>Limitations:</strong> {paper.limitations}</p>
                <p><strong>Future Work:</strong> {paper.future_work}</p>
              </div>
            ))}
          </section>

          <section>
            <h2>Comparison & Trends</h2>
            <pre>{results.comparison}</pre>
          </section>

          <section>
            <h2>Research Gaps</h2>
            <pre>{results.gaps}</pre>
          </section>

          <section>
            <h2>Research Ideas</h2>
            <pre>{results.ideas}</pre>
          </section>

          <section>
            <h2>Research Plan</h2>
            <pre>{results.plan}</pre>
          </section>
        </div>
      )}
    </div>
  )
}

export default App