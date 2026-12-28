import { useCallback, useEffect, useState } from 'react';
import {
  documentAPI,
  listDistinctProjectNames,
  risksAPI,
  type DocumentMetadataRecord,
  type RiskCandidate,
} from '../services/api';
import { useAppContext } from '../context/AppContext';
import './Phase4Pages.css';

export function RiskReview() {
  const { documentsVersion } = useAppContext();
  const [projectName, setProjectName] = useState('');
  const [projectOptions, setProjectOptions] = useState<string[]>([]);
  const [docs, setDocs] = useState<DocumentMetadataRecord[]>([]);
  const [documentId, setDocumentId] = useState('');
  const [statusFilter, setStatusFilter] = useState('pending');
  const [rows, setRows] = useState<RiskCandidate[]>([]);
  const [loading, setLoading] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [info, setInfo] = useState<string | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);

  const loadProjects = useCallback(() => {
    void listDistinctProjectNames().then(({ names }) => setProjectOptions(names));
  }, []);

  const loadCandidates = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await risksAPI.listCandidates(
        projectName.trim() || undefined,
        statusFilter || undefined
      );
      setRows(data);
    } catch (e: unknown) {
      const msg =
        e && typeof e === 'object' && 'response' in e
          ? String((e as { response?: { data?: { detail?: unknown } } }).response?.data?.detail)
          : 'Failed to load candidates';
      setError(msg);
      setRows([]);
    } finally {
      setLoading(false);
    }
  }, [projectName, statusFilter]);

  const loadDocs = useCallback(async () => {
    if (!projectName.trim()) {
      setDocs([]);
      return;
    }
    try {
      const all = await documentAPI.list(projectName.trim());
      setDocs(all.filter((d) => d.document_type === 'status report'));
    } catch {
      setDocs([]);
    }
  }, [projectName]);

  useEffect(() => {
    loadProjects();
  }, [loadProjects, documentsVersion]);

  useEffect(() => {
    void loadCandidates();
  }, [loadCandidates]);

  useEffect(() => {
    void loadDocs();
  }, [loadDocs]);

  const onAnalyze = async () => {
    setError(null);
    setInfo(null);
    if (!projectName.trim() || !documentId.trim()) {
      setError('Select a project and a status-report document.');
      return;
    }
    setAnalyzing(true);
    try {
      const res = await risksAPI.analyze(projectName.trim(), documentId.trim());
      setInfo(res.message || `Staged ${res.staged}; suppressed ${res.suppressed_duplicates}`);
      setStatusFilter('pending');
      await loadCandidates();
    } catch (e: unknown) {
      const msg =
        e && typeof e === 'object' && 'response' in e
          ? String((e as { response?: { data?: { detail?: unknown } } }).response?.data?.detail)
          : 'Analyze failed';
      setError(msg);
    } finally {
      setAnalyzing(false);
    }
  };

  const onApprove = async (c: RiskCandidate) => {
    setBusyId(c.candidate_id);
    setError(null);
    try {
      await risksAPI.approve(c.candidate_id);
      await loadCandidates();
    } catch (e: unknown) {
      const msg =
        e && typeof e === 'object' && 'response' in e
          ? String((e as { response?: { data?: { detail?: unknown } } }).response?.data?.detail)
          : 'Approve failed';
      setError(msg);
    } finally {
      setBusyId(null);
    }
  };

  const onReject = async (c: RiskCandidate) => {
    const note = window.prompt('Rejection note (required):', '') ?? '';
    if (!note.trim()) return;
    setBusyId(c.candidate_id);
    setError(null);
    try {
      await risksAPI.reject(c.candidate_id, note.trim());
      await loadCandidates();
    } catch (e: unknown) {
      const msg =
        e && typeof e === 'object' && 'response' in e
          ? String((e as { response?: { data?: { detail?: unknown } } }).response?.data?.detail)
          : 'Reject failed';
      setError(msg);
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div className="phase4-page">
      <h1>Risk Review</h1>
      <p className="page-lead">
        Phase 6.2: review new risk candidates from status reports (impact-scan). Requires{' '}
        <code>RISK_AGENT_ENABLED=true</code> to analyze or decide.
      </p>

      <div className="phase4-toolbar" style={{ flexWrap: 'wrap', gap: '0.75rem' }}>
        <label>
          Project
          <select
            value={projectName}
            onChange={(e) => {
              setProjectName(e.target.value);
              setDocumentId('');
            }}
          >
            <option value="">All / select…</option>
            {projectOptions.map((p) => (
              <option key={p} value={p}>
                {p}
              </option>
            ))}
          </select>
        </label>
        <label>
          Status report
          <select value={documentId} onChange={(e) => setDocumentId(e.target.value)}>
            <option value="">Select document…</option>
            {docs.map((d) => (
              <option key={d.document_id} value={d.document_id}>
                {d.file_name || d.title || d.document_id}
              </option>
            ))}
          </select>
        </label>
        <label>
          Queue
          <select value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)}>
            <option value="pending">Pending</option>
            <option value="approved">Approved</option>
            <option value="rejected">Rejected</option>
            <option value="">All</option>
          </select>
        </label>
        <button type="button" className="primary" disabled={analyzing} onClick={() => void onAnalyze()}>
          {analyzing ? 'Analyzing…' : 'Analyze'}
        </button>
        <button type="button" className="secondary" disabled={loading} onClick={() => void loadCandidates()}>
          Refresh
        </button>
      </div>

      {error && <div className="phase4-error">{error}</div>}
      {info && <div style={{ color: '#2e7d32', fontSize: '0.9rem', marginBottom: '0.75rem' }}>{info}</div>}

      {loading ? (
        <p className="muted">Loading…</p>
      ) : (
        <table className="phase4-table">
          <thead>
            <tr>
              <th>Description</th>
              <th>Severity</th>
              <th>Confidence</th>
              <th>Source</th>
              <th>Impacts</th>
              <th>Rationale</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>
            {rows.length === 0 ? (
              <tr>
                <td colSpan={7} className="muted">
                  No candidates in this queue.
                </td>
              </tr>
            ) : (
              rows.map((c) => (
                <tr key={c.candidate_id}>
                  <td>{c.description}</td>
                  <td>{c.severity || '—'}</td>
                  <td>{c.confidence.toFixed(2)}</td>
                  <td>
                    {c.discovery_source}
                    {c.source_slide != null ? ` · slide ${c.source_slide}` : ''}
                  </td>
                  <td>
                    {(c.impacts || [])
                      .map((i) => i.label || i.node_id || '')
                      .filter(Boolean)
                      .join('; ') || (c.needs_scope ? '(needs scope)' : '—')}
                  </td>
                  <td style={{ maxWidth: 280 }}>{c.rationale || '—'}</td>
                  <td>
                    {c.status === 'pending' ? (
                      <div style={{ display: 'flex', gap: '0.35rem', flexWrap: 'wrap' }}>
                        <button
                          type="button"
                          className="primary"
                          disabled={busyId === c.candidate_id}
                          onClick={() => void onApprove(c)}
                        >
                          Approve
                        </button>
                        <button
                          type="button"
                          className="secondary"
                          disabled={busyId === c.candidate_id}
                          onClick={() => void onReject(c)}
                        >
                          Reject
                        </button>
                      </div>
                    ) : (
                      <span className="muted">{c.status}</span>
                    )}
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      )}
    </div>
  );
}
