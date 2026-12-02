import React, { useEffect, useState } from 'react';
import { Lang, t } from '../i18n';

export default function AuditLog({ apiBase, lang }: { apiBase: string; lang: Lang }) {
  const tr = t(lang);
  const [data, setData] = useState<any>(null);
  const [event, setEvent] = useState('');
  const load = () => fetch(`${apiBase}/audit?limit=300${event ? `&event=${event}` : ''}`).then((r) => r.json()).then(setData).catch(() => setData(null));
  useEffect(() => { load(); }, [event]);

  return (
    <div className="space-y-4">
      <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
        <h2 className="text-lg font-semibold text-slate-100">{tr.auditTitle}</h2>
        <p className="text-xs text-slate-400 mt-1">{tr.auditIntro}</p>
        {data && (
          <div className="flex flex-wrap gap-3 mt-3 text-xs">
            <span className="px-2 py-1 rounded bg-slate-800 text-slate-200">{tr.engine}: <b>{data.motor}</b></span>
            <span className="px-2 py-1 rounded bg-slate-800 text-slate-200">{tr.total}: <b>{data.total}</b></span>
            {Object.entries(data.por_evento || {}).map(([k, v]) => <span key={k} className="px-2 py-1 rounded bg-slate-800 text-slate-300">{k}: {String(v)}</span>)}
          </div>
        )}
        <div className="flex gap-2 mt-3">
          <select value={event} onChange={(e) => setEvent(e.target.value)} className="bg-slate-950 border border-slate-700 rounded text-xs px-2 py-1 text-slate-200">
            <option value="">{tr.all}</option>
            {Object.keys(data?.por_evento || {}).map((k) => <option key={k} value={k}>{k}</option>)}
          </select>
          <button onClick={load} className="px-3 py-1 rounded bg-sky-600 text-white text-xs">{tr.refresh}</button>
        </div>
      </div>
      <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 overflow-x-auto">
        <table className="w-full text-xs text-slate-300">
          <thead><tr className="text-left text-slate-400"><th className="px-2 py-1">#</th><th className="px-2 py-1">{tr.date}</th><th className="px-2 py-1">{tr.event}</th><th className="px-2 py-1">{tr.detail}</th></tr></thead>
          <tbody>
            {(data?.eventos || []).map((e: any) => (
              <tr key={e.id} className="border-t border-slate-800">
                <td className="px-2 py-1">{e.id}</td>
                <td className="px-2 py-1 whitespace-nowrap">{e.fecha ? new Date(e.fecha + (e.fecha.endsWith('Z') || e.fecha.includes('+') ? '' : 'Z')).toLocaleString(lang === 'en' ? 'en-US' : 'es-PE') : ''}</td>
                <td className="px-2 py-1">{e.evento}</td>
                <td className="px-2 py-1 font-mono text-[10px]">{Object.entries(e.detalle || {}).map(([k, v]) => `${k}=${typeof v === 'object' ? JSON.stringify(v) : v}`).join(' · ')}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
