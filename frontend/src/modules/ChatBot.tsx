import React, { useRef, useState } from 'react';
import { Lang, t } from '../i18n';

type Action = { type: 'theme' | 'language' | 'tab'; value: string };
type Msg = { from: 'user' | 'bot'; text: string; source?: string };

export default function ChatBot({ apiBase, lang, onAction }: { apiBase: string; lang: Lang; onAction: (a: Action) => void }) {
  const tr = t(lang);
  const [open, setOpen] = useState(false);
  const [msgs, setMsgs] = useState<Msg[]>([]);
  const [text, setText] = useState('');
  const [busy, setBusy] = useState(false);
  const [listening, setListening] = useState(false);
  const [speakOn, setSpeakOn] = useState(true);
  const recRef = useRef<any>(null);

  const say = (txt: string, l: Lang) => {
    if (!speakOn || !('speechSynthesis' in window)) return;
    const u = new SpeechSynthesisUtterance(txt.slice(0, 400));
    u.lang = l === 'en' ? 'en-US' : 'es-ES';
    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(u);
  };

  const send = async (message: string, via: 'texto' | 'voz') => {
    if (!message.trim()) return;
    setMsgs((m) => [...m, { from: 'user', text: message }]);
    setText('');
    setBusy(true);
    try {
      const r = await fetch(`${apiBase}/chat`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ message, lang, via }) });
      const data = await r.json();
      let replyLang = lang;
      (data.actions || []).forEach((a: Action) => { onAction(a); if (a.type === 'language') replyLang = a.value as Lang; });
      setMsgs((m) => [...m, { from: 'bot', text: data.reply, source: data.source }]);
      say(data.reply, replyLang);
    } catch {
      setMsgs((m) => [...m, { from: 'bot', text: lang === 'en' ? 'Could not reach the server.' : 'No se pudo contactar al servidor.' }]);
    } finally {
      setBusy(false);
    }
  };

  const listen = () => {
    const SR = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;
    if (!SR) { setMsgs((m) => [...m, { from: 'bot', text: tr.noVoice }]); return; }
    if (listening) { recRef.current?.stop(); return; }
    const rec = new SR();
    rec.lang = lang === 'en' ? 'en-US' : 'es-PE';
    rec.interimResults = false;
    rec.onresult = (e: any) => send(e.results[0][0].transcript, 'voz');
    rec.onend = () => setListening(false);
    rec.onerror = () => setListening(false);
    recRef.current = rec;
    setListening(true);
    rec.start();
  };

  return (
    <div className="fixed bottom-4 right-4 z-[60]">
      {open && (
        <div className="mb-3 w-80 sm:w-96 rounded-2xl border border-slate-700 bg-slate-900 shadow-2xl flex flex-col overflow-hidden">
          <div className="px-4 py-3 border-b border-slate-800 flex items-center justify-between">
            <span className="text-sm font-semibold text-slate-100">{tr.chatTitle}</span>
            <label className="text-[10px] text-slate-400 flex items-center gap-1"><input type="checkbox" checked={speakOn} onChange={(e) => setSpeakOn(e.target.checked)} /> {tr.speak}</label>
          </div>
          <div className="h-72 overflow-y-auto p-3 space-y-2 text-xs">
            <p className="text-slate-400">{tr.chatHint}</p>
            {msgs.map((m, i) => (
              <div key={i} className={`rounded-lg px-3 py-2 whitespace-pre-line ${m.from === 'user' ? 'bg-sky-600 text-white ml-8' : 'bg-slate-800 text-slate-200 mr-8'}`}>
                {m.text}
                {m.source && <span className="block mt-1 text-[9px] opacity-60">{m.source}</span>}
              </div>
            ))}
            {busy && <p className="text-slate-500">…</p>}
            {listening && <p className="text-rose-400">{tr.listening}</p>}
          </div>
          <form onSubmit={(e) => { e.preventDefault(); send(text, 'texto'); }} className="flex gap-2 p-3 border-t border-slate-800">
            <button type="button" onClick={listen} title="Voz" className={`px-3 rounded-lg text-sm ${listening ? 'bg-rose-600 text-white' : 'bg-slate-800 text-slate-200'}`}>🎤</button>
            <input value={text} onChange={(e) => setText(e.target.value)} placeholder={tr.chatPlaceholder} className="flex-1 rounded-lg bg-slate-950 border border-slate-700 px-3 py-2 text-xs text-slate-100" />
            <button type="submit" disabled={busy} className="px-3 rounded-lg bg-sky-600 text-white text-xs">{tr.send}</button>
          </form>
        </div>
      )}
      <button onClick={() => setOpen(!open)} className="ml-auto block h-14 w-14 rounded-full bg-sky-600 text-white text-2xl shadow-xl hover:bg-sky-500" aria-label={tr.chatTitle}>
        {open ? '×' : '💬'}
      </button>
    </div>
  );
}
