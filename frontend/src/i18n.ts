export type Lang = 'es' | 'en';
export type Theme = 'dark' | 'light';

const dict = {
  es: {
    subtitle: 'CDC NHANES & NIDDK Pima · Optuna · SHAP · Pruebas estadísticas · Reportes',
    connecting: 'Conectando...', offline: 'Backend desconectado', online: 'FastAPI activo',
    themeDark: 'Modo oscuro', themeLight: 'Modo claro', langBtn: 'English',
    tabs: {
      inicio: '1. Arquitectura y flujo', prediccion: '2. Calculadora 5 modelos y SHAP', asistente_rag: '3. Asistente RAG clínico',
      evaluacion_estadistica: '4. Batería estadística', orquestacion_n8n: '5. Orquestador n8n', reportes: '6. Reportes PDF / Word / Excel',
      lotes: '7. Lotes CSV y DEMO', metodologia: '8. Metodología y trazabilidad', pipeline_v3: '9. Pipeline v3 (Fases 0–7)', bitacora: '10. Bitácora de auditoría',
    } as Record<string, string>,
    footer: 'Prototipo académico de investigación, no clínico. Stack: React · FastAPI · PostgreSQL · Streamlit · Gemini.',
    chatTitle: 'Asistente SP-03', chatHint: 'Escribe o habla. Prueba: «modo oscuro», «cambia a inglés», «ir a bitácora».',
    chatPlaceholder: 'Escribe un mensaje…', send: 'Enviar', listening: 'Escuchando…', noVoice: 'Tu navegador no soporta reconocimiento de voz (usa Chrome o Edge).',
    speak: 'Leer respuestas en voz alta',
    auditTitle: 'Bitácora de auditoría de uso', auditIntro: 'Cada uso del sistema queda registrado en la base de datos: peticiones a la API, comandos del chatbot y cambios de interfaz. No se guardan datos clínicos ni la IP completa.',
    engine: 'Motor', total: 'Total de eventos', refresh: 'Actualizar', event: 'Evento', date: 'Fecha', detail: 'Detalle', filter: 'Filtrar', all: 'Todos',
  },
  en: {
    subtitle: 'CDC NHANES & NIDDK Pima · Optuna · SHAP · Statistical tests · Reports',
    connecting: 'Connecting...', offline: 'Backend offline', online: 'FastAPI online',
    themeDark: 'Dark mode', themeLight: 'Light mode', langBtn: 'Español',
    tabs: {
      inicio: '1. Architecture & flow', prediccion: '2. 5-model calculator & SHAP', asistente_rag: '3. Clinical RAG assistant',
      evaluacion_estadistica: '4. Statistical tests', orquestacion_n8n: '5. n8n orchestrator', reportes: '6. PDF / Word / Excel reports',
      lotes: '7. CSV batch & DEMO', metodologia: '8. Methodology & traceability', pipeline_v3: '9. Pipeline v3 (Phases 0–7)', bitacora: '10. Audit log',
    } as Record<string, string>,
    footer: 'Academic research prototype, not for clinical use. Stack: React · FastAPI · PostgreSQL · Streamlit · Gemini.',
    chatTitle: 'SP-03 assistant', chatHint: 'Type or speak. Try: "dark mode", "switch to Spanish", "go to audit".',
    chatPlaceholder: 'Type a message…', send: 'Send', listening: 'Listening…', noVoice: 'Your browser does not support speech recognition (use Chrome or Edge).',
    speak: 'Read answers aloud',
    auditTitle: 'System usage audit log', auditIntro: 'Every use of the system is stored in the database: API requests, chatbot commands and interface changes. No clinical data or full IP is stored.',
    engine: 'Engine', total: 'Total events', refresh: 'Refresh', event: 'Event', date: 'Date', detail: 'Detail', filter: 'Filter', all: 'All',
  },
};

export type Dict = typeof dict.es;
export const t = (lang: Lang): Dict => dict[lang];

export const loadPref = <T extends string>(key: string, fallback: T): T => {
  try { return (localStorage.getItem(key) as T) || fallback; } catch { return fallback; }
};
export const savePref = (key: string, value: string) => {
  try { localStorage.setItem(key, value); } catch { /* sin almacenamiento */ }
};
