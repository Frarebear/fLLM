# Interface glossary (one term per thing, per language)

Used for every translation in `rust/engine/src/webui/i18n/*.json`. One
word per concept keeps the interface consistent; where a language has
no natural single word, the chosen form is listed here once.

| Concept | en | de | fr | es | pt-BR | ru | zh | ja | ko | he |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| chat (noun) | chat | Unterhaltung | discussion | conversación | conversa | чат | 对话 | チャット | 채팅 | צ'אט |
| chat (verb, to chat) | chat | chatten | discuter | chatear | conversar | общаться | 聊天 | チャットする | 대화하다 | לשוחח |
| model | model | Modell | modèle | modelo | modelo | модель | 模型 | モデル | 모델 | מודל |
| token | token | Token | jeton | token | token | токен | 标记 | トークン | 토큰 | טוקן |
| prompt (instruction text) | prompt | Prompt | prompt | prompt | prompt | промпт | 提示词 | プロンプト | 프롬프트 | הנחיה |
| system prompt | system prompt | Systemprompt | prompt système | prompt del sistema | prompt de sistema | системный промпт | 系统提示 | システムプロンプト | 시스템 프롬프트 | הנחיית מערכת |
| seed | seed | Seed | graine | semilla | semente | сид | 种子 | シード | 시드 | זרע |
| layer | layer | Schicht | couche | capa | camada | слой | 层 | レイヤー | 레이어 | שכבה |
| expert (MoE) | expert | Experte | expert | experto | especialista | эксперт | 专家 | エキスパート | 전문가 | מומחה |
| cache | cache | Cache | cache | caché | cache | кэш | 缓存 | キャッシュ | 캐시 | מטמון |
| quantisation | quantization | Quantisierung | quantification | cuantización | quantização | квантование | 量化 | 量子化 | 양자화 | כימות |
| load (model) | load | laden | charger | cargar | carregar | загрузить | 加载 | 読み込む | 로드하다 | טען |
| unload (model) | unload | entladen | décharger | descargar | descarregar | выгрузить | 卸载 | アンロード | 언로드 | פרוק |
| server | server | Server | serveur | servidor | servidor | сервер | 服务器 | サーバー | 서버 | שרת |
| key (API) | key | Schlüssel | clé | clave | chave | ключ | 密钥 | キー | 키 | מפתח |
| skill | skill | Fähigkeit | compétence | habilidad | habilidade | навык | 技能 | スキル | 스킬 | מיומנות |
| settings | settings | Einstellungen | réglages | ajustes | configurações | настройки | 设置 | 設定 | 설정 | הגדרות |
| runtime | runtime | Laufzeitumgebung | environnement d'exécution | entorno de ejecución | ambiente de execução | среда выполнения | 运行时 | ランタイム | 런타임 | סביבת ריצה |
| download | download | Download | téléchargement | descarga | download | загрузка | 下载 | ダウンロード | 다운로드 | הורדה |
| generation speed | tokens per second | Token pro Sekunde | jetons par seconde | tokens por segundo | tokens por segundo | токенов в секунду | 每秒标记数 | トークン/秒 | 토큰/초 | טוקנים לשנייה |

Notes:

- Portuguese is Brazilian (pt-BR): "Você" forms are avoided in the
  interface (imperative/infinitive where German uses "du"); the locale
  tag is `pt-BR` everywhere (`i18n.js`, `i18n.rs`, `docs/lang/pt.md`).
- German addresses the user as "du" (informal), with plain short
  sentences; "Laufzeit" alone is not used for the OpenVINO runtime —
  the row says "Laufzeitumgebung".
- "Prompt" stays "Prompt" in German/French/Spanish/Portuguese/Russian
  fixture language where the model-facing term is meant; user-facing
  sentences use the word above.
- Memory of the assistant (what it remembers about you) is a different
  word from memory of the machine (RAM) in de/fr/es/pt/zh/ja/ko/he:
  de Erinnerungen vs Speicher, fr souvenirs vs mémoire, es recuerdos
  vs memoria, pt lembranças vs memória, zh 记忆 vs 内存, ja 記憶 vs
  メモリ, ko 기억 vs 메모리, he זכרונות vs זיכרון. Russian память
  covers both senses; there is no second everyday word.
