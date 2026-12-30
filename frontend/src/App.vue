<script setup>
import { computed, nextTick, onMounted, ref } from 'vue'

const sidebarOpen = ref(true)
const sessions = ref([])
const activeId = ref('')
const input = ref('')
const loading = ref(false)
const stageText = ref('')
const error = ref('')
const scrollBox = ref(null)
const inputEl = ref(null)

function autoResize() {
  const el = inputEl.value
  if (!el) return
  el.style.height = 'auto'
  const next = Math.min(el.scrollHeight, 180)
  el.style.height = `${next}px`
  el.style.overflowY = el.scrollHeight > 180 ? 'auto' : 'hidden'
}

const starterPrompts = [
  { title: '排查 OBS 分享链接打不开', text: '同事打不开 OBS 分享链接' },
  { title: '403 AccessDenied 权限排查', text: '访问 OBS 报 403 AccessDenied 怎么排查？' },
  { title: '误删对象如何恢复', text: 'OBS 桶里文件误删了怎么恢复？' },
  { title: '归档对象如何下载取回', text: '归档存储的对象怎么下载？' },
]

const followUpChips = [
  '403 AccessDenied',
  '还是不行，帮我提个工单转人工',
  '帮我查一下工单进展',
]

const envOptions = ['Windows', 'Linux', 'macOS', 'OBS Browser+', 'obsutil', '控制台']

const currentSession = computed(() => sessions.value.find((s) => s.id === activeId.value) || null)

function escapeHtml(str) {
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
}

function citationHref(source, page) {
  return `/manual/${encodeURIComponent(source.filename)}#page=${page}`
}

function renderInline(line, citations) {
  let html = escapeHtml(line)
  html = html.replace(/`([^`]+)`/g, '<code>$1</code>')
  html = html.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
  html = html.replace(/\[来源([1-3])\]/g, (marker, id) => {
    const source = citations[id - 1]
    if (!source) return marker
    const href = escapeHtml(citationHref(source, source.pages[0]))
    return `<a href="${href}" target="_blank" rel="noopener">${escapeHtml(source.filename)} · 第${source.pages[0]}页</a>`
  })
  return html
}

function renderMarkdown(raw, citations = []) {
  if (!raw) return ''
  const lines = raw.replace(/\r\n/g, '\n').split('\n')
  const out = []
  let inUl = false
  let inOl = false
  let inCode = false
  let codeLines = []

  const closeLists = () => {
    if (inUl) {
      out.push('</ul>')
      inUl = false
    }
    if (inOl) {
      out.push('</ol>')
      inOl = false
    }
  }

  for (const line of lines) {
    const trimmed = line.trim()
    if (trimmed.startsWith('```')) {
      closeLists()
      if (inCode) {
        out.push(`<pre><code>${escapeHtml(codeLines.join('\n'))}</code></pre>`)
        codeLines = []
        inCode = false
      } else {
        inCode = true
      }
      continue
    }
    if (inCode) {
      codeLines.push(line)
      continue
    }
    if (!trimmed) {
      closeLists()
      continue
    }
    if (/^---+$/.test(trimmed)) {
      closeLists()
      out.push('<hr />')
      continue
    }
    if (trimmed.startsWith('### ')) {
      closeLists()
      out.push(`<h3>${renderInline(trimmed.slice(4), citations)}</h3>`)
      continue
    }
    if (trimmed.startsWith('## ')) {
      closeLists()
      out.push(`<h2>${renderInline(trimmed.slice(3), citations)}</h2>`)
      continue
    }
    if (trimmed.startsWith('> ')) {
      closeLists()
      out.push(`<blockquote>${renderInline(trimmed.slice(2), citations)}</blockquote>`)
      continue
    }
    const ulMatch = trimmed.match(/^[-*•]\s+(.*)$/)
    if (ulMatch) {
      if (inOl) {
        out.push('</ol>')
        inOl = false
      }
      if (!inUl) {
        out.push('<ul>')
        inUl = true
      }
      out.push(`<li>${renderInline(ulMatch[1], citations)}</li>`)
      continue
    }
    const olMatch = trimmed.match(/^(\d+)\.\s+(.*)$/)
    if (olMatch) {
      if (inUl) {
        out.push('</ul>')
        inUl = false
      }
      if (!inOl) {
        out.push(`<ol start="${olMatch[1]}">`)
        inOl = true
      }
      out.push(`<li>${renderInline(olMatch[2], citations)}</li>`)
      continue
    }
    closeLists()
    out.push(`<p>${renderInline(trimmed, citations)}</p>`)
  }
  closeLists()
  if (inCode && codeLines.length) {
    out.push(`<pre><code>${escapeHtml(codeLines.join('\n'))}</code></pre>`)
  }
  return out.join('')
}

async function scrollToBottom() {
  await nextTick()
  if (scrollBox.value) {
    scrollBox.value.scrollTop = scrollBox.value.scrollHeight
  }
}

async function createNewSession() {
  error.value = ''
  const res = await fetch('/sessions', { method: 'POST' })
  if (!res.ok) throw new Error(`创建会话失败: HTTP ${res.status}`)
  const data = await res.json()
  const session = {
    id: data.thread,
    token: data.token,
    title: '新对话',
    environment: '',
    draft: null,
    messages: [],
  }
  sessions.value.unshift(session)
  activeId.value = session.id
}

async function sendText(rawText) {
  const session = currentSession.value
  const text = rawText.trim()
  if (!text || loading.value || !session) return

  error.value = ''
  stageText.value = '连接中...'
  loading.value = true

  if (session.title === '新对话' && !text.startsWith('记住环境 ')) {
    session.title = text.slice(0, 14)
  }

  session.messages.push({ role: 'user', text })
  const aiMsg = { role: 'ai', text: '', route: '' }
  session.messages.push(aiMsg)
  input.value = ''
  await nextTick()
  autoResize()
  await scrollToBottom()

  try {
    const body = { message: text }
    if (session.draft) body.draft = session.draft

    const res = await fetch(`/sessions/${session.id}/chat/stream`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${session.token}`,
      },
      body: JSON.stringify(body),
    })
    if (!res.ok) throw new Error(`HTTP ${res.status}`)

    const reader = res.body.getReader()
    const decoder = new TextDecoder('utf-8')
    let buffer = ''

    while (true) {
      const { value, done } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      const blocks = buffer.split('\n\n')
      buffer = blocks.pop() || ''

      for (const block of blocks) {
        let eventName = 'message'
        let dataLine = ''
        for (const line of block.split('\n')) {
          if (line.startsWith('event:')) eventName = line.slice(6).trim()
          if (line.startsWith('data:')) dataLine += line.slice(5).trim()
        }
        if (!dataLine) continue
        const payload = JSON.parse(dataLine)
        if (eventName === 'stage') {
          stageText.value = payload.text
        } else if (eventName === 'citations') {
          aiMsg.citations = payload.items
        } else if (eventName === 'delta') {
          aiMsg.text += payload.text
          session.messages = [...session.messages]
          await scrollToBottom()
        } else if (eventName === 'done') {
          session.draft = payload.draft || null
          session.environment = payload.environment || ''
          aiMsg.route = payload.route ? `${payload.route.source} · ${payload.route.tool}` : ''
          session.messages = [...session.messages]
        } else if (eventName === 'error') {
          error.value = payload.message
        }
      }
    }
  } catch (err) {
    error.value = err.message
  } finally {
    stageText.value = ''
    loading.value = false
    await scrollToBottom()
  }
}

function handleKeydown(e) {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault()
    sendText(input.value)
  }
}

onMounted(() => {
  createNewSession().catch((err) => {
    error.value = err.message
  })
})
</script>

<template>
  <div class="layout">
    <!-- 会话侧栏 -->
    <aside v-if="sidebarOpen" class="sidebar">
      <div class="sidebar-top">
        <div class="brand">
          <span class="brand-dot"></span>
          <span>知页 · OBS</span>
        </div>
        <button class="icon-btn" title="收起侧栏" @click="sidebarOpen = false">◧</button>
      </div>

      <button class="new-chat-btn" :disabled="loading" @click="createNewSession">
        <span>＋</span>
        <span>新聊天</span>
      </button>

      <div class="side-section">
        <div class="side-label">当前环境（点击记住）</div>
        <div class="env-grid">
          <button
            v-for="env in envOptions"
            :key="env"
            class="env-pill"
            :class="{ active: currentSession?.environment === env }"
            :disabled="loading || Boolean(currentSession?.draft)"
            @click="sendText(`记住环境 ${env}`)"
          >
            {{ env }}
          </button>
        </div>
      </div>

      <div class="side-section history-list">
        <div class="side-label">最近对话</div>
        <button
          v-for="s in sessions"
          :key="s.id"
          class="history-item"
          :class="{ active: s.id === activeId }"
          @click="activeId = s.id"
        >
          {{ s.title }}
        </button>
      </div>

      <div class="sidebar-footer">
        <div class="avatar">知</div>
        <div class="footer-meta">
          <div class="footer-name">OBS 技术支持 Agent</div>
          <div class="footer-sub">BGE-M3 · BM25 · MCP</div>
        </div>
      </div>
    </aside>

    <!-- 右侧主聊天区 -->
    <main class="main">
      <header class="topbar">
        <div class="topbar-left">
          <button v-if="!sidebarOpen" class="icon-btn" title="展开侧栏" @click="sidebarOpen = true">◧</button>
          <span class="chat-title">{{ currentSession?.title || '知页 OBS 助手' }}</span>
          <span class="model-tag">Qwen3.8-27B · Agentic RAG</span>
        </div>
        <div class="topbar-right">
          <span v-if="currentSession?.environment" class="status-pill">
            环境：{{ currentSession.environment }}
          </span>
          <span v-if="currentSession" class="session-id">
            #{{ currentSession.id.slice(0, 8) }}
          </span>
        </div>
      </header>

      <div ref="scrollBox" class="messages-wrap">
        <div class="messages-inner">
          <!-- 空状态欢迎页 -->
          <div v-if="!currentSession || currentSession.messages.length === 0" class="empty-state">
            <h1>有什么 OBS 问题我可以帮你排查？</h1>
            <p class="empty-sub">基于华为云 OBS 手册混合检索（BGE-M3 + BM25 + Rerank）与 MCP 幂等工单闭环</p>
            <div class="starter-grid">
              <button
                v-for="item in starterPrompts"
                :key="item.title"
                class="starter-card"
                :disabled="loading"
                @click="sendText(item.text)"
              >
                <div class="starter-title">{{ item.title }}</div>
                <div class="starter-desc">{{ item.text }}</div>
              </button>
            </div>
          </div>

          <!-- 消息列表 -->
          <template v-else>
            <div
              v-for="(m, idx) in currentSession.messages"
              :key="idx"
              class="msg-row"
              :class="m.role"
            >
              <div v-if="m.role === 'user'" class="user-bubble">
                {{ m.text }}
              </div>

              <div v-else class="ai-block">
                <div class="ai-header">
                  <span class="ai-name">知页</span>
                  <span v-if="m.route" class="route-badge">{{ m.route }}</span>
                </div>
                <div
                  v-if="m.text"
                  class="md-body"
                  v-html="renderMarkdown(m.text, m.citations)"
                ></div>
                <div v-if="m.citations?.some(Boolean)" class="manual-sources">
                  <template v-for="(source, i) in m.citations" :key="i">
                    <template v-if="source">
                      <a v-for="page in source.pages" :key="page" :href="citationHref(source, page)"
                         target="_blank" rel="noopener">来源{{ i + 1 }} · {{ source.filename }} · 第{{ page }}页</a>
                    </template>
                  </template>
                </div>
                <div
                  v-if="loading && idx === currentSession.messages.length - 1"
                  class="stage-indicator"
                >
                  <span class="pulse-dot"></span>
                  <span>{{ stageText || '思考中...' }}</span>
                </div>
              </div>
            </div>
          </template>
        </div>
      </div>

      <!-- 底部输入区 -->
      <div class="composer-wrap">
        <div class="composer-inner">
          <!-- 人工确认挂起卡片 -->
          <div v-if="currentSession?.draft" class="draft-bar">
            <div class="draft-info">
              <strong>工单草稿已挂起</strong>
              <span>请求号 {{ currentSession.draft.slice(0, 8) }} · 请核对上方内容后确认</span>
            </div>
            <div class="draft-actions">
              <button class="btn-confirm" :disabled="loading" @click="sendText('确认提交')">确认提交</button>
              <button class="btn-cancel" :disabled="loading" @click="sendText('取消')">取消</button>
            </div>
          </div>

          <!-- 快捷追问条 -->
          <div
            v-else-if="currentSession && currentSession.messages.length > 0"
            class="chip-row"
          >
            <button
              v-for="chip in followUpChips"
              :key="chip"
              class="chip-btn"
              :disabled="loading"
              @click="sendText(chip)"
            >
              {{ chip }}
            </button>
          </div>

          <div class="input-pill">
            <textarea
              ref="inputEl"
              v-model="input"
              rows="1"
              :disabled="loading || Boolean(currentSession?.draft)"
              :placeholder="currentSession?.draft ? '请点击上方「确认提交」或「取消」处理当前工单草稿' : '询问知页 OBS 排查问题...'"
              @input="autoResize"
              @keydown="handleKeydown"
            ></textarea>
            <div class="input-toolbar">
              <span class="input-hint">Enter 发送 · Shift+Enter 换行</span>
              <button
                class="send-btn"
                :disabled="loading || !input.trim() || Boolean(currentSession?.draft)"
                @click="sendText(input)"
                title="发送"
              >
                ↑
              </button>
            </div>
          </div>

          <p v-if="error" class="error-text">{{ error }}</p>
          <p class="disclaimer">回答基于本地 OBS 手册知识库与云端大模型生成，关键操作请核对标注页码。</p>
        </div>
      </div>
    </main>
  </div>
</template>

<style scoped>
.layout {
  display: flex;
  width: 100vw;
  height: 100vh;
  background: #ffffff;
  color: #0d0d0d;
}

.sidebar {
  width: 260px;
  flex-shrink: 0;
  background: #f9f9f9;
  border-right: 1px solid #ececec;
  display: flex;
  flex-direction: column;
  padding: 12px;
  gap: 12px;
}

.sidebar-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 2px 4px;
}

.brand {
  display: flex;
  align-items: center;
  gap: 8px;
  font-weight: 600;
  font-size: 15px;
}

.brand-dot {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  background: #10a37f;
}

.icon-btn {
  border: none;
  background: transparent;
  color: #555;
  width: 32px;
  height: 32px;
  border-radius: 8px;
  cursor: pointer;
  font-size: 16px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}

.icon-btn:hover {
  background: #ececec;
}

.new-chat-btn {
  display: flex;
  align-items: center;
  gap: 8px;
  width: 100%;
  padding: 9px 12px;
  border: 1px solid #e5e5e5;
  border-radius: 10px;
  background: #ffffff;
  color: #0d0d0d;
  font-size: 14px;
  font-weight: 500;
  cursor: pointer;
  transition: background 0.15s;
}

.new-chat-btn:hover {
  background: #f2f2f2;
}

.side-section {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.side-label {
  font-size: 12px;
  color: #777;
  padding: 0 6px;
}

.env-grid {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
  padding: 0 2px;
}

.env-pill {
  border: 1px solid #e5e5e5;
  background: #ffffff;
  color: #374151;
  font-size: 12px;
  padding: 4px 8px;
  border-radius: 999px;
  cursor: pointer;
}

.env-pill:hover {
  background: #f0f0f0;
}

.env-pill.active {
  background: #eef5ff;
  border-color: #93c5fd;
  color: #1d4ed8;
  font-weight: 500;
}

.history-list {
  flex: 1;
  overflow-y: auto;
}

.history-item {
  text-align: left;
  border: none;
  background: transparent;
  padding: 8px 10px;
  border-radius: 8px;
  font-size: 13.5px;
  color: #333;
  cursor: pointer;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.history-item:hover {
  background: #efefef;
}

.history-item.active {
  background: #e8e8e8;
  font-weight: 500;
}

.sidebar-footer {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 10px 6px 4px;
  border-top: 1px solid #ececec;
}

.avatar {
  width: 32px;
  height: 32px;
  border-radius: 50%;
  background: #0d0d0d;
  color: #ffffff;
  font-size: 13px;
  font-weight: 600;
  display: flex;
  align-items: center;
  justify-content: center;
}

.footer-name {
  font-size: 13px;
  font-weight: 600;
}

.footer-sub {
  font-size: 11px;
  color: #777;
}

.main {
  flex: 1;
  display: flex;
  flex-direction: column;
  min-width: 0;
  background: #ffffff;
}

.topbar {
  height: 54px;
  flex-shrink: 0;
  padding: 0 20px;
  border-bottom: 1px solid #f0f0f0;
  display: flex;
  align-items: center;
  justify-content: space-between;
}

.topbar-left,
.topbar-right {
  display: flex;
  align-items: center;
  gap: 10px;
}

.chat-title {
  font-size: 15px;
  font-weight: 600;
}

.model-tag {
  font-size: 12px;
  color: #666;
  background: #f5f5f5;
  padding: 2px 8px;
  border-radius: 6px;
}

.status-pill {
  font-size: 12px;
  color: #1d4ed8;
  background: #eff6ff;
  padding: 3px 10px;
  border-radius: 999px;
}

.session-id {
  font-size: 12px;
  color: #9ca3af;
  font-family: ui-monospace, monospace;
}

.messages-wrap {
  flex: 1;
  overflow-y: auto;
  padding: 24px 20px 12px;
}

.messages-inner {
  max-width: 780px;
  margin: 0 auto;
  display: flex;
  flex-direction: column;
  gap: 22px;
}

.empty-state {
  margin-top: 9vh;
  text-align: center;
}

.empty-state h1 {
  font-size: 26px;
  font-weight: 600;
  margin: 0 0 8px 0;
}

.empty-sub {
  font-size: 14px;
  color: #6b7280;
  margin: 0 0 28px 0;
}

.starter-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
  text-align: left;
}

.starter-card {
  padding: 14px 16px;
  border: 1px solid #e5e7eb;
  border-radius: 14px;
  background: #ffffff;
  cursor: pointer;
  transition: border-color 0.15s, background 0.15s;
}

.starter-card:hover {
  background: #f9fafb;
  border-color: #d1d5db;
}

.starter-title {
  font-size: 14px;
  font-weight: 600;
  color: #111827;
  margin-bottom: 4px;
}

.starter-desc {
  font-size: 12.5px;
  color: #6b7280;
}

.msg-row {
  display: flex;
  width: 100%;
}

.msg-row.user {
  justify-content: flex-end;
}

.user-bubble {
  max-width: 78%;
  background: #eef5ff;
  color: #0d0d0d;
  padding: 10px 16px;
  border-radius: 20px;
  font-size: 15px;
  line-height: 1.6;
  white-space: pre-wrap;
}

.ai-block {
  width: 100%;
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.ai-header {
  display: flex;
  align-items: center;
  gap: 8px;
}

.ai-name {
  font-size: 13px;
  font-weight: 600;
  color: #111827;
}

.route-badge {
  font-size: 11.5px;
  color: #4b5563;
  background: #f3f4f6;
  padding: 1px 8px;
  border-radius: 999px;
}

.stage-indicator {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 13px;
  color: #6b7280;
  margin-top: 4px;
}

.pulse-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #2563eb;
  animation: pulse 1.2s infinite ease-in-out;
}

@keyframes pulse {
  0%, 100% { opacity: 0.35; transform: scale(0.85); }
  50% { opacity: 1; transform: scale(1.1); }
}

.composer-wrap {
  flex-shrink: 0;
  padding: 8px 20px 16px;
  background: linear-gradient(180deg, rgba(255, 255, 255, 0) 0%, #ffffff 24%);
}

.composer-inner {
  max-width: 780px;
  margin: 0 auto;
}

.draft-bar {
  margin-bottom: 10px;
  padding: 12px 16px;
  background: #fffbeb;
  border: 1px solid #fde68a;
  border-radius: 14px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}

.draft-info {
  display: flex;
  flex-direction: column;
  font-size: 13px;
  color: #92400e;
}

.draft-actions {
  display: flex;
  gap: 8px;
}

.btn-confirm {
  background: #16a34a;
  color: #ffffff;
  border: none;
  padding: 7px 14px;
  border-radius: 8px;
  font-size: 13px;
  font-weight: 500;
  cursor: pointer;
}

.btn-cancel {
  background: #ffffff;
  color: #dc2626;
  border: 1px solid #fca5a5;
  padding: 7px 14px;
  border-radius: 8px;
  font-size: 13px;
  cursor: pointer;
}

.chip-row {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-bottom: 8px;
}

.chip-btn {
  border: 1px solid #e5e7eb;
  background: #ffffff;
  color: #374151;
  font-size: 12.5px;
  padding: 5px 11px;
  border-radius: 999px;
  cursor: pointer;
}

.chip-btn:hover {
  background: #f3f4f6;
}

.input-pill {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 14px 14px 10px 18px;
  border: 1px solid #d9d9e3;
  border-radius: 24px;
  background: #ffffff;
  box-shadow: 0 2px 12px rgba(0, 0, 0, 0.06);
}

.input-pill:focus-within {
  border-color: #9ca3af;
}

.input-pill textarea {
  width: 100%;
  border: none;
  outline: none;
  resize: none;
  overflow-y: hidden;
  font-size: 15px;
  line-height: 1.6;
  min-height: 24px;
  max-height: 180px;
  background: transparent;
  color: #0d0d0d;
  padding: 0;
}

.input-toolbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
}

.input-hint {
  font-size: 12px;
  color: #9ca3af;
}

.send-btn {
  width: 34px;
  height: 34px;
  flex-shrink: 0;
  border-radius: 50%;
  border: none;
  background: #2563eb;
  color: #ffffff;
  font-size: 17px;
  font-weight: 600;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}

.send-btn:hover:not(:disabled) {
  background: #1d4ed8;
}

.send-btn:disabled {
  background: #d1d5db;
  cursor: not-allowed;
}

.error-text {
  color: #dc2626;
  font-size: 13px;
  margin: 8px 0 0 8px;
}

.disclaimer {
  text-align: center;
  font-size: 11.5px;
  color: #9ca3af;
  margin: 8px 0 0 0;
}
.manual-sources { display: grid; gap: 0.35rem; font-size: 0.85rem; }
</style>
