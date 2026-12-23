<script setup lang="ts">
import { computed, nextTick, onMounted, ref, watch } from 'vue'
import MarkdownIt from 'markdown-it'
import { ApiError, createSession, getHistory, sendTurn, type Session, type Snapshot } from './api'

const markdown = new MarkdownIt({ html: false, breaks: true })
const renderLink = markdown.renderer.rules.link_open
markdown.renderer.rules.link_open = (tokens, index, options, env, self) => {
  tokens[index].attrSet('target', '_blank')
  tokens[index].attrSet('rel', 'noopener noreferrer')
  return renderLink?.(tokens, index, options, env, self) ?? self.renderToken(tokens, index, options)
}

const key = 'zhiye-session'
const session = ref<Session | null>(null)
const state = ref<Snapshot | null>(null)
const input = ref('')
const pendingMessage = ref('')
const busy = ref(false)
const error = ref('')
const expired = ref(false)
const feed = ref<HTMLElement>()
const composer = ref<HTMLTextAreaElement>()
const examples = [
  { label: '分享链接打不开', detail: '链接过期、403 与权限检查', message: 'OBS 分享链接打不开' },
  { label: '恢复归档对象', detail: '恢复条件与等待时间', message: '归档对象如何恢复？' },
  { label: '设置桶权限', detail: '访问策略与授权配置', message: '如何设置桶权限？' },
]

const turns = computed(() => state.value?.messages ?? [])
const events = computed(() => (state.value?.events ?? []).slice().reverse())
const ready = computed(() => !!state.value && !expired.value)
const actions = computed(() => {
  if (state.value?.draft) return ['确认提交', '取消']
  const last = turns.value.at(-1)?.[1] ?? ''
  if (last.includes('页面显示什么错误码')) return ['403 AccessDenied', '无错误码', '已解决']
  if (last.includes('仍未解决')) return ['创建工单', '已解决']
  if (last.includes('已回查') || last.includes('无法核实')) {
    return last.includes('重试提交') ? ['查询工单', '重试提交'] : ['查询工单']
  }
  return []
})

function remember(value: Session) {
  sessionStorage.setItem(key, JSON.stringify(value))
  session.value = value
}

async function readHistory() {
  if (!session.value) return
  state.value = await getHistory(session.value)
  expired.value = false
}

function showFailure(cause: unknown, uncertain = false) {
  if (cause instanceof ApiError && cause.status === 403) expired.value = true
  error.value = cause instanceof ApiError && cause.status < 500
    ? cause.message
    : uncertain ? '暂未收到回执，请先刷新会话核对结果。' : '暂时无法连接客服服务，请重试。'
}

async function openSession(fresh = false) {
  if (busy.value) return
  busy.value = true
  error.value = ''
  try {
    if (fresh || !session.value) {
      remember(await createSession())
      state.value = null
      input.value = ''
    }
    await readHistory()
  } catch (cause) {
    showFailure(cause)
  } finally {
    busy.value = false
  }
}

async function send(text: string) {
  const value = text.trim()
  if (!value || value.length > 380 || busy.value || !session.value || !ready.value) return
  pendingMessage.value = value
  busy.value = true
  error.value = ''
  try {
    await sendTurn(session.value, value, state.value?.draft ?? null)
    if (input.value.trim() === value) input.value = ''
    await readHistory()
  } catch (cause) {
    showFailure(cause, true)
    if (cause instanceof ApiError && cause.status === 409) {
      try { await readHistory() } catch (refreshError) { showFailure(refreshError) }
    }
  } finally {
    busy.value = false
    pendingMessage.value = ''
    await nextTick()
    if (!state.value?.draft && !expired.value) composer.value?.focus()
  }
}

function submitOnEnter(event: KeyboardEvent) {
  if (event.isComposing || event.shiftKey) return
  event.preventDefault()
  void send(input.value)
}

function toolLabel(tool: string) {
  const labels: Record<string, string> = {
    search_manual: '检索手册', draft_ticket: '拟定工单', read_ticket: '查询工单',
    'create_ticket + read_ticket': '建单并回查', memory: '更新会话资料', cancel: '取消确认',
  }
  return labels[tool] ?? tool
}

onMounted(() => {
  try {
    const raw = sessionStorage.getItem(key)
    if (raw) {
      const restored = JSON.parse(raw) as Partial<Session>
      if (restored.thread && restored.token) session.value = { thread: restored.thread, token: restored.token }
    }
  } catch { sessionStorage.removeItem(key) }
  void openSession()
})

watch([turns, pendingMessage], async () => {
  await nextTick()
  if (feed.value) feed.value.scrollTop = feed.value.scrollHeight
}, { flush: 'post' })
</script>

<template>
  <div class="shell">
    <aside class="sidebar">
      <div class="brand"><span class="brand-icon" aria-hidden="true">知</span><div><strong>知页</strong><span>OBS 技术支持</span></div></div>
      <button class="new-chat" :disabled="busy" @click="openSession(true)"><span aria-hidden="true">＋</span> 新建会话</button>
      <div class="side-group" v-if="state?.environment || state?.resolved.length">
        <h2>会话资料</h2>
        <p v-if="state.environment">环境 · {{ state.environment }}</p>
        <p v-for="(item, index) in state.resolved" :key="index">{{ item }}</p>
      </div>
      <details v-if="events.length" class="trace" open>
        <summary>执行记录 <span>{{ events.length }}</span></summary>
        <ol>
          <li v-for="(event, index) in events" :key="index">
            <strong>{{ toolLabel(event.tool) }}</strong>
            <small>{{ event.source }} · {{ event.total_ms }} ms</small>
            <small v-if="event.tokens">模型 {{ event.ms }} ms · {{ event.tokens }} tokens</small>
            <small v-for="(search, n) in event.retrieval" :key="n">{{ search.method }} · {{ search.hits ?? '失败' }} · {{ search.ms }} ms</small>
          </li>
        </ol>
      </details>
      <footer class="side-footer">工单仅写入本机</footer>
    </aside>

    <main class="workspace">
      <header class="topbar">
        <h1>OBS 问题排查</h1>
        <span class="status" :class="{ online: ready }">{{ ready ? '会话已连接' : expired ? '会话已过期' : busy ? '连接中' : '未连接' }}</span>
      </header>

      <div ref="feed" class="feed" aria-live="polite">
        <div class="content">
          <section v-if="!turns.length && !pendingMessage" class="welcome">
            <div class="welcome-mark" aria-hidden="true"><span></span><span></span><span></span></div>
            <h2>今天遇到了什么问题？</h2>
            <p>查找 OBS 手册中的排查依据，必要时创建本地工单。</p>
            <div class="examples" v-if="ready">
              <button v-for="example in examples" :key="example.label" :disabled="busy" @click="send(example.message)">
                <strong>{{ example.label }}</strong><small>{{ example.detail }}</small>
              </button>
            </div>
          </section>
          <article v-for="([role, text], index) in turns" :key="index" class="turn" :class="{ user: role === 'human' }">
            <div class="avatar" aria-hidden="true">{{ role === 'human' ? '我' : '知' }}</div>
            <div class="bubble">
              <div class="speaker">{{ role === 'human' ? '你' : '知页' }}</div>
              <div v-if="role === 'human'" class="plain">{{ text }}</div>
              <div v-else class="markdown" v-html="markdown.render(text)"></div>
            </div>
          </article>
          <article v-if="pendingMessage" class="turn user"><div class="avatar" aria-hidden="true">我</div><div class="bubble"><div class="speaker">你</div><div class="plain">{{ pendingMessage }}</div></div></article>
          <p v-if="pendingMessage" class="loading" role="status">知页正在处理…</p>
        </div>
      </div>

      <div class="bottom">
        <div v-if="error" class="error" role="alert">
          {{ error }}
          <button type="button" :disabled="busy" @click="openSession(expired)">{{ expired ? '新建会话' : '刷新会话' }}</button>
        </div>
        <div v-if="actions.length" class="actions">
          <button v-for="(action, index) in actions" :key="action" type="button" :class="{ primary: index === 0 }" :disabled="busy || !ready" @click="send(action)">{{ action }}</button>
        </div>
        <form class="composer" @submit.prevent="send(input)">
          <textarea ref="composer" v-model="input" aria-label="描述你的 OBS 问题" maxlength="380" rows="2" :disabled="!ready || busy || !!state?.draft" :placeholder="state?.draft ? '请先确认或取消工单草稿' : '描述问题，或补充错误码…'" @keydown.enter="submitOnEnter"></textarea>
          <button class="primary submit" type="submit" :disabled="!ready || busy || !input.trim() || !!state?.draft">发送 <span aria-hidden="true">↑</span></button>
        </form>
        <p class="hint">请勿输入访问密钥、签名链接或个人信息。</p>
      </div>
    </main>
  </div>
</template>
