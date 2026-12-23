import vue from '@vitejs/plugin-vue'
import { defineConfig, loadEnv } from 'vite'

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '')
  return {
    plugins: [vue()],
    server: { proxy: { '/sessions': env.SUPPORT_API_URL || 'http://127.0.0.1:8086' } },
  }
})
