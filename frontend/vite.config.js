import vue from '@vitejs/plugin-vue'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [vue()],
  server: {
    proxy: {
      '/chat': 'http://127.0.0.1:18087',
      '/sessions': 'http://127.0.0.1:18087',
      '/manual': 'http://127.0.0.1:18087',
    },
  },
})