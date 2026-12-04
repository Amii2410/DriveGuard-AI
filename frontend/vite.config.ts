import { defineConfig, type Plugin } from 'vite'
import { existsSync } from 'node:fs'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import react from '@vitejs/plugin-react'

// Local YawDD videos are served only by the loopback development server.
const frontendRoot = fileURLToPath(new URL('.', import.meta.url))
const localDemoRoot = fileURLToPath(new URL('../data/raw/yawdd/browser_demos/', import.meta.url))

const privateCnn = fileURLToPath(new URL('../checkpoints/eye_state/browser_model.onnx', import.meta.url))

function localDemosPlugin(): Plugin {
  const virtualId = 'virtual:driveguard-local-demos'
  const resolvedId = '\0' + virtualId
  let isDev = false
  return {
    name: 'driveguard-private-demos',
    configResolved(config) { isDev = config.command === 'serve' },
    resolveId(id) { if (id === virtualId) return resolvedId },
    load(id) {
      if (id !== resolvedId) return
      const urls: Record<string, string> = {}
      if (isDev) {
        if (existsSync(privateCnn)) urls.cnn = '/@fs/' + privateCnn.replace(/\\/g, '/')
        for (const name of ['normal', 'yawning', 'talking']) {
          const file = resolve(localDemoRoot, name + '.mp4')
          if (existsSync(file)) urls[name] = '/@fs/' + file.replace(/\\/g, '/')
        }
      }
      return 'export default ' + JSON.stringify(urls)
    },
  }
}

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [react(), localDemosPlugin()],
  server: {
    port: 5173,
    host: '127.0.0.1',
    fs: { allow: [frontendRoot, localDemoRoot, privateCnn] },
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
      '/ws': {
        target: 'ws://127.0.0.1:8000',
        ws: true,
      },
    },
  },
})
