import react from '@vitejs/plugin-react'
import { defineConfig, loadEnv, type Plugin } from 'vite'

// Local stand-in for Netlify's function routing: `npm run dev` serves
// /api/data from the same netlify/functions/data.mts that ships to production.
function netlifyFunctionsDev(): Plugin {
  return {
    name: 'netlify-functions-dev',
    apply: 'serve',
    configureServer(server) {
      Object.assign(process.env, loadEnv('development', process.cwd(), ''))
      server.middlewares.use('/api/data', async (_req, res) => {
        const mod = await server.ssrLoadModule('/netlify/functions/data.mts')
        const response: Response = await mod.default()
        res.statusCode = response.status
        response.headers.forEach((v, k) => res.setHeader(k, v))
        res.end(await response.text())
      })
    },
  }
}

export default defineConfig({
  plugins: [react(), netlifyFunctionsDev()],
})
