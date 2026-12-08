import { defineConfig } from '@playwright/test'
import { fileURLToPath } from 'node:url'
const root=fileURLToPath(new URL('../..',import.meta.url))
const workspace=process.env.LEANGRAPH_E2E_DIR
if (!workspace) throw new Error('Use npm run test:e2e to create an isolated workspace.')
export default defineConfig({testDir:'./e2e',workers:1,fullyParallel:false,timeout:300000,expect:{timeout:120000},reporter:'list',use:{baseURL:'http://127.0.0.1:8000',browserName:'chromium',headless:true},webServer:{command:'uv run --locked --offline python -m uvicorn apps.backend.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log --no-proxy-headers',cwd:root,env:{LEANGRAPH_APP_DIR:workspace},url:'http://127.0.0.1:8000/api/v1/health',reuseExistingServer:false,timeout:60000}})
