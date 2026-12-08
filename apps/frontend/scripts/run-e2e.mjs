// Create a unique private workspace for this browser run. Do not touch an existing app directory.
import { spawnSync } from 'node:child_process'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { createRequire } from 'node:module'
const require = createRequire(import.meta.url)
const workspace = mkdtempSync(join(tmpdir(), 'leangraph-e2e-'))
try {
  const cli = join(dirname(require.resolve('@playwright/test/package.json')), 'cli.js')
  const result = spawnSync(process.execPath, [cli, 'test', ...process.argv.slice(2)], {
    stdio: 'inherit', env: { ...process.env, LEANGRAPH_E2E_DIR: workspace },
  })
  if (result.error) throw result.error
  process.exitCode = result.status ?? 1
} finally {
  try { rmSync(workspace, { recursive: true, force: true, maxRetries: 4, retryDelay: 500 }) }
  catch { console.warn('Temporary browser test workspace could not be removed:', workspace) }
}
