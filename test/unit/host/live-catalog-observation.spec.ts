import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { setImmediate } from 'node:timers/promises'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type * as acp from '@agentclientprotocol/sdk'
import { markAgentLoopRequest } from '@deepseek-ai/dsh-llm'
import { AcpStubAdapter } from '../../../src/host/composition/llm-stub.ts'
import { AcpProfileAdapter, type AcpProfileRuntime } from '../../../src/host/composition/profile-adapter.ts'
import { ProfileModelCatalog } from '../../../src/host/composition/profile-models.ts'
import { AcpClientConnection } from '../../../src/protocol/v1/connection.ts'
import type { AcpProbeResult } from '../../../src/protocol/v1/types.ts'
import { createAcpSidecar } from '../../../src/persistence/sidecar.ts'
import type { AcpSessionRuntimeOptions } from '../../../src/runtime/session/session-runtime.ts'
import { drain, ledgerFor, seam, user } from '../../support/profile-adapter.ts'
import { withSessionFacts } from '../../support/session-facts.ts'

type SelectOption = Extract<acp.SessionConfigOption, { type: 'select' }>
type SelectEntry = string | { readonly value: string; readonly name: string }

function selectOption(id: string, currentValue: string, values: readonly SelectEntry[]): SelectOption {
  return {
    id,
    name: id,
    category: id === 'model' ? 'model' : 'mode',
    type: 'select',
    currentValue,
    options: values.map((entry) => (typeof entry === 'string' ? { value: entry, name: entry } : entry)),
  }
}

const config = { name: 'OpenCode', command: 'opencode', args: ['acp'], env: {} }
const subprocess = { ok: true as const, seam: undefined as never }

const fallbackOptions: readonly acp.SessionConfigOption[] = [
  selectOption('model', 'opencode/muse-ember-1.1-free', [
    'opencode/muse-ember-1.1-free',
    'opencode/claude-opus-5-6',
  ]),
]
const goOptions: readonly acp.SessionConfigOption[] = [
  selectOption('model', 'opencode-go/deepseek-v4.1-flash', [
    { value: 'opencode-go/deepseek-v4.1-flash', name: 'DeepSeek V4.1 Flash' },
    { value: 'opencode-go/muse-ember-1.1', name: 'Muse Ember 1.1' },
  ]),
]

function probeResult(configOptions: readonly acp.SessionConfigOption[]): AcpProbeResult {
  return {
    sessionId: 'probe-session',
    cleanup: { close: 'not-advertised', delete: 'not-advertised' },
    agentInfo: { name: 'OpenCode', version: '2.6.6' },
    agentCapabilities: {},
    protocolVersion: 1,
    authMethods: [],
    modes: undefined,
    configOptions: [...configOptions],
    stderrTail: [],
  }
}

afterEach(() => vi.restoreAllMocks())

function adapter(agents: () => ReadonlyMap<string, typeof config> = () => new Map([['acp-opencode', config]])) {
  return new AcpStubAdapter({ agents, subprocess })
}

function catalogFor(stub: AcpStubAdapter, readConfig: () => typeof config = () => config, onModelsChanged = vi.fn()) {
  const catalog = new ProfileModelCatalog(
    'opencode',
    readConfig,
    () => stub,
    () => 'en',
    () => undefined,
    (profile) => profile.command,
    onModelsChanged,
  )
  return { catalog, onModelsChanged }
}

describe('live workspace catalog observation', () => {
  it('replaces the temp-directory fallback catalog with the models a real workspace session advertised', async () => {
    // The disposable probe in os.tmpdir() only sees the bundled opencode provider.
    const probe = vi.spyOn(AcpClientConnection, 'probe').mockResolvedValue(probeResult(fallbackOptions))
    const stub = adapter()

    expect((await stub.listModels('acp-opencode')).map((model) => model.id)).toEqual([
      'opencode/muse-ember-1.1-free',
      'opencode/claude-opus-5-6',
    ])
    expect(probe).toHaveBeenCalledTimes(1)

    // session/new (or config_option_update) from the real default-workspace session.
    expect(stub.observeLiveCatalog('acp-opencode', goOptions)).toBe(true)
    expect((await stub.listModels('acp-opencode')).map((model) => model.id)).toEqual([
      'opencode-go/deepseek-v4.1-flash',
      'opencode-go/muse-ember-1.1',
    ])
    // Observed catalog is served without spawning another probe, and does not mix in opencode/* routes.
    expect(probe).toHaveBeenCalledTimes(1)
    expect(stub.configOptions('acp-opencode')?.find((option) => option.id === 'model')?.currentValue).toBe(
      'opencode-go/deepseek-v4.1-flash',
    )
  })

  it('keeps the probe result when an observation has no explicit model selector', async () => {
    vi.spyOn(AcpClientConnection, 'probe').mockResolvedValue(probeResult(fallbackOptions))
    const stub = adapter()
    await stub.listModels('acp-opencode')

    expect(stub.observeLiveCatalog('acp-opencode', [])).toBe(false)
    expect(stub.observeLiveCatalog('acp-opencode', undefined)).toBe(false)
    expect(stub.observeLiveCatalog('acp-opencode', [selectOption('mode', 'build', ['plan', 'build'])])).toBe(false)
    expect(
      stub.observeLiveCatalog('acp-opencode', [selectOption('model', 'opencode/muse-ember-1.1-free', [])]),
    ).toBe(false)
    expect((await stub.listModels('acp-opencode')).map((model) => model.id)).toEqual([
      'opencode/muse-ember-1.1-free',
      'opencode/claude-opus-5-6',
    ])
  })

  it('keeps the live observation across a picker re-check, ignores unknown providers, and clears it on close', async () => {
    const probe = vi.spyOn(AcpClientConnection, 'probe').mockResolvedValue(probeResult(fallbackOptions))
    const stub = adapter()
    await stub.listModels('acp-opencode')
    expect(stub.observeLiveCatalog('acp-opencode', goOptions)).toBe(true)
    expect(stub.observeLiveCatalog('acp-unknown', goOptions)).toBe(false)

    // An explicit health re-check clears the temp-directory probe cache, not
    // the real workspace catalog the live session already advertised.
    stub.invalidateProbe('acp-opencode')
    expect((await stub.listModels('acp-opencode')).map((model) => model.id)).toEqual([
      'opencode-go/deepseek-v4.1-flash',
      'opencode-go/muse-ember-1.1',
    ])
    expect(probe).toHaveBeenCalledTimes(1)
    expect(stub.configOptions('acp-opencode')?.find((option) => option.id === 'model')?.currentValue).toBe(
      'opencode-go/deepseek-v4.1-flash',
    )

    await stub.close()
    expect(stub.configOptions('acp-opencode')).toBeUndefined()
  })

  it('does not let an observation from another profile configuration replace the current probe catalog', async () => {
    vi.spyOn(AcpClientConnection, 'probe').mockResolvedValue(probeResult(fallbackOptions))
    const stub = adapter()
    const { catalog } = catalogFor(stub)
    expect((await catalog.listModels('acp-opencode')).map((model) => model.id)).toEqual([
      'opencode/muse-ember-1.1-free',
      'opencode/claude-opus-5-6',
    ])

    const otherProfile = { ...config, command: 'other-opencode' }
    expect(catalog.observeLiveCatalog('acp-opencode', goOptions, otherProfile)).toBe(false)
    expect((await catalog.listModels('acp-opencode')).map((model) => model.id)).toEqual([
      'opencode/muse-ember-1.1-free',
      'opencode/claude-opus-5-6',
    ])

    // A matching profile generation still adopts the live workspace models.
    expect(catalog.observeLiveCatalog('acp-opencode', goOptions, config)).toBe(true)
    expect((await catalog.listModels('acp-opencode')).map((model) => model.id)).toEqual([
      'opencode-go/deepseek-v4.1-flash',
      'opencode-go/muse-ember-1.1',
    ])
  })

  it('invalidates a live observation when the provider config changes and probes the new profile', async () => {
    // The disposable probe in os.tmpdir() only sees the bundled opencode provider.
    let current = config
    const probe = vi.spyOn(AcpClientConnection, 'probe').mockResolvedValue(probeResult(fallbackOptions))
    const stub = adapter(() => new Map([['acp-opencode', current]]))
    await stub.listModels('acp-opencode')
    expect(stub.observeLiveCatalog('acp-opencode', goOptions)).toBe(true)
    expect((await stub.listModels('acp-opencode')).map((model) => model.id)).toEqual([
      'opencode-go/deepseek-v4.1-flash',
      'opencode-go/muse-ember-1.1',
    ])

    // Switching the saved profile to another launch configuration must not
    // serve the previous workspace observation under the new config hash.
    current = { ...config, env: { OPENCODE_PROFILE: 'other' } }
    expect((await stub.listModels('acp-opencode')).map((model) => model.id)).toEqual([
      'opencode/muse-ember-1.1-free',
      'opencode/claude-opus-5-6',
    ])
    expect(probe).toHaveBeenCalledTimes(2)
  })

  it('notifies the profile catalog discovery listeners and resolves the observed Go model', async () => {
    vi.spyOn(AcpClientConnection, 'probe').mockResolvedValue(probeResult(fallbackOptions))
    const stub = adapter()
    const { catalog, onModelsChanged } = catalogFor(stub)
    const listener = vi.fn()
    catalog.subscribeDiscoveryChanges(listener)

    expect(catalog.observeLiveCatalog('acp-opencode', goOptions, config)).toBe(true)
    expect(listener).toHaveBeenCalledTimes(1)
    expect(onModelsChanged).toHaveBeenCalledWith('acp-opencode')
    expect((await catalog.listModels('acp-opencode')).map((model) => model.id)).toEqual([
      'opencode-go/deepseek-v4.1-flash',
      'opencode-go/muse-ember-1.1',
    ])
    const resolved = await catalog.resolveModel('acp-opencode', 'opencode-go/deepseek-v4.1-flash')
    expect(resolved).toMatchObject({
      provider: 'acp-opencode',
      id: 'opencode-go/deepseek-v4.1-flash',
      name: 'DeepSeek V4.1 Flash',
    })
  })

  it('resolves observed models without waiting on an in-flight probe for the old catalog', async () => {
    const deferred = Promise.withResolvers<AcpProbeResult>()
    const { cleanup: _cleanup, ...partial } = probeResult(fallbackOptions)
    const probe = vi.spyOn(AcpClientConnection, 'probe').mockImplementation(async (_request, options) => {
      options?.onModelCatalog?.({ ...partial, modelConfigOptions: {} })
      return await deferred.promise
    })
    const stub = adapter()
    try {
      const listing = stub.listModels('acp-opencode')
      expect((await listing).map((model) => model.id)).toEqual([
        'opencode/muse-ember-1.1-free',
        'opencode/claude-opus-5-6',
      ])
      stub.preferModel('acp-opencode', 'opencode-go/deepseek-v4.1-flash')
      expect(stub.observeLiveCatalog('acp-opencode', goOptions)).toBe(true)
      await expect(
        stub.waitForModel('acp-opencode', 'opencode-go/deepseek-v4.1-flash', true),
      ).resolves.toBeUndefined()
      expect((await stub.listModels('acp-opencode')).map((model) => model.id)).toEqual([
        'opencode-go/deepseek-v4.1-flash',
        'opencode-go/muse-ember-1.1',
      ])
      expect(probe).toHaveBeenCalledTimes(1)
    } finally {
      deferred.resolve(probeResult(fallbackOptions))
      await setImmediate()
      await stub.close()
    }
  })
})

describe('profile adapter live catalog wiring', () => {
  it('serves the workspace catalog after a live session starts and after config_option_update', async () => {
    vi.spyOn(AcpClientConnection, 'probe').mockResolvedValue(probeResult(fallbackOptions))
    const stub = adapter()
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'dsh-acp-live-catalog-'))
    const sidecar = createAcpSidecar({ root })
    const message = user('hello')
    const session = withSessionFacts({
      header: { cwd: os.tmpdir() },
      inheritedEventCount: 0,
      snapshotEvents: () => [
        { type: 'step/start', seq: 1, data: { turn: 1, step: 0 } },
        { type: 'user/message', seq: 2, data: message },
      ],
    })
    let notify: NonNullable<AcpSessionRuntimeOptions['onSessionUpdate']> = () => undefined
    let runtimeOptions: readonly acp.SessionConfigOption[] | undefined = fallbackOptions
    const runtime: AcpProfileRuntime = {
      get acpSessionId() {
        return 'remote-session'
      },
      get configOptions() {
        return runtimeOptions
      },
      get agentInfo() {
        return { name: 'OpenCode', version: '2.6.6' }
      },
      get agentCapabilities() {
        return { loadSession: true }
      },
      get protocolVersion() {
        return 1
      },
      start: async () => {
        runtimeOptions = goOptions
      },
      close: async () => undefined,
      prompt: async () => ({ stopReason: 'end_turn' }),
    }
    const adapterInstance = new AcpProfileAdapter(
      'opencode',
      () => config,
      seam(),
      () => session,
      ledgerFor(sidecar),
      () => stub,
      (options) => {
        notify = options.onSessionUpdate ?? (() => undefined)
        return runtime
      },
      sidecar,
    )
    try {
      expect((await adapterInstance.listModels('acp-opencode')).map((model) => model.id)).toEqual([
        'opencode/muse-ember-1.1-free',
        'opencode/claude-opus-5-6',
      ])
      await drain(
        adapterInstance.stream(
          markAgentLoopRequest({
            provider: 'acp-opencode',
            model: 'opencode-go/deepseek-v4.1-flash',
            sessionId: 'live-catalog' as never,
            messages: [message],
          }),
        ),
      )
      expect((await adapterInstance.listModels('acp-opencode')).map((model) => model.id)).toEqual([
        'opencode-go/deepseek-v4.1-flash',
        'opencode-go/muse-ember-1.1',
      ])

      // A later live push (even after session/new returned a fallback catalog)
      // still replaces the observed catalog for the same config. The session
      // runtime applies the snapshot before forwarding the notification.
      runtimeOptions = fallbackOptions
      expect(stub.observeLiveCatalog('acp-opencode', fallbackOptions)).toBe(true)
      expect((await adapterInstance.listModels('acp-opencode')).map((model) => model.id)).toEqual([
        'opencode/muse-ember-1.1-free',
        'opencode/claude-opus-5-6',
      ])
      runtimeOptions = goOptions
      notify?.({
        sessionId: 'remote-session',
        update: { sessionUpdate: 'config_option_update', configOptions: [...goOptions] },
      })
      expect((await adapterInstance.listModels('acp-opencode')).map((model) => model.id)).toEqual([
        'opencode-go/deepseek-v4.1-flash',
        'opencode-go/muse-ember-1.1',
      ])
    } finally {
      await adapterInstance.close().catch(() => undefined)
      await sidecar.dispose().catch(() => undefined)
      fs.rmSync(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 })
    }
  })
})
