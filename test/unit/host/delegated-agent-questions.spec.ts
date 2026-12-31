import { liveProjectionSnapshot } from '../../support/projections.ts'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { Context } from '@deepseek-ai/cordis'
import type { Agent } from '@deepseek-ai/dsh-agent'
import type { ToolDefinition } from '@deepseek-ai/dsh-tools'
import type { AcpQuestionItem } from '../../../src/contract/permission-question.ts'
import type { AcpNativeUserQuestionService } from '../../../src/domain/policy/elicitation.ts'
import {
  DelegatedAgentQuestions,
  DELEGATED_QUESTION_CALLER,
  DELEGATED_QUESTION_PARENT_UNAVAILABLE,
  DELEGATED_QUESTION_TOOL,
  installDelegatedAgentQuestions,
  validateDelegatedAnswers,
} from '../../../src/host/composition/delegated-agent-questions.ts'

const contexts: Context[] = []
afterEach(async () => {
  await Promise.all(contexts.splice(0).map((ctx) => ctx.fiber.dispose()))
})

const question: AcpQuestionItem = {
  id: 'q0',
  header: 'Optional',
  question: 'Which plan should we use?',
  options: [
    { label: 'A', description: 'Use plan A' },
    { label: 'B', description: 'Use plan B' },
  ],
}

const multiQuestion: AcpQuestionItem = {
  id: 'q0',
  header: 'Optional',
  question: 'Which plans should we use?',
  options: [{ label: 'A' }, { label: 'B' }],
  multiSelect: true,
}

type Delivery = { sender: string; target: string; text: string }

function fixture() {
  const ctx = new Context()
  contexts.push(ctx)
  const live = new Map<string, Agent>()
  const owners = new Map<string, Agent>()
  const facts = new Map<
    string,
    {
      subagent: { seq: number; mode: 'continuable' | 'one-shot'; label: string } | null
      acpExecution: { externalSubagent: boolean }
    }
  >()
  const agents = { get: (id: string) => live.get(id), list: () => [...live.values()] }
  const rootOf = (agent: Agent): Agent => {
    const visited = new Set<Agent>()
    let current = agent
    while (owners.has(current.id)) {
      if (visited.has(current)) throw new Error('UNAUTHORIZED')
      visited.add(current)
      current = owners.get(current.id)!
    }
    if (live.get(agent.id) !== agent || live.get(current.id) !== current) throw new Error('UNAUTHORIZED')
    return current
  }
  const deliveries: Delivery[] = []
  const sendMessage = vi.fn(
    async (sender: Agent, targetId: string, content: readonly { type: string; text?: string }[]) => {
      deliveries.push({ sender: sender.id, target: targetId, text: content.map((block) => block.text ?? '').join('') })
      return 'msg-id'
    },
  )
  ctx.provide('subagents', {
    rootOf,
    namesOf: (agent: Agent) => ({ self: agent.id }),
    listDescendants: async () =>
      [...live.values()]
        .filter((agent) => owners.has(agent.id))
        .map((agent) => ({
          kind: 'child',
          id: agent.id,
          parentId: owners.get(agent.id)?.id,
          mode: 'continuable',
          label: facts.get(agent.id)?.subagent?.label,
          activity: 'inactive',
          hasChildren: false,
        })),
    sendMessage,
  } as never)
  ctx.provide('agents', agents as never)
  ctx.provide('sessionProjections', {
    register: () => () => {},
    getProjections: (session: Agent['session']) => liveProjectionSnapshot(facts.get(session.id)),
  } as never)
  const add = (id: string, parent?: Agent, verified = true): Agent => {
    const scope = new Context()
    contexts.push(scope)
    const agent = {
      id,
      ctx: scope,
      status: parent === undefined ? 'idle' : 'running',
      options: { provider: parent ? 'acp-test' : 'native' },
      session: {
        id,
        header: { ...(parent ? { origin: 'subagent', parentSession: parent.id } : {}) },
        isOwnSeq: () => true,
      },
    } as unknown as Agent
    live.set(id, agent)
    if (parent) owners.set(id, parent)
    facts.set(id, {
      subagent: parent !== undefined && verified ? { seq: 1, mode: 'continuable', label: `Worker ${id}` } : null,
      acpExecution: { externalSubagent: false },
    })
    return agent
  }
  const root = add('root')
  const child = add('child', root)
  const native: AcpNativeUserQuestionService = {
    ask: vi.fn(async () => ({ answers: [{ id: 'q0', selected: ['native'] }] })),
  }
  const relay = new DelegatedAgentQuestions(ctx)
  return { ctx, live, owners, facts, agents, sendMessage, deliveries, root, child, add, native, relay }
}

function presenterOf(f: ReturnType<typeof fixture>, agent: Agent = f.child) {
  return f.relay.presenter({ getAgent: () => agent, native: f.native })
}

async function askUntilDelivered(
  presenter: AcpNativeUserQuestionService,
  agent: Agent,
  questions: readonly AcpQuestionItem[] = [question],
  signal?: AbortSignal,
) {
  const answer = presenter.ask({ agent, questions, ...(signal === undefined ? {} : { signal }) })
  const settled = answer.then(
    (value) => ({ kind: 'answer' as const, value }),
    (error: unknown) => ({ kind: 'error' as const, error }),
  )
  return { answer: settled }
}

async function waitFor(predicate: () => boolean, label: string): Promise<void> {
  for (let attempt = 0; attempt < 200; attempt++) {
    if (predicate()) return
    await new Promise((resolve) => setTimeout(resolve, 5))
  }
  throw new Error(`timed out waiting for ${label}`)
}

describe('delegated agent question relay', () => {
  it('delivers a managed child question to the root session and accepts one valid answer', async () => {
    const f = fixture()
    const pending = await askUntilDelivered(presenterOf(f), f.child)
    await waitFor(() => f.deliveries.length === 1, 'delivery')
    expect(f.sendMessage).toHaveBeenCalledOnce()
    expect(f.deliveries[0]!.sender).toBe('child')
    expect(f.deliveries[0]!.target).toBe('root')
    expect(f.deliveries[0]!.text).toContain('Which plan should we use?')
    expect(f.deliveries[0]!.text).toContain('Use plan A')
    expect(f.deliveries[0]!.text).toContain(DELEGATED_QUESTION_TOOL)
    const id = f.relay.pendingIds(f.root)[0]
    expect(id).toBeTypeOf('string')
    expect(f.deliveries[0]!.text).toContain(`Request ID: ${id}`)
    expect(f.relay.hasPendingFor(f.root)).toBe(true)
    expect(f.relay.hasPendingFor(f.child)).toBe(false)
    f.relay.answer(f.root, id!, [{ id: 'q0', selected: ['B'] }])
    await expect(pending.answer).resolves.toEqual({
      kind: 'answer',
      value: { answers: [{ id: 'q0', selected: ['B'] }] },
    })
    expect(f.relay.hasPendingFor(f.root)).toBe(false)
  })

  it('keeps the request open for a wrong caller, an invalid label and a duplicate answer', async () => {
    const f = fixture()
    const pending = await askUntilDelivered(presenterOf(f), f.child)
    await waitFor(() => f.relay.pendingIds(f.root).length === 1, 'pending request')
    const id = f.relay.pendingIds(f.root)[0]!
    expect(() => f.relay.answer(f.child, id, [{ id: 'q0', selected: ['A'] }])).toThrow(/another live session/)
    expect(() => f.relay.answer(f.root, id, [{ id: 'q0', selected: ['Z'] }])).toThrow(/not one of the offered labels/)
    expect(() => f.relay.answer(f.root, id, [{ id: 'q9', selected: ['A'] }])).toThrow(/Unknown question id/)
    expect(f.relay.hasPendingFor(f.root)).toBe(true)
    f.relay.answer(f.root, id, [{ id: 'q0', selected: ['A'] }])
    await expect(pending.answer).resolves.toMatchObject({ kind: 'answer' })
    expect(() => f.relay.answer(f.root, id, [{ id: 'q0', selected: ['A'] }])).toThrow(/already settled/)
    expect(f.relay.hasPendingFor(f.root)).toBe(false)
  })

  it('falls back to the native service for a root caller and delivers nothing', async () => {
    const f = fixture()
    const answer = await presenterOf(f, f.root).ask({ agent: f.root, questions: [question] })
    expect(answer).toEqual({ answers: [{ id: 'q0', selected: ['native'] }] })
    expect(f.native.ask).toHaveBeenCalledOnce()
    expect(f.sendMessage).not.toHaveBeenCalled()
  })

  it('refuses a child without a verified local subagent identity', async () => {
    const f = fixture()
    const unverified = f.add('unverified-child', f.root, false)
    const outcome = await askUntilDelivered(presenterOf(f, unverified), unverified)
    await expect(outcome.answer).resolves.toMatchObject({ kind: 'error' })
    const error = ((await outcome.answer) as { error: { code?: string } }).error
    expect(error.code).toBe(DELEGATED_QUESTION_CALLER)
    expect(f.sendMessage).not.toHaveBeenCalled()
  })

  it('reports an unavailable orchestrator instead of guessing when delivery fails', async () => {
    const f = fixture()
    f.sendMessage.mockRejectedValueOnce(new Error('tree changed'))
    const outcome = await askUntilDelivered(presenterOf(f), f.child)
    const error = ((await outcome.answer) as { error: { code?: string } }).error
    expect(error.code).toBe(DELEGATED_QUESTION_PARENT_UNAVAILABLE)
    expect(f.relay.hasPendingFor(f.root)).toBe(false)
  })

  it('cancels the ACP request on abort and rejects a late answer', async () => {
    const f = fixture()
    const controller = new AbortController()
    const pending = await askUntilDelivered(presenterOf(f), f.child, [question], controller.signal)
    await waitFor(() => f.relay.pendingIds(f.root).length === 1, 'pending request')
    const id = f.relay.pendingIds(f.root)[0]!
    controller.abort()
    await expect(pending.answer).resolves.toMatchObject({ kind: 'error' })
    expect(() => f.relay.answer(f.root, id, [{ id: 'q0', selected: ['A'] }])).toThrow(/already settled|Unknown/)
  })

  it('keeps same-shaped questions from two children independent', async () => {
    const f = fixture()
    const second = f.add('second-child', f.root)
    const first = await askUntilDelivered(presenterOf(f, f.child), f.child)
    const other = await askUntilDelivered(presenterOf(f, second), second)
    await waitFor(() => f.relay.pendingIds(f.root).length === 2, 'two pending requests')
    const ids = f.relay.pendingIds(f.root)
    expect(new Set(ids).size).toBe(2)
    expect(f.deliveries).toHaveLength(2)
    // Answer in reverse delivery order: each promise receives only its own answer.
    f.relay.answer(f.root, ids[1]!, [{ id: 'q0', selected: ['B'] }])
    await expect(other.answer).resolves.toMatchObject({
      kind: 'answer',
      value: { answers: [{ id: 'q0', selected: ['B'] }] },
    })
    expect(first.answer).not.toHaveProperty('value')
    f.relay.answer(f.root, ids[0]!, [{ id: 'q0', selected: ['A'] }])
    await expect(first.answer).resolves.toMatchObject({
      kind: 'answer',
      value: { answers: [{ id: 'q0', selected: ['A'] }] },
    })
  })

  it('accepts custom text and optional skips, and enforces single versus multiple selection', async () => {
    const f = fixture()
    const pending = await askUntilDelivered(presenterOf(f), f.child)
    await waitFor(() => f.relay.pendingIds(f.root).length === 1, 'pending request')
    const id = f.relay.pendingIds(f.root)[0]!
    expect(() => f.relay.answer(f.root, id, [{ id: 'q0', selected: ['A', 'B'] }])).toThrow(/at most one/)
    f.relay.answer(f.root, id, [{ id: 'q0', selected: [], custom: 'My plan' }])
    await expect(pending.answer).resolves.toMatchObject({
      kind: 'answer',
      value: { answers: [{ id: 'q0', selected: [], custom: 'My plan' }] },
    })

    const multi = fixture()
    const multiPending = await askUntilDelivered(presenterOf(multi), multi.child, [multiQuestion])
    await waitFor(() => multi.relay.pendingIds(multi.root).length === 1, 'multi pending request')
    const multiId = multi.relay.pendingIds(multi.root)[0]!
    multi.relay.answer(multi.root, multiId, [{ id: 'q0', selected: ['A', 'B'] }])
    await expect(multiPending.answer).resolves.toMatchObject({
      kind: 'answer',
      value: { answers: [{ id: 'q0', selected: ['A', 'B'] }] },
    })
  })

  it('validates answers without touching the pending request', () => {
    expect(validateDelegatedAnswers([question], [{ id: 'q0', selected: ['A'] }])).toEqual([
      { id: 'q0', selected: ['A'] },
    ])
    expect(validateDelegatedAnswers([question], [])).toMatch(/non-empty/)
    expect(validateDelegatedAnswers([question], [{ id: 'q0', selected: ['A'], custom: 'x' }])).toEqual([
      { id: 'q0', selected: ['A'], custom: 'x' },
    ])
  })
})

describe('delegated agent question tool', () => {
  it('registers one answer tool that stays callable and accepts exactly the pending request', async () => {
    const f = fixture()
    const registrations: ToolDefinition[] = []
    f.ctx.provide('tools', {
      register: (definition: ToolDefinition) => {
        registrations.push(definition)
        return () => {}
      },
    } as never)
    const relay = installDelegatedAgentQuestions(f.ctx)
    await waitFor(() => registrations.length > 0, 'tool registration')
    expect(relay).toBeInstanceOf(DelegatedAgentQuestions)
    const registered = registrations.find((row) => row.name === DELEGATED_QUESTION_TOOL)
    expect(registered).toBeDefined()
    expect(registered!.host).toBe('independent')
    // The catalog entry exists before a question arrives, so an orchestrator
    // can call it from the request that was already in flight. With no pending
    // request for the caller it fails without side effects.
    await expect(
      registered!.execute({ request_id: 'missing', answers: [{ id: 'q0', selected: ['B'] }] }, {
        agent: f.root,
        signal: new AbortController().signal,
      } as never),
    ).rejects.toThrow(/No OpenCode question is waiting/)
    const pending = relay.presenter({ getAgent: () => f.child, native: f.native }).ask({
      agent: f.child,
      questions: [question],
    })
    await waitFor(() => relay.pendingIds(f.root).length === 1, 'pending request')
    const id = relay.pendingIds(f.root)[0]!
    const value = await registered!.execute({ request_id: id, answers: [{ id: 'q0', selected: ['B'] }] }, {
      agent: f.root,
      signal: new AbortController().signal,
    } as never)
    expect(value).toEqual({ status: 'accepted', request_id: id })
    await expect(pending).resolves.toMatchObject({ answers: [{ id: 'q0', selected: ['B'] }] })
    expect(relay.hasPendingFor(f.root)).toBe(false)
    await expect(
      registered!.execute({ request_id: id, answers: [{ id: 'q0', selected: ['B'] }] }, {
        agent: f.root,
        signal: new AbortController().signal,
      } as never),
    ).rejects.toThrow(/No OpenCode question is waiting/)
  })
})
