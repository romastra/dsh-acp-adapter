import { describe, expect, it, vi } from 'vitest'
import type * as acp from '@agentclientprotocol/sdk'
import { isOpenCodeQuestion } from '../../../src/agents/compatibility.ts'
import { openCodeQuestionFixture } from '../../fixtures/opencode-question.ts'
import {
  createAcpNativeElicitationHandler,
  type AcpNativeUserQuestionService,
} from '../../../src/domain/policy/elicitation.ts'
import type { AcpQuestionItem } from '../../../src/contract/permission-question.ts'

type Asked = { agent?: unknown; questions: readonly AcpQuestionItem[] }
const owner = { id: 'child' }

const delegatedError = (code: string) => Object.assign(new Error(code), { code })

function askCalls(service: { ask: { mock: { calls: unknown[][] } } }): Asked[] {
  return service.ask.mock.calls.map((call) => call[0] as Asked)
}

function openCodeRequest() {
  const { tool, request } = openCodeQuestionFixture()
  return { tool, request: request as acp.CreateElicitationRequest }
}

function handlerWith(delegated: AcpNativeUserQuestionService, native = vi.fn()) {
  const { tool, request } = openCodeRequest()
  const openCodeQuestion = isOpenCodeQuestion('OpenCode', request, tool)
  expect(openCodeQuestion).toBe(true)
  const handler = createAcpNativeElicitationHandler({
    userQuestions: { ask: native } as never,
    pairedQuestion: 'opencode',
    delegatedQuestions: delegated,
    getAgent: () => owner,
  })
  return { handler, request }
}

describe('delegated OpenCode question routing', () => {
  it('uses the orchestrator relay for a verified OpenCode question and maps the answer to ACP content', async () => {
    const native = vi.fn()
    const delegated = { ask: vi.fn(async () => ({ answers: [{ id: 'q0', selected: ['B'] }] })) }
    const { handler, request } = handlerWith(delegated as never, native)
    await expect(handler(request)).resolves.toEqual({ action: 'accept', content: { q0: 'B' } })
    expect(delegated.ask).toHaveBeenCalledOnce()
    expect(native).not.toHaveBeenCalled()
    const asked = askCalls(delegated)
    expect(asked).toHaveLength(1)
    expect(asked[0]!.agent).toEqual({ id: 'child' })
    expect(asked[0]!.questions).toHaveLength(1)
    expect(asked[0]!.questions[0]).toMatchObject({ id: 'q0', question: 'Plan' })
    expect(asked[0]!.questions[0]!.options?.map((option) => option.label)).toEqual(['A', 'B'])
  })

  it('maps an orchestrator custom answer to the OpenCode custom carrier', async () => {
    const delegated = { ask: vi.fn(async () => ({ answers: [{ id: 'q0', selected: [], custom: 'My plan' }] })) }
    const { handler, request } = handlerWith(delegated as never)
    await expect(handler(request)).resolves.toEqual({ action: 'accept', content: { q0_custom: 'My plan' } })
  })

  it('accepts both a selection and custom text on one OpenCode question', async () => {
    const delegated = { ask: vi.fn(async () => ({ answers: [{ id: 'q0', selected: ['A'], custom: 'Another plan' }] })) }
    const { handler, request } = handlerWith(delegated as never)
    await expect(handler(request)).resolves.toEqual({
      action: 'accept',
      content: { q0: 'A', q0_custom: 'Another plan' },
    })
  })

  it('keeps the native service for forms that are not a verified OpenCode question', async () => {
    const native = vi.fn(async () => ({ answers: [{ id: 'summary', selected: [], custom: 'kept' }] }))
    const delegated = { ask: vi.fn() }
    const handler = createAcpNativeElicitationHandler({
      userQuestions: { ask: native } as never,
      delegatedQuestions: delegated as never,
      getAgent: () => owner,
    })
    const request = {
      mode: 'form',
      message: 'Please provide the release settings.',
      requestedSchema: { type: 'object', properties: { summary: { type: 'string' } }, required: ['summary'] },
    } as unknown as acp.CreateElicitationRequest
    await expect(handler(request)).resolves.toEqual({ action: 'accept', content: { summary: 'kept' } })
    expect(native).toHaveBeenCalledOnce()
    expect(delegated.ask).not.toHaveBeenCalled()
  })

  it('reports the existing limitation when the relay refuses the managed child', async () => {
    const delegated = { ask: vi.fn(async () => Promise.reject(delegatedError('DELEGATED_CALLER'))) }
    const onUnavailable = vi.fn()
    const { tool, request: openCode } = openCodeRequest()
    const handler = createAcpNativeElicitationHandler({
      userQuestions: { ask: vi.fn() } as never,
      ...(isOpenCodeQuestion('OpenCode', openCode, tool) ? { pairedQuestion: 'opencode' as const } : {}),
      delegatedQuestions: delegated as never,
      getAgent: () => owner,
      onUnavailable,
    })
    await expect(handler(openCode)).resolves.toEqual({ action: 'cancel' })
    expect(onUnavailable).toHaveBeenCalledWith(expect.objectContaining({ code: 'ACP_DELEGATED_QUESTION_UNAVAILABLE' }))
  })

  it('reports an explicit orchestrator-unavailable reason without granting an answer', async () => {
    const delegated = {
      ask: vi.fn(async () => Promise.reject(delegatedError('ACP_DELEGATED_QUESTION_PARENT_UNAVAILABLE'))),
    }
    const onUnavailable = vi.fn()
    const { tool, request: openCode } = openCodeRequest()
    const handler = createAcpNativeElicitationHandler({
      userQuestions: { ask: vi.fn() } as never,
      ...(isOpenCodeQuestion('OpenCode', openCode, tool) ? { pairedQuestion: 'opencode' as const } : {}),
      delegatedQuestions: delegated as never,
      getAgent: () => owner,
      onUnavailable,
    })
    await expect(handler(openCode)).resolves.toEqual({ action: 'cancel' })
    expect(onUnavailable).toHaveBeenCalledWith({
      code: 'ACP_DELEGATED_QUESTION_PARENT_UNAVAILABLE',
      message: expect.stringContaining('orchestrator session'),
    })
  })

  it('keeps the delegated permission presenter for permission forms', async () => {
    const permission = vi.fn(async (request: { questions: readonly AcpQuestionItem[] }) => ({
      answers: [{ id: request.questions[0]!.id, selected: ['Allow once'] }],
    }))
    const nativeAsk = vi.fn()
    const delegated = { ask: vi.fn() }
    const handler = createAcpNativeElicitationHandler({
      userQuestions: { ask: nativeAsk } as never,
      permissionQuestions: { ask: permission } as never,
      delegatedQuestions: delegated as never,
      getAgent: () => owner,
      hostToolName: 'bash',
    })
    const request = {
      mode: 'form',
      message: 'Allow the dsh MCP server to run tool "bash"?',
      _meta: { codex_approval_kind: 'mcp_tool_call' },
      requestedSchema: {
        type: 'object',
        properties: {
          persist: {
            type: 'string',
            oneOf: [
              { const: 'once', title: 'Allow once' },
              { const: 'session', title: 'Allow for this session' },
            ],
          },
        },
        required: ['persist'],
      },
    } as unknown as acp.CreateElicitationRequest
    await expect(handler(request)).resolves.toEqual({ action: 'accept', content: { persist: 'once' } })
    expect(permission).toHaveBeenCalledOnce()
    expect(delegated.ask).not.toHaveBeenCalled()
  })
})
