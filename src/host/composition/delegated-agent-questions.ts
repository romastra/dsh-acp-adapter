/** Route a verified OpenCode `question` from a managed ACP subagent to its
 * orchestrator, and accept exactly one validated answer per live request.
 *
 * DSH's native question service deliberately rejects owned subagent callers, so
 * an ordinary child question would be cancelled. This relay keeps the original
 * ACP elicitation open, delivers the question into the main agent's model
 * context through the native subagent message transport, and exposes one narrow
 * tool that resolves the pending request by its opaque ID. Permission forms and
 * every other Agent or session keep the original native behavior.
 */
import { randomUUID } from 'node:crypto'
import type { Context } from '@deepseek-ai/cordis'
import type { Agent } from '@deepseek-ai/dsh-agent'
import type { ContentBlock } from '@deepseek-ai/dsh-llm'
import type { SessionId } from '@deepseek-ai/dsh-session/types'
import { defineTool } from '@deepseek-ai/dsh-tools'
import type { AcpQuestionItem } from '../../contract/permission-question.ts'
import type { AcpNativeUserQuestionService } from '../../domain/policy/elicitation.ts'
import { captureSubagentTree, localSubagentIdentity, subagentPaths } from '../subagent/tree.ts'

/** Name of the narrow answer operation exposed to the orchestrator. */
export const DELEGATED_QUESTION_TOOL = 'answer_acp_question'

export const DELEGATED_QUESTION_ASK_ABORTED = 'ASK_ABORTED'
export const DELEGATED_QUESTION_CALLER = 'DELEGATED_CALLER'
export const DELEGATED_QUESTION_PARENT_UNAVAILABLE = 'ACP_DELEGATED_QUESTION_PARENT_UNAVAILABLE'

type DelegatedQuestionCode =
  | typeof DELEGATED_QUESTION_ASK_ABORTED
  | typeof DELEGATED_QUESTION_CALLER
  | typeof DELEGATED_QUESTION_PARENT_UNAVAILABLE

/** A host interaction limitation, never a user rejection. */
export class DelegatedQuestionError extends Error {
  constructor(readonly code: DelegatedQuestionCode) {
    super(`ACP delegated question unavailable: ${code}`)
    this.name = 'DelegatedQuestionError'
  }
}

type QuestionRequest = Parameters<AcpNativeUserQuestionService['ask']>[0]
export type DelegatedQuestionAnswer = Awaited<ReturnType<AcpNativeUserQuestionService['ask']>>
type AnswerItem = DelegatedQuestionAnswer['answers'][number]

export interface DelegatedAnswerInput {
  readonly id: string
  readonly selected?: readonly string[]
  readonly custom?: string
}

interface PendingQuestion {
  readonly id: string
  readonly child: Agent
  readonly root: Agent
  readonly questions: readonly AcpQuestionItem[]
  readonly settle: (outcome: { answer: DelegatedQuestionAnswer } | { error: unknown }) => void
}

export interface DelegatedQuestionPresentation {
  /** The managed child whose ACP request is waiting for this answer. */
  readonly getAgent: () => unknown
  /** Native service used unchanged for callers that are not owned children. */
  readonly native: AcpNativeUserQuestionService
}

export interface DelegatedQuestionRelayOptions {
  readonly log?: (message: string) => void
}

const OPTIONAL_HEADERS = new Set(['Optional', '可选'])

function textAnswer(question: AcpQuestionItem, index: number): string {
  const lines: string[] = []
  const title = question.header === undefined || OPTIONAL_HEADERS.has(question.header) ? '' : question.header
  lines.push(
    title.length === 0
      ? `Question ${index + 1} (id ${question.id}): ${question.question}`
      : `Question ${index + 1} (id ${question.id}) — ${title}: ${question.question}`,
  )
  if (question.detail !== undefined && question.detail.length > 0) lines.push(question.detail)
  if (question.options !== undefined && question.options.length > 0) {
    lines.push('Options:')
    for (const option of question.options)
      lines.push(`- ${option.label}${option.description === undefined ? '' : ` — ${option.description}`}`)
  }
  if (question.multiSelect === true) lines.push('Selection: multiple labels allowed.')
  if (question.header !== undefined && OPTIONAL_HEADERS.has(question.header)) lines.push('This question is optional.')
  return lines.join('\n')
}

function instructionText(id: string, questions: readonly AcpQuestionItem[]): string {
  const field = questions.length === 1 && questions[0] !== undefined ? questions[0].id : 'q0'
  return [
    'Answer this request from your own context when the expected answer is already known.',
    `Call the tool ${DELEGATED_QUESTION_TOOL} with request_id "${id}" and answers, for example:`,
    JSON.stringify({ request_id: id, answers: [{ id: field, selected: ['<exact option label>'] }] }),
    'Use the custom field for free text. Provide one entry per question you answer and use the exact option labels shown above.',
    'If only the workspace owner can decide, ask them in this conversation first, then answer the same request with their decision. Do not guess.',
    'A delivery of this message is not an answer: the OpenCode call stays open until the answer tool succeeds. Do not use this tool for ACP permission requests.',
  ].join('\n')
}

function questionMessage(
  id: string,
  childName: string,
  childSession: string,
  questions: readonly AcpQuestionItem[],
): ContentBlock[] {
  const body = questions.map(textAnswer).join('\n\n')
  const text = [
    `OpenCode subagent ${childName} (session ${childSession}) is waiting for an answer before it can continue.`,
    `Request ID: ${id}`,
    '',
    body,
    '',
    instructionText(id, questions),
  ].join('\n')
  return [{ type: 'text', text }]
}

function shortSessionId(id: string): string {
  return id.length <= 8 ? id : id.slice(0, 8)
}

/** Validate one orchestrator answer against the presented question shape. */
export function validateDelegatedAnswers(
  questions: readonly AcpQuestionItem[],
  input: unknown,
): readonly AnswerItem[] | string {
  if (!Array.isArray(input) || input.length === 0) return 'Answers must be a non-empty array.'
  const byId = new Map(questions.map((question) => [question.id, question]))
  const seen = new Set<string>()
  const out: AnswerItem[] = []
  for (const entry of input) {
    if (typeof entry !== 'object' || entry === null || Array.isArray(entry)) return 'Each answer must be an object.'
    const record = entry as Record<string, unknown>
    const id = record['id']
    if (typeof id !== 'string') return 'Each answer needs a string id.'
    const question = byId.get(id)
    if (question === undefined) return `Unknown question id: ${id}.`
    if (seen.has(id)) return `Duplicate answer for question id: ${id}.`
    seen.add(id)
    const selectedRaw = record['selected']
    const customRaw = record['custom']
    if (
      selectedRaw !== undefined &&
      (!Array.isArray(selectedRaw) || !selectedRaw.every((value) => typeof value === 'string'))
    )
      return `Question ${id}: selected must be an array of labels.`
    if (customRaw !== undefined && typeof customRaw !== 'string') return `Question ${id}: custom must be a string.`
    const selected = (selectedRaw ?? []) as string[]
    const custom = typeof customRaw === 'string' && customRaw.trim().length > 0 ? customRaw.trim() : undefined
    if (selected.length === 0 && custom === undefined) {
      if (question.header === undefined || !OPTIONAL_HEADERS.has(question.header))
        return `Question ${id} needs a selected label or a custom answer.`
      continue
    }
    if (question.multiSelect !== true && selected.length > 1)
      return `Question ${id} accepts at most one selected label.`
    const labels = question.options?.map((option) => option.label) ?? []
    if (labels.length > 0) {
      for (const label of selected)
        if (!labels.includes(label)) return `Question ${id}: "${label}" is not one of the offered labels.`
    }
    out.push({ id, selected, ...(custom === undefined ? {} : { custom }) })
  }
  return out
}

/**
 * Host-owned relay for one managed child's OpenCode question. It performs the
 * same live-identity and subagent-tree checks as delegated permission
 * presentation, but delivers the question as a native subagent message to the
 * tree root and completes the original ACP request from the orchestrator's
 * answer instead of waiting for a human question card.
 */
export class DelegatedAgentQuestions {
  private readonly pending = new Map<string, PendingQuestion>()
  private readonly pendingByRoot = new Map<string, Set<string>>()

  constructor(
    private readonly ctx: Context,
    private readonly options: DelegatedQuestionRelayOptions = {},
  ) {}

  /** Wrap the native service with routing for exactly one presenter binding. */
  presenter(presentation: DelegatedQuestionPresentation): AcpNativeUserQuestionService {
    return { ask: (request) => this.ask(presentation, request) }
  }

  /** Whether this exact live agent currently owns a question waiting for an answer. */
  hasPendingFor(agent: Agent | undefined): boolean {
    if (agent === undefined) return false
    const ids = this.pendingByRoot.get(agent.id)
    if (ids === undefined || ids.size === 0) return false
    for (const id of ids) {
      const pending = this.pending.get(id)
      if (pending !== undefined && pending.root === agent) return true
    }
    return false
  }

  /** Pending request IDs for one root; used by diagnostics and tests. */
  pendingIds(root: Agent): readonly string[] {
    const ids = this.pendingByRoot.get(root.id)
    if (ids === undefined) return []
    return [...ids].filter((id) => this.pending.get(id)?.root === root)
  }

  /** Settle one pending request; the caller must be its exact live root agent. */
  answer(caller: Agent | undefined, requestId: string, input: unknown): DelegatedQuestionAnswer {
    const pending = this.pending.get(requestId)
    if (pending === undefined) throw new Error(`Unknown or already settled ACP question request: ${requestId}`)
    const agents = this.ctx.get('agents', false)
    if (
      agents === undefined ||
      caller === undefined ||
      caller.id !== pending.root.id ||
      agents.get(pending.root.id) !== pending.root
    )
      throw new Error(`ACP question request ${requestId} belongs to another live session.`)
    const answers = validateDelegatedAnswers(pending.questions, input)
    if (typeof answers === 'string') throw new Error(answers)
    this.settle(pending, { answer: { answers } })
    return { answers }
  }

  /** Abort every pending request; used on Host shutdown and plugin unload. */
  close(): void {
    for (const pending of [...this.pending.values()])
      this.settle(pending, { error: new DelegatedQuestionError(DELEGATED_QUESTION_ASK_ABORTED) })
  }

  private settle(pending: PendingQuestion, outcome: { answer: DelegatedQuestionAnswer } | { error: unknown }): void {
    if (this.pending.get(pending.id) !== pending) return
    this.pending.delete(pending.id)
    const ids = this.pendingByRoot.get(pending.root.id)
    ids?.delete(pending.id)
    if (ids !== undefined && ids.size === 0) this.pendingByRoot.delete(pending.root.id)
    pending.settle(outcome)
  }

  private async ask(
    presentation: DelegatedQuestionPresentation,
    request: QuestionRequest,
  ): Promise<DelegatedQuestionAnswer> {
    const agents = this.ctx.get('agents', false)
    const subagents = this.ctx.get('subagents', false)
    const candidate = presentation.getAgent()
    if (agents === undefined || candidate === undefined || request.agent !== candidate)
      throw new DelegatedQuestionError(DELEGATED_QUESTION_ASK_ABORTED)
    const child = candidate as Agent
    if (agents.get(child.id) !== child) throw new DelegatedQuestionError(DELEGATED_QUESTION_ASK_ABORTED)
    if (request.signal?.aborted) throw new DelegatedQuestionError(DELEGATED_QUESTION_ASK_ABORTED)
    const tree = captureSubagentTree(this.ctx, child)
    if (tree === undefined) {
      // Keep the original behavior for callers that are not owned subagents.
      if (subagents === undefined && child.session.header.origin !== 'subagent') return presentation.native.ask(request)
      throw new DelegatedQuestionError(DELEGATED_QUESTION_CALLER)
    }
    if (tree.root === child) return presentation.native.ask(request)
    if (localSubagentIdentity(this.ctx, child) === undefined)
      throw new DelegatedQuestionError(DELEGATED_QUESTION_CALLER)
    const root = tree.root
    const rows = await tree.descendants(request.signal)
    const path = subagentPaths(this.ctx, root.id, rows)(child.id)
    if (path === undefined) throw new DelegatedQuestionError(DELEGATED_QUESTION_CALLER)
    if (subagents === undefined || agents.get(root.id) !== root)
      throw new DelegatedQuestionError(DELEGATED_QUESTION_PARENT_UNAVAILABLE)
    const current = (): boolean =>
      agents.get(child.id) === child && agents.get(root.id) === root && tree.current() === true
    if (!current()) throw new DelegatedQuestionError(DELEGATED_QUESTION_ASK_ABORTED)

    const id = randomUUID()
    const lifetime = new AbortController()
    const signal = request.signal === undefined ? lifetime.signal : AbortSignal.any([request.signal, lifetime.signal])
    const delivered = Promise.withResolvers<DelegatedQuestionAnswer>()
    const pending: PendingQuestion = {
      id,
      child,
      root,
      questions: request.questions,
      settle: (outcome) => {
        if ('answer' in outcome) delivered.resolve(outcome.answer)
        else delivered.reject(outcome.error)
      },
    }
    const abort = (): void =>
      this.settle(pending, { error: new DelegatedQuestionError(DELEGATED_QUESTION_ASK_ABORTED) })
    signal.addEventListener('abort', abort, { once: true })
    this.pending.set(id, pending)
    const ids = this.pendingByRoot.get(root.id) ?? new Set<string>()
    ids.add(id)
    this.pendingByRoot.set(root.id, ids)
    const releases: (() => unknown)[] = []
    releases.push(
      this.ctx.effect(
        () => async () => {
          lifetime.abort()
          this.settle(pending, { error: new DelegatedQuestionError(DELEGATED_QUESTION_ASK_ABORTED) })
          await delivered.promise.catch(() => undefined)
        },
        'dsh-acp: delegated agent question relay',
      ),
    )
    for (const owner of new Set([child, root].map((agent) => agent.ctx)))
      releases.push(
        owner.effect(
          () => async () => {
            lifetime.abort()
          },
          'dsh-acp: delegated agent question lifetime',
        ),
      )
    releases.push(
      this.ctx.on(
        'agent/disposed',
        ({ agent }) => {
          if (agent === child || agent === root) lifetime.abort()
        },
        { global: true },
      ),
    )
    try {
      if (signal.aborted || !current()) throw new DelegatedQuestionError(DELEGATED_QUESTION_ASK_ABORTED)
      const name = path[path.length - 1]?.name ?? shortSessionId(child.id)
      const content = questionMessage(id, name, shortSessionId(child.id), request.questions)
      try {
        await subagents.sendMessage(child, root.id as SessionId, content, { signal })
      } catch (error: unknown) {
        if (signal.aborted) throw new DelegatedQuestionError(DELEGATED_QUESTION_ASK_ABORTED)
        this.options.log?.(
          `dsh-acp delegated question delivery failed: ${error instanceof Error ? error.message : String(error)}`,
        )
        throw new DelegatedQuestionError(DELEGATED_QUESTION_PARENT_UNAVAILABLE)
      }
      if (signal.aborted) throw new DelegatedQuestionError(DELEGATED_QUESTION_ASK_ABORTED)
      return await delivered.promise
    } finally {
      signal.removeEventListener('abort', abort)
      this.settle(pending, { error: new DelegatedQuestionError(DELEGATED_QUESTION_ASK_ABORTED) })
      await Promise.allSettled(releases.map((release) => release()))
    }
  }
}

/**
 * Install one Host-owned relay and the narrow answer tool. The tool stays in the
 * native catalog for every session: an orchestrator must be able to call it from
 * its first request, because a question can arrive while a turn is already
 * running and a conditionally registered tool is not reliably callable then.
 * Calls without a pending request for the caller fail without side effects.
 */
export function installDelegatedAgentQuestions(
  ctx: Context,
  options: DelegatedQuestionRelayOptions = {},
): DelegatedAgentQuestions {
  const relay = new DelegatedAgentQuestions(ctx, options)
  ctx.inject(['agents', 'tools'], (scope) => {
    const tool = defineTool({
      name: DELEGATED_QUESTION_TOOL,
      host: 'independent',
      description:
        'Answer a pending question that a managed OpenCode subagent asked through DSH. Call it only with the opaque request ID delivered in that question message, and use the exact option labels that message presented. A normal chat message to the subagent does not resolve the waiting request. Without a pending request for this session it fails and changes nothing, so ignore it otherwise.',
      parameters: {
        request_id: {
          type: 'string',
          required: true,
          description: 'Opaque request ID from the delivered child question.',
        },
        answers: {
          type: 'array',
          required: true,
          description: 'One entry per answered question in the delivered request.',
          items: {
            type: 'object',
            additionalProperties: false,
            properties: {
              id: { type: 'string', required: true, description: 'Question field id from the delivered message.' },
              selected: {
                type: 'array',
                items: { type: 'string' },
                description: 'Exact option labels offered for that question.',
              },
              custom: { type: 'string', description: 'Free-text answer when the question allows one.' },
            },
          },
        },
      },
      output: {
        schema: {
          type: 'object',
          additionalProperties: false,
          properties: {
            status: { type: 'string', required: true },
            request_id: { type: 'string', required: true },
          },
        },
        render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }],
      },
      async execute(args, exec) {
        const input = args as { request_id: string; answers: readonly DelegatedAnswerInput[] }
        if (!relay.hasPendingFor(exec.agent))
          throw new Error(`No OpenCode question is waiting for an answer; ${DELEGATED_QUESTION_TOOL} changed nothing.`)
        relay.answer(exec.agent, input.request_id, input.answers)
        return { status: 'accepted', request_id: input.request_id }
      },
    })
    scope.tools.register(tool)
  })
  ctx.effect(() => async () => relay.close(), 'dsh-acp: close delegated agent question relay')
  return relay
}
