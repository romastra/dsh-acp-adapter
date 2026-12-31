import { afterEach, expect, it, vi } from 'vitest'
import { isOpenCodeQuestion } from '../../../src/agents/compatibility.ts'
import { createAcpNativeElicitationHandler } from '../../../src/domain/policy/elicitation.ts'
import { AcpSessionRuntime } from '../../../src/runtime/session/session-runtime.ts'
import { sharedTestSubprocess } from '../../fixtures/subprocess-seam-testing.ts'
import { openCodeQuestionFixture } from '../../fixtures/opencode-question.ts'

const cleanups: Array<() => Promise<unknown>> = []
afterEach(async () => {
  for (const cleanup of cleanups.splice(0).reverse()) await cleanup()
})

it('returns the orchestrator answer into the same pending OpenCode question call and lets the same turn finish', async () => {
  const { tool, request } = openCodeQuestionFixture()
  const owner = { id: 'child-session' }
  const answer = Promise.withResolvers<{ answers: { id: string; selected: string[]; custom?: string }[] }>()
  const delegated = vi.fn(async () => await answer.promise)
  const native = vi.fn()
  const received: string[] = []
  const asked: unknown[] = []
  // This peer reports the actual RPC response to the awaiting `elicitation/create`,
  // so the assertion observes the wire answer, not the local handler's return value.
  const script = String.raw`
    let buffer = '', promptId;
    const send = value => process.stdout.write(JSON.stringify(value) + '\n');
    const { tool, request } = ${JSON.stringify({ tool, request })};
    const update = fields => send({jsonrpc:'2.0',method:'session/update',params:{sessionId:request.sessionId,update:fields}});
    process.stdin.on('data', chunk => {
      buffer += chunk;
      let end;
      while ((end = buffer.indexOf('\n')) >= 0) {
        const line = buffer.slice(0, end); buffer = buffer.slice(end + 1);
        if (!line.trim()) continue;
        const message = JSON.parse(line);
        if (message.method === 'initialize') send({jsonrpc:'2.0',id:message.id,result:{protocolVersion:1,agentCapabilities:{},agentInfo:{name:'OpenCode',version:'2.3.2'}}});
        else if (message.method === 'session/new') send({jsonrpc:'2.0',id:message.id,result:{sessionId:request.sessionId}});
        else if (message.method === 'session/prompt') {
          promptId = message.id;
          update({sessionUpdate:'tool_call',toolCallId:tool.toolCallId,name:'question',title:'question',rawInput:{}});
          update({sessionUpdate:'tool_call_update',toolCallId:tool.toolCallId,rawInput:tool.rawInput});
          send({jsonrpc:'2.0',id:900,method:'elicitation/create',params:request});
        } else if (message.id === 900) {
          send({jsonrpc:'2.0',method:'session/update',params:{sessionId:request.sessionId,update:{sessionUpdate:'agent_message_chunk',content:{type:'text',text:JSON.stringify(message.result)}}}});
          send({jsonrpc:'2.0',id:promptId,result:{stopReason:'end_turn'}});
        }
      }
    });
    process.stdin.on('end', () => process.exit(0));
  `
  const argv = [process.execPath, '-e', script]
  const runtime = new AcpSessionRuntime({
    profileId: 'delegated-opencode-question-fixture',
    cwd: process.cwd(),
    config: { command: argv[0]!, args: argv.slice(1), env: {} },
    subprocess: (await sharedTestSubprocess()).seam,
    prepareLaunch: async () => ({ argv, env: {}, spawnPlan: { argv, env: {} } }),
    onElicitationRequest: async (params, signal, _hostTool, _call, agentTool) => {
      const openCodeQuestion = isOpenCodeQuestion(agentTool?.agentName, params, agentTool?.toolCall)
      const handler = createAcpNativeElicitationHandler({
        userQuestions: { ask: native } as never,
        ...(openCodeQuestion ? { pairedQuestion: 'opencode' as const } : {}),
        delegatedQuestions: { ask: delegated } as never,
        getAgent: () => owner,
      })
      asked.push(openCodeQuestion)
      return await handler(params, signal)
    },
  })
  cleanups.push(() => runtime.close())
  const prompt = runtime.prompt([{ type: 'text', text: 'Ask which plan to use' }], ({ update }) => {
    if (update.sessionUpdate === 'agent_message_chunk' && update.content.type === 'text')
      received.push(update.content.text)
  })
  // Wait until the runtime has forwarded the recognized question to the relay.
  await vi.waitFor(() => expect(delegated).toHaveBeenCalledOnce(), { timeout: 10_000 })
  expect(asked).toEqual([true])
  expect(native).not.toHaveBeenCalled()
  answer.resolve({ answers: [{ id: 'q0', selected: ['B'] }] })
  const result = await prompt
  expect(JSON.parse(received.join(''))).toEqual({ action: 'accept', content: { q0: 'B' } })
  expect(result.stopReason).toBe('end_turn')
})
