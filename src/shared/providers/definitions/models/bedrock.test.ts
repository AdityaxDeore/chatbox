import { createAmazonBedrock } from '@ai-sdk/amazon-bedrock'
import type { ModelDependencies } from '@shared/types/adapters'
import type { SentryScope } from '@shared/utils/sentry_adapter'
import type { ModelMessage } from 'ai'
import { describe, expect, it, vi } from 'vitest'
import Bedrock, { supportsBedrockPromptCache } from './bedrock'

type ConverseContentBlock = { text?: string; cachePoint?: unknown; toolUse?: unknown; toolResult?: unknown }
type ConverseRequest = {
  system?: ConverseContentBlock[]
  messages: { role: string; content: ConverseContentBlock[] }[]
}

function createDependencies(): ModelDependencies {
  return {
    request: {
      apiRequest: vi.fn(),
      fetchWithOptions: vi.fn(),
    },
    storage: {
      saveImage: vi.fn(),
      getImage: vi.fn(),
    },
    sentry: {
      captureException: vi.fn(),
      withScope: vi.fn((callback: (scope: SentryScope) => void) =>
        callback({
          setTag: vi.fn(),
          setExtra: vi.fn(),
        })
      ),
    },
    getRemoteConfig: vi.fn(),
    platformType: 'desktop',
  }
}

// Records the Converse request body, then fails the request so no response parsing is needed.
class RecordingBedrock extends Bedrock {
  public requests: ConverseRequest[] = []

  public prepare(messages: ModelMessage[]): ModelMessage[] {
    return this.prepareRequestMessages(messages)
  }

  protected override getProvider() {
    return createAmazonBedrock({
      region: 'us-east-1',
      accessKeyId: 'test-access-key',
      secretAccessKey: 'test-secret-key',
      fetch: (_input, init) => {
        this.requests.push(JSON.parse(String(init?.body)))
        return Promise.resolve(
          new Response(JSON.stringify({ message: 'recorded' }), {
            status: 400,
            headers: { 'content-type': 'application/json' },
          })
        )
      },
    })
  }
}

function createModel(modelId: string): RecordingBedrock {
  return new RecordingBedrock(
    {
      accessKey: 'test-access-key',
      secretKey: 'test-secret-key',
      region: 'us-east-1',
      model: { modelId, type: 'chat' },
    },
    createDependencies()
  )
}

const conversation: ModelMessage[] = [
  { role: 'system', content: 'You are a helpful assistant.' },
  { role: 'user', content: [{ type: 'text', text: 'first question' }] },
  { role: 'assistant', content: [{ type: 'text', text: 'first answer' }] },
  { role: 'user', content: [{ type: 'text', text: 'second question' }] },
]

async function sendAndRecord(modelId: string, messages: ModelMessage[] = conversation): Promise<ConverseRequest> {
  const model = createModel(modelId)
  await expect(model.chat(messages, {})).rejects.toThrow()
  expect(model.requests).toHaveLength(1)
  return model.requests[0]
}

function cachePointPositions(request: ConverseRequest): string[] {
  const positions: string[] = []
  request.system?.forEach((block, index) => {
    if (block.cachePoint) positions.push(`system:${index}`)
  })
  request.messages.forEach((message, messageIndex) => {
    message.content.forEach((block, blockIndex) => {
      if (block.cachePoint) positions.push(`${message.role}${messageIndex}:${blockIndex}`)
    })
  })
  return positions
}

describe('Bedrock prompt cache points', () => {
  it('sends cache points for Claude after the system prompt, the previous tail and the last block', async () => {
    const request = await sendAndRecord('us.anthropic.claude-sonnet-4-5-20250929-v1:0')

    expect(request.system).toEqual([{ text: 'You are a helpful assistant.' }, { cachePoint: { type: 'default' } }])
    expect(request.messages[0].content).toEqual([{ text: 'first question' }, { cachePoint: { type: 'default' } }])
    expect(request.messages[2].content).toEqual([{ text: 'second question' }, { cachePoint: { type: 'default' } }])
    expect(cachePointPositions(request)).toEqual(['system:1', 'user0:1', 'user2:1'])
  })

  it('moves the breakpoint of a tool round onto the tool result', () => {
    const prepared = createModel('anthropic.claude-opus-5').prepare([
      { role: 'system', content: 'Use tools.' },
      { role: 'user', content: [{ type: 'text', text: 'read the file' }] },
      {
        role: 'assistant',
        content: [{ type: 'tool-call', toolCallId: 'call-1', toolName: 'read', input: {} }],
      },
      {
        role: 'tool',
        content: [
          {
            type: 'tool-result',
            toolCallId: 'call-1',
            toolName: 'read',
            output: { type: 'text', value: 'file contents' },
          },
        ],
      },
    ])

    const toolResult = (prepared[3].content as { providerOptions?: unknown }[])[0]
    expect(toolResult.providerOptions).toEqual({ bedrock: { cachePoint: { type: 'default' } } })
    expect(prepared[0].providerOptions).toEqual({ bedrock: { cachePoint: { type: 'default' } } })
    expect(JSON.stringify(prepared)).not.toContain('cacheControl')
  })

  it('does not send Anthropic cache_control fields to Bedrock', async () => {
    const request = await sendAndRecord('us.anthropic.claude-haiku-4-5-20251001-v1:0')

    expect(JSON.stringify(request)).not.toMatch(/cache_?control/i)
  })

  it('leaves models without Bedrock prompt caching unmarked', async () => {
    for (const modelId of ['us.amazon.nova-pro-v1:0', 'anthropic.claude-3-haiku-20240307-v1:0']) {
      const request = await sendAndRecord(modelId)
      expect(cachePointPositions(request)).toEqual([])
    }
  })
})

describe('supportsBedrockPromptCache', () => {
  it('matches Claude models that support Bedrock prompt caching', () => {
    expect(supportsBedrockPromptCache('us.anthropic.claude-opus-5')).toBe(true)
    expect(supportsBedrockPromptCache('global.anthropic.claude-sonnet-4-5-20250929-v1:0')).toBe(true)
    expect(supportsBedrockPromptCache('anthropic.claude-3-5-haiku-20241022-v1:0')).toBe(true)
    expect(supportsBedrockPromptCache('us.anthropic.claude-3-7-sonnet-20250219-v1:0')).toBe(true)
  })

  it('skips older Claude models and other model families', () => {
    expect(supportsBedrockPromptCache('anthropic.claude-3-sonnet-20240229-v1:0')).toBe(false)
    expect(supportsBedrockPromptCache('anthropic.claude-3-5-sonnet-20240620-v1:0')).toBe(false)
    expect(supportsBedrockPromptCache('anthropic.claude-v2:1')).toBe(false)
    expect(supportsBedrockPromptCache('us.amazon.nova-lite-v1:0')).toBe(false)
    expect(supportsBedrockPromptCache('meta.llama3-70b-instruct-v1:0')).toBe(false)
  })
})
