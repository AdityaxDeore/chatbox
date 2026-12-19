import { createGatewayProvider } from '@ai-sdk/gateway'
import type { ModelDependencies } from '@shared/types/adapters'
import type { SentryScope } from '@shared/utils/sentry_adapter'
import type { ModelMessage } from 'ai'
import { describe, expect, it, vi } from 'vitest'
import VercelAIGateway from './vercel-ai-gateway'

type PromptPart = { type: string; providerOptions?: { anthropic?: { cacheControl?: unknown } } }
type PromptMessage = {
  role: string
  content: string | PromptPart[]
  providerOptions?: { anthropic?: { cacheControl?: unknown } }
}
type GatewayRequest = { prompt: PromptMessage[] }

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

// Records the request sent to the gateway, then fails it so no response parsing is needed.
class RecordingGateway extends VercelAIGateway {
  public requests: GatewayRequest[] = []

  protected override getProvider() {
    return createGatewayProvider({
      apiKey: 'test-key',
      fetch: (_input, init) => {
        this.requests.push(JSON.parse(String(init?.body)))
        return Promise.resolve(
          new Response(JSON.stringify({ error: { message: 'recorded', type: 'invalid_request_error' } }), {
            status: 400,
            headers: { 'content-type': 'application/json' },
          })
        )
      },
    })
  }
}

const conversation: ModelMessage[] = [
  { role: 'system', content: 'You are a helpful assistant.' },
  { role: 'user', content: [{ type: 'text', text: 'first question' }] },
  { role: 'assistant', content: [{ type: 'text', text: 'first answer' }] },
  { role: 'user', content: [{ type: 'text', text: 'second question' }] },
]

async function sendAndRecord(modelId: string): Promise<GatewayRequest> {
  const model = new RecordingGateway({ apiKey: 'test-key', model: { modelId, type: 'chat' } }, createDependencies())
  await expect(model.chat(conversation, {})).rejects.toThrow()
  expect(model.requests.length).toBeGreaterThan(0)
  return model.requests[0]
}

function cacheControlPositions(request: GatewayRequest): string[] {
  const positions: string[] = []
  request.prompt.forEach((message, messageIndex) => {
    if (message.providerOptions?.anthropic?.cacheControl) positions.push(`${messageIndex}`)
    if (typeof message.content !== 'string') {
      message.content.forEach((part, partIndex) => {
        if (part.providerOptions?.anthropic?.cacheControl) positions.push(`${messageIndex}:${partIndex}`)
      })
    }
  })
  return positions
}

describe('Vercel AI Gateway prompt cache markers', () => {
  it('marks the system prompt, the previous tail and the last block for Anthropic models', async () => {
    const request = await sendAndRecord('anthropic/claude-sonnet-4.5')

    expect(cacheControlPositions(request)).toEqual(['0', '1', '3'])
    expect(request.prompt[0].providerOptions?.anthropic?.cacheControl).toEqual({ type: 'ephemeral' })
  })

  it('leaves other providers unmarked', async () => {
    const request = await sendAndRecord('openai/gpt-5')

    expect(cacheControlPositions(request)).toEqual([])
  })
})
