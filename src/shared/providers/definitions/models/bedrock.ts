import { createAmazonBedrock } from '@ai-sdk/amazon-bedrock'
import type { ModelMessage } from 'ai'
import AbstractAISDKModel, { type CallSettings } from '../../../models/abstract-ai-sdk'
import { applyAnthropicCacheBreakpoints } from '../../../models/anthropic-cache'
import type { CallChatCompletionOptions } from '../../../models/types'
import type { ProviderModelInfo } from '../../../types'
import type { ModelDependencies } from '../../../types/adapters'

interface Options {
  accessKey: string
  secretKey: string
  sessionToken?: string
  region: string
  model: ProviderModelInfo
  temperature?: number
  topP?: number
  maxOutputTokens?: number
}

export default class Bedrock extends AbstractAISDKModel {
  public name = 'AWS Bedrock'

  constructor(
    public options: Options,
    dependencies: ModelDependencies
  ) {
    super(options, dependencies)
  }

  protected getProvider() {
    const config: {
      region: string
      accessKeyId: string
      secretAccessKey: string
      sessionToken?: string
    } = {
      region: this.options.region,
      accessKeyId: this.options.accessKey,
      secretAccessKey: this.options.secretKey,
    }

    if (this.options.sessionToken) {
      config.sessionToken = this.options.sessionToken
    }

    return createAmazonBedrock(config)
  }

  protected getChatModel() {
    const provider = this.getProvider()
    return provider.languageModel(this.options.model.modelId)
  }

  protected getCallSettings(_options: CallChatCompletionOptions): CallSettings {
    return {
      temperature: this.options.temperature,
      topP: this.options.topP,
      maxOutputTokens: this.options.maxOutputTokens,
    }
  }

  // Claude on Bedrock only caches prompts at explicit cache points: requests without
  // them are billed at the full input price on every turn.
  protected override prepareRequestMessages(messages: ModelMessage[]): ModelMessage[] {
    if (!supportsBedrockPromptCache(this.options.model.modelId)) return messages
    return applyAnthropicCacheBreakpoints(messages).map(toBedrockCachePoints)
  }
}

// Bedrock prompt caching covers Claude 3.5 Haiku, 3.7 Sonnet and every later Claude
// model. Older Claude models reject cache points, so they are left unmarked.
const CLAUDE_WITHOUT_BEDROCK_PROMPT_CACHE = /claude-(instant|v2|3-haiku|3-sonnet|3-opus|3-5-sonnet)/i

export function supportsBedrockPromptCache(modelId: string): boolean {
  return /anthropic\.claude/i.test(modelId) && !CLAUDE_WITHOUT_BEDROCK_PROMPT_CACHE.test(modelId)
}

type ProviderOptions = NonNullable<ModelMessage['providerOptions']>
type ContentPart = Exclude<ModelMessage['content'], string>[number]

/**
 * The Bedrock Converse API marks cache breakpoints with a `cachePoint` block instead of
 * Anthropic's `cache_control`, so the breakpoints placed by applyAnthropicCacheBreakpoints
 * are moved to `providerOptions.bedrock.cachePoint` on the same message or part.
 */
function toBedrockCachePoints(message: ModelMessage): ModelMessage {
  const providerOptions = moveCacheControl(message.providerOptions)
  if (typeof message.content === 'string') {
    return providerOptions === message.providerOptions ? message : ({ ...message, providerOptions } as ModelMessage)
  }
  const parts = message.content as ContentPart[]
  let changed = providerOptions !== message.providerOptions
  const content = parts.map((part) => {
    if (!('providerOptions' in part)) return part
    const partOptions = moveCacheControl(part.providerOptions)
    if (partOptions === part.providerOptions) return part
    changed = true
    return { ...part, providerOptions: partOptions }
  })
  return changed ? ({ ...message, providerOptions, content } as ModelMessage) : message
}

function moveCacheControl(providerOptions: ProviderOptions | undefined): ProviderOptions | undefined {
  const anthropic = providerOptions?.anthropic
  if (!anthropic || !('cacheControl' in anthropic)) return providerOptions
  const { cacheControl, ...restAnthropic } = anthropic as { cacheControl?: { ttl?: string } }
  const { anthropic: _anthropic, ...others } = providerOptions
  const ttl = cacheControl?.ttl
  return {
    ...others,
    ...(Object.keys(restAnthropic).length > 0 ? { anthropic: restAnthropic } : {}),
    bedrock: { ...providerOptions.bedrock, cachePoint: { type: 'default', ...(ttl ? { ttl } : {}) } },
  } as ProviderOptions
}
