import { createOpenAI } from '@ai-sdk/openai'
import { createOpenAICompatible } from '@ai-sdk/openai-compatible'
import type {
  EmbeddingModelV4,
  ImageModelV4,
  LanguageModelV4,
  LanguageModelV4CallOptions,
  ProviderV4,
  SharedV4ProviderOptions,
} from '@ai-sdk/provider'
import { checkHeaders, guardedStream, once, transport, type LazuSettings } from './transport.js'

export type { LazuSettings }

export interface LazuProvider extends ProviderV4 {
  (modelId: string): LanguageModelV4
  chat(modelId: string): LanguageModelV4
  responses(modelId: string): LanguageModelV4
  embedding(modelId: string): EmbeddingModelV4
  image(modelId: string): ImageModelV4
}

function id(value: string) {
  if (
    typeof value !== 'string' ||
    !value ||
    value !== value.trim() ||
    /[\x00-\x1f\x7f]/.test(value)
  ) {
    throw new TypeError('Expected a non-empty Lazu model ID without control characters.')
  }
  return value
}

function optionsFor(options: SharedV4ProviderOptions | undefined, allowed: string[]) {
  if (options?.openaiCompatible || options?.['openai-compatible'] || options?.openai) {
    throw new TypeError('Use providerOptions.lazu for Lazu requests.')
  }
  const values = options?.lazu ?? {}
  for (const key of Object.keys(values)) {
    if (!allowed.includes(key))
      throw new TypeError('Unsupported providerOptions.lazu field: ' + key)
  }
  return { ...values }
}

function textOptions(options: LanguageModelV4CallOptions, responses: boolean) {
  checkHeaders(options.headers)
  if (options.tools?.some((tool) => tool.type !== 'function')) {
    throw new TypeError('Lazu supports function tools. Provider-hosted tools are not supported.')
  }
  const allowed = ['reasoningEffort', 'textVerbosity', 'strictJsonSchema']
  if (responses) allowed.push('previousResponseId', 'store', 'reasoningSummary')
  const params = optionsFor(options.providerOptions, allowed)
  if (responses && params.store === undefined) params.store = false
  const providerOptions: SharedV4ProviderOptions = responses ? { openai: params } : { lazu: params }
  return { ...options, providerOptions }
}

function textModel(model: LanguageModelV4, responses = false): LanguageModelV4 {
  return {
    specificationVersion: 'v4',
    provider: model.provider,
    modelId: model.modelId,
    supportedUrls: model.supportedUrls,
    doGenerate: (options) => once(() => model.doGenerate(textOptions(options, responses))),
    async doStream(options) {
      const result = await once(() => model.doStream(textOptions(options, responses)))
      return { ...result, stream: guardedStream(result.stream, result.response?.headers) }
    },
  }
}

function embeddingModel(model: EmbeddingModelV4): EmbeddingModelV4 {
  return {
    specificationVersion: 'v4',
    provider: model.provider,
    modelId: model.modelId,
    maxEmbeddingsPerCall: model.maxEmbeddingsPerCall,
    supportsParallelCalls: model.supportsParallelCalls,
    async doEmbed(options) {
      checkHeaders(options.headers)
      optionsFor(options.providerOptions, [])
      const result = await once(() => model.doEmbed({ ...options, providerOptions: {} }))
      const { embeddings } = result
      const width = embeddings[0]?.length
      if (
        !width ||
        embeddings.length !== options.values.length ||
        embeddings.some((vector) => vector.length !== width) ||
        (options.dimensions != null && width !== options.dimensions)
      ) {
        throw new Error('Lazu returned an unexpected embedding count or dimension.')
      }
      // Compatible servers can return an indexed batch in any order.
      const rows = (result.response?.body as { data?: { index?: number }[] })?.data
      if (rows?.some((row) => row.index !== undefined)) {
        const ordered = new Array<number[]>(embeddings.length)
        rows.forEach(({ index }, offset) => {
          if (
            typeof index !== 'number' ||
            !Number.isInteger(index) ||
            index < 0 ||
            index >= embeddings.length ||
            ordered[index] !== undefined
          ) {
            throw new Error('Invalid Lazu embedding index.')
          }
          ordered[index] = embeddings[offset]!
        })
        return { ...result, embeddings: ordered }
      }
      return result
    },
  }
}

function bytesToBase64(bytes: Uint8Array): string {
  if (typeof Buffer !== 'undefined') return Buffer.from(bytes).toString('base64')
  let binary = ''
  const chunk = 0x8000
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk))
  }
  return btoa(binary)
}

function imageModel(model: ImageModelV4): ImageModelV4 {
  const seedream = /^(?:bytedance\/)?(?:doubao-|dola-)?seedream-/i.test(model.modelId)
  return {
    specificationVersion: 'v4',
    provider: model.provider,
    modelId: model.modelId,
    maxImagesPerCall: seedream ? 1 : model.maxImagesPerCall,
    supportsFileInputs: true,
    supportsMaskInputs: !seedream,
    doGenerate(options) {
      checkHeaders(options.headers)
      const params = optionsFor(options.providerOptions, [
        'quality',
        'background',
        'output_format',
        'output_compression',
        'response_format',
      ])
      if (options.mask && (!options.files?.length || seedream)) {
        throw new TypeError(
          'A mask requires an edit model with mask support and a reference image.',
        )
      }
      const references = options.files ?? []
      if (references.some((file) => file.type === 'url') || options.mask?.type === 'url') {
        throw new TypeError('Provide image bytes instead of a remote image URL.')
      }
      if (seedream && references.length) {
        params.image = references.map((file) => {
          if (file.type !== 'file' || !/^image\/(jpeg|png|webp)$/.test(file.mediaType)) {
            throw new TypeError('Expected PNG, JPEG or WebP image data.')
          }
          const data = typeof file.data === 'string' ? file.data : bytesToBase64(file.data)
          return 'data:' + file.mediaType + ';base64,' + data
        })
      }
      return once(() =>
        model.doGenerate({
          ...options,
          files: seedream ? undefined : options.files,
          providerOptions: { lazu: params },
        }),
      )
    },
  }
}

/** Create an isolated Lazu provider. No network access occurs at construction. */
export function createLazu(settings: LazuSettings = {}): LazuProvider {
  const connection = transport(settings)
  const compatible = createOpenAICompatible({
    ...connection,
    includeUsage: true,
    supportsStructuredOutputs: true,
  })
  const openai = createOpenAI(connection)
  const chat = (modelId: string) => textModel(compatible.chatModel(id(modelId)))
  const embedding = (modelId: string) => embeddingModel(compatible.embeddingModel(id(modelId)))
  const image = (modelId: string) => imageModel(compatible.imageModel(id(modelId)))
  return Object.assign(chat, {
    specificationVersion: 'v4' as const,
    languageModel: chat,
    chat,
    responses: (modelId: string) => textModel(openai.responses(id(modelId)), true),
    embeddingModel: embedding,
    embedding,
    imageModel: image,
    image,
  })
}

export const lazu = createLazu()
