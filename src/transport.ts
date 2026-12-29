import { APICallError, LoadAPIKeyError } from '@ai-sdk/provider'
import type { LanguageModelV4StreamPart } from '@ai-sdk/provider'

export interface LazuSettings {
  /** Defaults to LAZU_API_KEY only on the hosted endpoint. */
  apiKey?: string
  /** API root including /v1. Custom roots require an explicit key. */
  baseURL?: string
  /** Trusted server-side transport, also used for image downloads. */
  fetch?: typeof globalThis.fetch
  /** Append the package version to the SDK user agent. Defaults to true. */
  sendUserAgent?: boolean
}

const hosted = 'https://api.lazu.ai/v1'
const agent = 'lazu-ai-sdk-provider/0.1.0'

function apiRoot(value: string) {
  const url = new URL(value)
  const local = ['localhost', '127.0.0.1', '[::1]'].includes(url.hostname)
  if (
    (url.protocol !== 'https:' && !(local && url.protocol === 'http:')) ||
    url.username ||
    url.password ||
    /[?#\\]/.test(value)
  ) {
    throw new TypeError('Use an HTTPS API root without credentials, query or fragment.')
  }
  return url.href.replace(/\/+$/, '')
}

export function transport(options: LazuSettings) {
  const { apiKey, fetch: customFetch, sendUserAgent = true } = options
  const baseURL = apiRoot(options.baseURL ?? hosted)
  const endpoints = new Set(
    ['/chat/completions', '/responses', '/embeddings', '/images/generations', '/images/edits'].map(
      (path) => baseURL + path,
    ),
  )

  function key() {
    if (
      typeof window !== 'undefined' ||
      typeof process === 'undefined' ||
      !process.versions?.node
    ) {
      throw new Error('Use Lazu in a server-side Node.js module.')
    }
    const value = apiKey === undefined && baseURL === hosted ? process.env.LAZU_API_KEY : apiKey
    if (typeof value !== 'string' || !/^[\x21-\x7e]+$/.test(value)) {
      throw new LoadAPIKeyError({
        message:
          baseURL === hosted
            ? 'Set LAZU_API_KEY or pass an explicit apiKey to createLazu.'
            : 'Pass an explicit apiKey for a custom Lazu baseURL.',
      })
    }
    return value
  }

  const request: typeof globalThis.fetch = async (input, init) => {
    const url = new URL(input instanceof Request ? input.url : input)
    const send = customFetch ?? globalThis.fetch
    if ((init?.method ?? 'GET') === 'GET') {
      // The SDK validates image download targets. Never forward request credentials.
      if (url.protocol !== 'https:' || url.username || url.password) {
        throw new TypeError('Expected an HTTPS image URL.')
      }
      return send(url.href, {
        method: 'GET',
        signal: init?.signal,
        credentials: 'omit',
        redirect: 'manual',
      })
    }
    if (init?.method !== 'POST' || !endpoints.has(url.href)) {
      throw new TypeError('Unexpected Lazu request destination.')
    }
    const headers = new Headers(init.headers)
    headers.set('authorization', 'Bearer ' + key())
    if (sendUserAgent) {
      headers.set('user-agent', [headers.get('user-agent'), agent].filter(Boolean).join(' '))
    }
    return send(url.href, { ...init, headers, redirect: 'error', credentials: 'omit' })
  }
  return { baseURL, name: 'lazu' as const, apiKey: key, fetch: request }
}

export function checkHeaders(headers?: Record<string, string | undefined>) {
  for (const name of Object.keys(headers ?? {})) {
    if (!/^(?:user-agent|traceparent|tracestate|x-client-request-id|x-request-id)$/i.test(name)) {
      throw new TypeError('Unsupported Lazu request header. Configure credentials with createLazu.')
    }
  }
}

const diagnostics = [
  'x-request-id',
  'x-lazu-action',
  'x-lazu-error',
  'retry-after',
  'x-should-retry',
]

function failure(error: unknown, headers?: Record<string, string>) {
  if (error instanceof Error && error.name === 'AbortError') return error
  const api = APICallError.isInstance(error) ? error : undefined
  const source = api?.responseHeaders ?? headers ?? {}
  const safe = Object.fromEntries(
    diagnostics.flatMap((name) => {
      const v = source[name]
      return v && /^[\w ,:.+-]{1,128}$/.test(v) ? [[name, v]] : []
    }),
  )
  const hint = [api?.statusCode, safe['x-lazu-error'], safe['x-lazu-action'], safe['x-request-id']]
    .filter(Boolean)
    .join(' ')
  return new APICallError({
    message: 'Lazu request failed' + (hint ? ' (' + hint + ')' : ''),
    url: api?.url?.split('?')[0] ?? '',
    requestBodyValues: undefined,
    statusCode: api?.statusCode,
    responseHeaders: safe,
    isRetryable: false,
  })
}

// The AI SDK retries retryable APICallErrors, even when a gateway explicitly
// asks clients to check the original request. Keep the decision with the app.
export async function once<T>(run: () => PromiseLike<T>): Promise<T> {
  try {
    return await run()
  } catch (error) {
    if (APICallError.isInstance(error)) throw failure(error)
    throw error
  }
}

export function guardedStream(
  stream: ReadableStream<LanguageModelV4StreamPart>,
  headers?: Record<string, string>,
) {
  const reader = stream.getReader()
  // Tool argument deltas may be displayed immediately. An executable call must
  // wait for the provider to confirm that the entire turn ended successfully.
  const pending: Extract<LanguageModelV4StreamPart, { type: 'tool-call' }>[] = []
  let finished = false
  return new ReadableStream<LanguageModelV4StreamPart>({
    async pull(controller) {
      try {
        while (true) {
          const next = await reader.read()
          if (next.done) {
            if (!finished) controller.enqueue({ type: 'error', error: failure(undefined, headers) })
            controller.close()
            return
          }
          const part = next.value
          if (part.type === 'tool-call') {
            pending.push(part)
            continue
          }
          if (part.type === 'error') {
            controller.enqueue({ type: 'error', error: failure(part.error, headers) })
            controller.close()
            await reader.cancel().catch(() => {})
            return
          }
          if (part.type === 'finish') {
            finished = true
            const reason = part.finishReason.unified
            if (reason === 'stop' || reason === 'tool-calls') {
              // Validate every call before releasing any of a parallel set.
              for (const call of pending) JSON.parse(call.input)
              for (const call of pending) controller.enqueue(call)
            }
            pending.length = 0
          }
          controller.enqueue(part)
          return
        }
      } catch (error) {
        controller.error(failure(error, headers))
        await reader.cancel().catch(() => {})
      }
    },
    cancel: (reason) => reader.cancel(reason),
  })
}
