import assert from 'node:assert/strict'
import test from 'node:test'
import {
  APICallError,
  createProviderRegistry,
  embedMany,
  generateImage,
  generateText,
  Output,
  stepCountIs,
  streamText,
  tool,
} from 'ai'
import { z } from 'zod'
import { createLazu } from '../dist/index.js'
import { readFileSync } from 'node:fs'

const headers = { 'x-request-id': 'req_test' }
const model = 'sample/test'
const png =
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII='
const bytes = Buffer.from(png, 'base64')
const json = (obj) => Response.json(obj, { headers })
const usage = { prompt_tokens: 5, completion_tokens: 2, total_tokens: 7 }
const answer = (content = 'ok') =>
  json({
    id: 'cmpl',
    object: 'chat.completion',
    model,
    created: 1,
    choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant', content } }],
    usage,
  })
const sse = (parts) =>
  new Response(
    parts.map((x) => 'data: ' + (typeof x === 'string' ? x : JSON.stringify(x)) + '\n\n').join(''),
    { headers: { ...headers, 'content-type': 'text/event-stream' } },
  )
const delta = { choices: [{ index: 0, delta: { content: 'ok' }, finish_reason: null }] }
const stop = { choices: [{ index: 0, delta: {}, finish_reason: 'stop' }] }
function fixture(handler = () => answer(), settings = {}) {
  const calls = []
  const provider = createLazu({
    apiKey: 'unit-key',
    ...settings,
    fetch: async (url, init) => {
      const req = {
        url: String(url),
        method: init.method,
        headers: new Headers(init.headers),
        redirect: init.redirect,
        body: typeof init.body === 'string' ? JSON.parse(init.body) : init.body,
        signal: init.signal,
      }
      calls.push(req)
      return handler(req, calls.length)
    },
  })
  return { provider, calls }
}
const text = (model, options = {}) => generateText({ model, prompt: 'test', ...options })
async function stream(model, options = {}) {
  const r = streamText({ model, prompt: 'test', onError: () => {}, ...options })
  for await (const part of r.fullStream) if (part.type === 'error') throw part.error
  return r
}

test('V4 registry, custom API root, metadata, usage and version', async () => {
  const { provider, calls } = fixture(undefined, { baseURL: 'https://example.org/proxy/v1/' })
  const r = await text(createProviderRegistry({ lazu: provider }).languageModel('lazu:' + model))
  assert.equal(provider.specificationVersion, 'v4')
  assert.equal(r.text, 'ok')
  assert.equal(r.usage.totalTokens, 7)
  assert.equal(r.response.headers['x-request-id'], 'req_test')
  const [req] = calls
  assert.equal(req.url, 'https://example.org/proxy/v1/chat/completions')
  assert.equal(req.body.model, model)
  assert.equal(req.headers.get('authorization'), 'Bearer unit-key')
  const pkg = JSON.parse(readFileSync(new URL('../package.json', import.meta.url)))
  assert.ok(req.headers.get('user-agent').includes('lazu-ai/' + pkg.version))
  assert.equal(req.redirect, 'error')
  assert.equal(calls.length, 1)
})

test('server key loaded on demand, never forwarded to an alternate API root', async (t) => {
  const before = process.env.LAZU_API_KEY
  t.after(() => {
    if (before === undefined) delete process.env.LAZU_API_KEY
    else process.env.LAZU_API_KEY = before
  })
  delete process.env.LAZU_API_KEY
  const a = fixture(undefined, { apiKey: undefined, sendUserAgent: false })
  const b = fixture(undefined, { apiKey: undefined, baseURL: 'https://elsewhere.invalid/v1' })
  await assert.rejects(text(a.provider(model)), /LAZU_API_KEY/)
  process.env.LAZU_API_KEY = 'from-env'
  await assert.rejects(text(b.provider(model)), /explicit apiKey/)
  await text(a.provider(model))
  assert.equal(b.calls.length, 0)
  assert.equal(a.calls.length, 1)
  assert.equal(a.calls[0].headers.get('authorization'), 'Bearer from-env')
  assert.ok(!a.calls[0].headers.get('user-agent')?.includes('lazu-ai'))
})

test('concurrent tenants do not share keys', async () => {
  const a = fixture(),
    b = fixture(undefined, { apiKey: 'other' })
  await Promise.all([text(a.provider(model)), text(b.provider(model))])
  assert.equal(a.calls[0].headers.get('authorization'), 'Bearer unit-key')
  assert.equal(b.calls[0].headers.get('authorization'), 'Bearer other')
})

test('reject invalid roots, browser, model and header/option overrides before sending', async (t) => {
  for (const baseURL of [
    'http://example.org',
    'https://me:pw@example.org',
    'https://example.org?query',
    'https://example.org/path#hash',
  ]) {
    assert.throws(() => createLazu({ baseURL }))
  }
  const { provider, calls } = fixture()
  for (const value of ['', ' abc', 'a\nb']) assert.throws(() => provider(value))
  for (const headers of [
    { aUtHoRIZatION: 'replace' },
    { Cookie: 'cookie' },
    { 'Content-Type': 'text/plain' },
    { Host: 'other' },
  ]) {
    await assert.rejects(text(provider(model), { headers }), /header/i)
  }
  for (const name of ['lazu', 'openai', 'openaiCompatible', 'openai-compatible']) {
    await assert.rejects(
      text(provider(model), { providerOptions: { [name]: { model: 'other' } } }),
      /providerOptions/,
    )
  }
  t.after(() => {
    delete globalThis.window
  })
  globalThis.window = {}
  await assert.rejects(text(provider(model)), /server-side/)
  assert.equal(calls.length, 0)
})

test('stream preserves last usage-only chunk, response headers and finish', async () => {
  const { provider, calls } = fixture(() => sse([delta, stop, { choices: [], usage }, '[DONE]']))
  const r = await stream(provider(model))
  assert.equal(await r.text, 'ok')
  assert.equal((await r.response).headers['x-request-id'], 'req_test')
  assert.equal((await r.usage).totalTokens, 7)
  assert.equal(await r.finishReason, 'stop')
  assert.deepEqual(calls[0].body.stream_options, { include_usage: true })
})

test('strict schema stays a schema', async () => {
  const { provider, calls } = fixture(() => answer('{"city":"Oslo"}'))
  const r = await text(provider(model), {
    output: Output.object({ schema: z.object({ city: z.string() }) }),
  })
  assert.equal(r.output.city, 'Oslo')
  assert.equal(calls[0].body.response_format.type, 'json_schema')
  assert.equal(calls[0].body.response_format.json_schema.strict, true)
})

test('function calls preserve IDs across two different steps', async () => {
  let executed = 0
  const { provider, calls } = fixture((_, n) =>
    n === 2
      ? answer()
      : json({
          choices: [
            {
              index: 0,
              finish_reason: 'tool_calls',
              message: {
                role: 'assistant',
                content: null,
                tool_calls: [
                  {
                    id: 'call_A',
                    type: 'function',
                    function: { name: 'lookup', arguments: '{"city":"Oslo"}' },
                  },
                ],
              },
            },
          ],
          usage,
        }),
  )
  const r = await text(provider(model), {
    tools: {
      lookup: tool({
        inputSchema: z.object({ city: z.string() }),
        execute: async ({ city }) => {
          executed++
          return city
        },
      }),
    },
    stopWhen: stepCountIs(2),
  })
  assert.equal(r.text, 'ok')
  assert.equal(executed, 1)
  assert.equal(calls.length, 2)
  assert.equal(calls[1].body.messages.at(-1).tool_call_id, 'call_A')
})

const response = {
  id: 'resp_123',
  object: 'response',
  created_at: 10,
  status: 'completed',
  model: 'sample',
  output: [
    {
      type: 'message',
      id: 'msg_a',
      role: 'assistant',
      status: 'completed',
      content: [{ type: 'output_text', text: 'ok', annotations: [] }],
    },
  ],
  usage: { input_tokens: 5, output_tokens: 2, total_tokens: 7 },
}
test('explicit Responses entry, storage opt-in and previous ID', async () => {
  const { provider, calls } = fixture(() => json(response))
  const m = provider.responses('sample')
  const r = await text(m)
  assert.equal(r.text, 'ok')
  assert.equal(calls[0].url, 'https://api.lazu.ai/v1/responses')
  assert.equal(calls[0].body.store, false)
  await text(m, { providerOptions: { lazu: { previousResponseId: 'resp_123', store: true } } })
  assert.equal(calls[1].body.previous_response_id, 'resp_123')
  assert.equal(calls[1].body.store, true)
})

test('Responses streaming emits text and final usage', async () => {
  const item = response.output[0]
  const { provider } = fixture(() =>
    sse([
      { type: 'response.created', response: { ...response, status: 'in_progress', output: [] } },
      {
        type: 'response.output_item.added',
        output_index: 0,
        item: { ...item, content: [], status: 'in_progress' },
      },
      {
        type: 'response.output_text.delta',
        item_id: item.id,
        output_index: 0,
        content_index: 0,
        delta: 'ok',
        logprobs: [],
      },
      { type: 'response.output_item.done', output_index: 0, item },
      { type: 'response.completed', response },
    ]),
  )
  const r = await stream(provider.responses('sample'))
  assert.equal(await r.text, 'ok')
  assert.equal((await r.usage).totalTokens, 7)
})

test('embeddings restore batch order and respect dimensions', async () => {
  const { provider, calls } = fixture(() =>
    json({
      data: [
        { index: 1, embedding: [0, 1] },
        { index: 0, embedding: [1, 0] },
      ],
      usage,
    }),
  )
  const r = await embedMany({ model: provider.embedding(model), values: ['A', 'B'], dimensions: 2 })
  assert.deepEqual(r.embeddings, [
    [1, 0],
    [0, 1],
  ])
  assert.equal(calls[0].body.dimensions, 2)
  assert.equal(calls[0].url, 'https://api.lazu.ai/v1/embeddings')
  assert.equal(r.usage.tokens, 5)
})

test('malformed batches cannot silently associate incorrect vectors', async () => {
  for (const data of [
    [{ embedding: [1] }],
    [
      { index: 0, embedding: [1] },
      { index: 0, embedding: [2] },
    ],
    [
      { index: 0, embedding: [1] },
      { index: 2, embedding: [2] },
    ],
    [{ embedding: [1] }, { embedding: [2, 3] }],
  ]) {
    const { provider, calls } = fixture(() => json({ data }))
    await assert.rejects(embedMany({ model: provider.embeddingModel(model), values: ['a', 'b'] }))
    assert.equal(calls.length, 1)
  }
})

test('generations and edits use JSON and multipart respectively', async () => {
  const { provider, calls } = fixture(() => json({ data: [{ b64_json: png }] }))
  const m = provider.image('gpt-image-2')
  const r = await generateImage({
    model: m,
    prompt: 'cup',
    size: '1024x1024',
    providerOptions: { lazu: { quality: 'low' } },
  })
  assert.equal(r.image.base64, png)
  assert.equal(calls[0].body.quality, 'low')
  assert.ok(calls[0].url.endsWith('/images/generations'))
  await generateImage({ model: m, prompt: { text: 'change', images: [bytes], mask: bytes } })
  assert.ok(calls[1].url.endsWith('/images/edits'))
  assert.equal(calls[1].body.get('image').size, bytes.length)
  assert.equal(calls[1].body.get('mask').size, bytes.length)
  assert.equal(calls[1].body.get('model'), 'gpt-image-2')
})

test('Seedream reference images use JSON. Signed downloads have no credentials', async () => {
  const { provider, calls } = fixture((req) =>
    req.method === 'GET'
      ? new Response(bytes, { headers: { 'content-type': 'image/png' } })
      : json({ data: [{ url: 'https://cdn.example.org/image.png?signature=demo' }] }),
  )
  const r = await generateImage({
    model: provider.imageModel('seedream-5.0-flash'),
    prompt: { text: 'edit', images: [bytes] },
  })
  assert.equal(r.image.base64, png)
  assert.equal(calls.length, 2)
  assert.ok(calls[0].url.endsWith('/images/generations'))
  assert.equal(calls[0].body.image[0], 'data:image/png;base64,' + png)
  assert.equal(calls[1].headers.has('authorization'), false)
  assert.equal(calls[1].redirect, 'manual')
})

test('works in Edge / Workers runtimes without Node process or Buffer', async (t) => {
  const savedProcess = globalThis.process
  t.after(() => {
    globalThis.process = savedProcess
  })
  Object.defineProperty(globalThis, 'process', { value: undefined, configurable: true, writable: true })

  const distIndex = readFileSync(new URL('../dist/index.js', import.meta.url), 'utf8')
  const distTransport = readFileSync(new URL('../dist/transport.js', import.meta.url), 'utf8')
  assert.ok(!/\bBuffer\b/.test(distIndex) && !/\bBuffer\b/.test(distTransport))

  const chat = fixture()
  const r = await text(chat.provider(model))
  assert.equal(r.text, 'ok')
  assert.equal(chat.calls.length, 1)

  const img = fixture((req) =>
    req.method === 'GET'
      ? new Response(new Uint8Array(bytes), { headers: { 'content-type': 'image/png' } })
      : json({ data: [{ b64_json: png }] }),
  )
  const out = await generateImage({
    model: img.provider.imageModel('seedream-5.0-flash'),
    prompt: { text: 'edit', images: [new Uint8Array(bytes)] },
  })
  assert.equal(out.image.base64, png)
  assert.equal(img.calls[0].body.image[0], 'data:image/png;base64,' + png)

  const missingKey = fixture(undefined, { apiKey: undefined })
  await assert.rejects(text(missingKey.provider(model)), /LAZU_API_KEY/)
})

for (const status of [408, 409, 429, 500, 504, 0]) {
  for (const mode of ['json', 'stream']) {
    test(mode + ' failure ' + status + ' does not replay even with SDK retries', async () => {
      const { provider, calls } = fixture(() => {
        if (!status) throw new TypeError('fetch failed')
        return Response.json(
          { error: { message: 'internal secret', code: 'denied' } },
          {
            status,
            headers: {
              ...headers,
              'x-should-retry': 'false',
              'x-lazu-action': 'check_result',
              'x-lazu-error': 'LZ-1234',
              'retry-after': '1',
              'set-cookie': 'secret',
            },
          },
        )
      })
      await assert.rejects(
        (mode === 'json' ? text : stream)(provider(model), { maxRetries: 3 }),
        (e) => {
          if (status) {
            assert.ok(APICallError.isInstance(e))
            assert.equal(e.isRetryable, false)
            assert.equal(e.responseHeaders['x-request-id'], 'req_test')
            assert.equal(e.responseHeaders['x-should-retry'], 'false')
            assert.equal(e.responseHeaders['x-lazu-error'], 'LZ-1234')
            assert.equal(e.responseHeaders['retry-after'], '1')
            assert.ok(!JSON.stringify(e).includes('secret'))
          }
          return true
        },
      )
      assert.equal(calls.length, 1)
    })
  }
}

test('incomplete and errored streams never report success or submit again', async () => {
  for (const parts of [
    [delta],
    [{ error: { message: 'blocked' } }],
    [delta, { error: { message: 'failed' } }],
  ]) {
    const { provider, calls } = fixture(() => sse(parts))
    await assert.rejects(stream(provider(model)))
    assert.equal(calls.length, 1)
  }
})

test('a cancelled request stops at the original transport', async () => {
  const controller = new AbortController()
  const { provider, calls } = fixture((req) => {
    controller.abort()
    req.signal.throwIfAborted()
  })
  await assert.rejects(text(provider(model), { abortSignal: controller.signal }), {
    name: 'AbortError',
  })
  assert.equal(calls.length, 1)
})

test('streamed tools execute only after a confirmed finish, including split arguments', async () => {
  const start = {
    choices: [
      {
        index: 0,
        delta: {
          tool_calls: [
            {
              index: 0,
              id: 'tc1',
              type: 'function',
              function: { name: 'run', arguments: '{"n":' },
            },
          ],
        },
      },
    ],
  }
  const end = {
    choices: [{ index: 0, delta: { tool_calls: [{ index: 0, function: { arguments: '1}' } }] } }],
  }
  const finish = { choices: [{ index: 0, delta: {}, finish_reason: 'tool_calls' }] }
  for (const complete of [false, true]) {
    let executed = 0
    const { provider, calls } = fixture(() =>
      sse(complete ? [start, end, finish, '[DONE]'] : [start, end]),
    )
    const result = stream(provider(model), {
      tools: {
        run: tool({
          inputSchema: z.object({ n: z.number() }),
          execute: async ({ n }) => {
            executed += n
            return 'ok'
          },
        }),
      },
    })
    if (complete) await result
    else await assert.rejects(result)
    assert.equal(executed, complete ? 1 : 0)
    assert.equal(calls.length, 1)
  }
})

test('image, embedding and responses refuse overrides without a request', async () => {
  const { provider, calls } = fixture()
  const providerOptions = { lazu: { model: 'swapped' } }
  await assert.rejects(text(provider.responses(model), { providerOptions }))
  await assert.rejects(
    generateImage({ model: provider.image(model), prompt: 'hi', providerOptions }),
  )
  await assert.rejects(
    embedMany({ model: provider.embedding(model), values: ['x'], providerOptions }),
  )
  assert.equal(calls.length, 0)
})

test('invalid JSON, streamed and non-streamed server errors cannot cause replays', async () => {
  for (const mode of ['responses', 'embedding', 'image']) {
    const { provider, calls } = fixture(() => new Response('bad gateway', { status: 502, headers }))
    const task =
      mode === 'responses'
        ? text(provider.responses(model))
        : mode === 'image'
          ? generateImage({ model: provider.image(model), prompt: 'hi' })
          : embedMany({ model: provider.embedding(model), values: ['x'] })
    await assert.rejects(task, (e) => APICallError.isInstance(e) && !e.isRetryable)
    assert.equal(calls.length, 1)
  }
})
