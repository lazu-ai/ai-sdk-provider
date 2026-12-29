# Lazu provider for the AI SDK

Use [Lazu](https://lazu.ai) in a Node.js application with the [AI SDK](https://ai-sdk.dev/). Call Chat Completions, Responses, embeddings, image generation and image editing through one provider instance. Requests go directly to the configured Lazu API root.

## Install

Requires Node.js 22 or later, ESM, AI SDK 7 (7.1.22 or later in that major) and Zod 4.1.8 or later in the 4.x line.

```sh
npm install @lazu-ai/ai-sdk-provider ai@^7.1.22 zod@^4.1.8
```

Set `LAZU_API_KEY` in your server environment. Never expose the key in a browser bundle or a `NEXT_PUBLIC_` variable. Check [available models](https://api.lazu.ai/v1/models) and your project's permissions before choosing IDs. Each example that sends a request can incur charges.

## Generate and stream text

```ts
import { generateText, streamText } from 'ai'
import { lazu } from '@lazu-ai/ai-sdk-provider'

const model = lazu('deepseek-flash')
const answer = await generateText({ model, prompt: 'Name a coastal city in Japan.' })
console.log(answer.text, answer.response.headers?.['x-request-id'])

const result = streamText({ model, prompt: 'Describe a walk along its harbor.' })
for await (const chunk of result.textStream) process.stdout.write(chunk)
console.log((await result.response).headers?.['x-request-id'])
```

Use `lazu(id)`, `lazu.chat(id)` or `lazu.languageModel(id)` for Chat Completions. Pass the returned model object to AI SDK functions. No separate model lookup is performed. For a local registry use `createProviderRegistry({ lazu }).languageModel('lazu:deepseek-flash')`.

## Responses

```ts
import { generateText } from 'ai'
import { lazu } from '@lazu-ai/ai-sdk-provider'

const result = await generateText({
  model: lazu.responses('gpt-6.3-astra'),
  prompt: 'Explain why the sky appears blue in one sentence.',
})
console.log(result.text)
```

This entry uses `/responses` and sends `store: false` by default. When supported and appropriate for your data policy, enable storage with `providerOptions: { lazu: { store: true } }` and pass a returned ID in `previousResponseId` on subsequent calls. Confirm the model and endpoint support that state. The provider does not implement its own session store.

## Tools and structured output

```ts
import { generateText, Output, stepCountIs, tool } from 'ai'
import { z } from 'zod'
import { lazu } from '@lazu-ai/ai-sdk-provider'

const model = lazu('deepseek-flash')
const answer = await generateText({
  model,
  prompt: 'Call getTimeZone for Oslo and tell me the result.',
  tools: {
    getTimeZone: tool({
      description: 'Return the time zone for Oslo',
      inputSchema: z.object({ city: z.literal('Oslo') }),
      execute: async () => ({ zone: 'Europe/Oslo' }),
    }),
  },
  stopWhen: stepCountIs(2),
})
console.log(answer.text)

const parsed = await generateText({
  model,
  prompt: 'Extract the city from “Destination: Oslo”.',
  output: Output.object({ schema: z.object({ city: z.string() }) }),
})
console.log(parsed.output.city)
```

Use function tools on supported models. The application authorizes and executes the tools. A second step is a new model request. Streamed tool execution waits for a successful finish. Schema requests retain their constraints. Provider-hosted tools are outside the current interface.

## Embeddings

```ts
import { embedMany } from 'ai'
import { lazu } from '@lazu-ai/ai-sdk-provider'

const { embeddings } = await embedMany({
  model: lazu.embedding('BAAI/bge-m3'),
  values: ['morning', 'evening'],
})
console.log(embeddings.map(vector => vector.length))
```

`embeddingModel` is an alias. Use the SDK's `dimensions` option only when the model supports it. Indexed batches are returned in input order.

## Images

```ts
import { generateImage } from 'ai'
import { lazu } from '@lazu-ai/ai-sdk-provider'

const model = lazu.image('seedream-5.0-flash')
const first = await generateImage({
  model, prompt: 'A ceramic cup on a white table', size: '1024x1024',
})
const edited = await generateImage({
  model,
  prompt: { text: 'Change the cup to red', images: [first.image.uint8Array] },
  size: '1024x1024',
})
console.log(edited.image.mediaType, edited.image.uint8Array.length)
```

`imageModel` is an alias. Pass image bytes for edits. Standard image models use multipart `/images/edits` for reference inputs and optional masks when supported. Seedream references use JSON `/images/generations` without masks. Seedream generates one image per API call, so requesting multiple images can create multiple calls. Supported sizes and tools depend on the selected model. Signed result downloads use HTTPS with no API credentials. Restrict outbound network access to trusted destinations in your deployment.

## Configuration and failure handling

```ts
import { createLazu } from '@lazu-ai/ai-sdk-provider'

const local = createLazu({
  baseURL: 'http://127.0.0.1:3000/v1',
  apiKey: process.env.LOCAL_LAZU_KEY,
  sendUserAgent: false,
})
```

| Setting | Behavior |
| --- | --- |
| `baseURL` | Defaults to `https://api.lazu.ai/v1`. Include the API prefix. HTTPS is required outside loopback. |
| `apiKey` | Falls back to `LAZU_API_KEY` only at the default root. Use a separate instance with an explicit key for custom roots. |
| `fetch` | Optional trusted server transport. It also handles result downloads. Do not log credentials or signed URLs. |
| `sendUserAgent` | Defaults to true. Adds the package name and version to existing request headers. No separate analytics request. |

The supported `providerOptions.lazu` fields for text are `reasoningEffort`, `textVerbosity` and `strictJsonSchema`. Responses also accepts `previousResponseId`, `store` and `reasoningSummary`. Image options include `quality`, `background`, `output_format`, `output_compression` and `response_format`. Availability depends on the model. Configure authorization through the factory. Call-level headers are limited to tracing and client identifiers.

For a failed API call the provider marks the SDK error as non-retryable. Check the request ID and the original outcome before resubmitting. This does not prevent explicit application retries, SDK batch splitting or subsequent tool steps. Pass `abortSignal` for cancellation. An interrupted connection is not proof that no computation occurred.

```ts
import { APICallError } from 'ai'

export function diagnostics(error: unknown) {
  if (!APICallError.isInstance(error)) return
  const headers = error.responseHeaders
  return {
    status: error.statusCode,
    requestId: headers?.['x-request-id'],
    code: headers?.['x-lazu-error'],
    action: headers?.['x-lazu-action'],
    retryAfter: headers?.['retry-after'],
  }
}
```

## Development

Run `npm ci` and `npm test` at the repository root. Tests inject local responses and need no credentials. The [Next.js example](https://github.com/lazu-ai/ai-sdk-provider/tree/main/examples/next) returns a plain text stream from a server route. After building the package, run `npm ci --prefix examples/next` followed by `npm run build --prefix examples/next`. For local development set a separate `DEMO_ACCESS_TOKEN` and `LAZU_API_KEY`, then run `npm run dev --prefix examples/next`. Send a JSON object with a `prompt` field and the demo token as a bearer credential to `/api/chat`. Add application authentication and usage limits before public deployment.

[MIT](https://github.com/lazu-ai/ai-sdk-provider/blob/main/LICENSE)
